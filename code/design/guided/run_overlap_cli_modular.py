#!/usr/bin/env python3
"""CLI wrapper for the notebook's 'Run Overlap' form workflow."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import ssl
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.request
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from paths import ROOT_DIR
from overlap_runtime.notebook_api import create_runtime
from overlap_runtime.config import OverlapInferenceConfig
from overlap_runtime.esm_escape import ESMEscapeConfig
from overlap_runtime.terminal_display import (
    DEFAULT_PLOT_METRICS, LiveDisplay, TuiState, completion_width, path_lines,
    profile_lines, resolve_display_mode, run_completion, safe_output,
)


S4PRED_WEIGHTS_URL = (
    "https://bioinf.cs.ucl.ac.uk/downloads/s4pred/weights.tar.gz"
)
ALLOWED_PLOT_METRICS = ("Combined", "ESM_avg", "ESM1", "ESM2", "SS_avg", "Align1", "Align2", "Sub1", "Sub2")


def _parse_batch_size_arg(value: str):
    if isinstance(value, int):
        return value
    text = str(value).strip().lower()
    if text == "auto":
        return "auto"
    try:
        parsed = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("batch size must be a positive integer or 'auto'") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("batch size must be at least 1")
    return parsed


def _parse_positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a positive integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return parsed


def _parse_overlap_checkpoint(value: str) -> tuple[int, str]:
    length, separator, path = value.partition("=")
    if not separator or not path.strip():
        raise argparse.ArgumentTypeError("use LENGTH=PATH, e.g. 311=outputs/run/model_311.pth")
    return _parse_positive_int(length), path.strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run convergent overlap generation from CLI using modular runtime code."
    )
    parser.add_argument(
        "--working-dir",
        default="artifacts/runs",
        help="Directory where run outputs and archives are written.",
    )
    parser.add_argument(
        "--excel-path",
        default="examples/aa_1_aa_2.xlsx",
        help="Path to input .xlsx/.xls/.csv with aa_seq_1 and aa_seq_2 columns.",
    )
    parser.add_argument(
        "--overlap-length-selected",
        default="310",
        help="Single overlap length or comma-separated list (e.g. 310 or 310,311).",
    )
    parser.add_argument(
        "--start-row",
        type=int,
        default=1,
        help="1-based start row in input table.",
    )
    parser.add_argument(
        "--end-row",
        type=int,
        default=0,
        help="1-based end row in input table; 0 means process to end.",
    )
    parser.add_argument(
        "--use-row-weights",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use per-row ss/sub/aln/esm weights when available.",
    )
    parser.add_argument("--ss-w", type=float, default=0.15, help="Override SS weight.")
    parser.add_argument("--sub-w", type=float, default=0.15, help="Override substitution weight.")
    parser.add_argument("--aln-w", type=float, default=0.10, help="Override alignment weight.")
    parser.add_argument("--esm-w", type=float, default=0.60, help="Override ESM weight.")
    parser.add_argument(
        "--normalize-override-weights",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Normalize override weights to sum to 1.",
    )
    parser.add_argument(
        "--first-pass-iters",
        type=int,
        default=1,
        help="First-pass optimization iterations.",
    )
    parser.add_argument(
        "--second-pass-iters",
        type=int,
        default=75,
        help="Second-pass optimization iterations.",
    )
    parser.add_argument(
        "--optimization-attempts",
        type=_parse_positive_int,
        default=2,
        help="Window sweeps per input pair and overlap length (default: 2); no SS/ESM early stopping.",
    )
    parser.add_argument(
        "--reset-caches-per-row",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If True, clear internal caches per row before optimization.",
    )
    parser.add_argument("--search-beam-width", type=_parse_positive_int, default=1,
                        help="Keep this many distinct scored pairs and divide each window's second-pass budget among them.")
    parser.add_argument("--initial-pass-iters", type=_parse_positive_int, default=None,
                        help="Second-pass slots per orientation for the initial seed pool; later windows use --second-pass-iters.")
    parser.add_argument("--keep-parent", action=argparse.BooleanOptionalAction, default=True,
                        help="Retain scored incumbents so a window cannot lower the best combined score.")
    parser.add_argument("--subsequent-identity-threshold", type=float, default=0.80,
                        help="Identity to the current parent required after the first successful window (default: 0.80).")
    parser.add_argument("--local-search-candidates", type=int, default=0,
                        help="Additional valid DNA neighbors per path/window, scored with the same ESM and S4PRED; no transformer calls (default: 0).")
    parser.add_argument("--local-search-guidance", choices=("none", "esm"), default="none",
                        help="Rank valid local proposals with gradients from the frozen ESM scorer before exact ESM/S4PRED evaluation.")
    parser.add_argument("--local-search-pool-size", type=_parse_positive_int, default=None,
                        help="Generate this many valid local proposals per path before shortlisting --local-search-candidates.")
    parser.add_argument("--esm-stall-escape", action=argparse.BooleanOptionalAction, default=False,
                        help="Temporarily explore broader DNA changes when an incumbent protein's ESM score stalls below threshold.")
    parser.add_argument("--esm-stall-threshold", type=float, default=60., help="ESM percentage below which stall escape is eligible (default: 60).")
    parser.add_argument("--esm-stall-patience", type=_parse_positive_int, default=6, help="Windows without a significant ESM gain before escape (default: 6).")
    parser.add_argument("--esm-stall-min-gain", type=float, default=.5, help="ESM percentage-point improvement that resets the stall counter (default: 0.5).")
    parser.add_argument("--esm-escape-rounds", type=_parse_positive_int, default=2, help="Windows per escape burst (default: 2).")
    parser.add_argument("--esm-escape-candidates", type=_parse_positive_int, default=32, help="Extra exact-scored candidates per burst window across all paths (default: 32).")
    parser.add_argument("--esm-escape-max-mutations", type=_parse_positive_int, default=6, help="Maximum simultaneous nucleotide edits in escape proposals (2..12; default: 6).")
    parser.add_argument(
        "--archive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Create a zip archive for this run.",
    )
    parser.add_argument(
        "--notebook-path",
        default="notebooks/convergent_overlapping_gene_generation.ipynb",
        help="Notebook path to load function definitions from.",
    )
    parser.add_argument(
        "--check-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Only validate dependencies and inputs, then exit.",
    )
    parser.add_argument(
        "--setup",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Install dependencies and download/extract S4PRED weights before checks/running.",
    )
    parser.add_argument(
        "--setup-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run setup steps and exit without running optimization.",
    )
    parser.add_argument(
        "--weights-url",
        default=S4PRED_WEIGHTS_URL,
        help="URL for the S4PRED weights tarball.",
    )
    parser.add_argument(
        "--force-weights-download",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Force re-download and extract S4PRED weights even if present.",
    )
    parser.add_argument(
        "--debug-checkpoints",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Print detailed model-loading and inference checkpoints.",
    )
    parser.add_argument(
        "--auto-setup",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically run setup when required deps/weights are missing (default: enabled).",
    )
    parser.add_argument(
        "--esm-device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Device for ESM features. 'auto' tries CUDA then falls back to CPU if needed.",
    )
    parser.add_argument(
        "--esm-batch-size",
        type=_parse_batch_size_arg,
        default="auto",
        help="ESM batch size, or 'auto' for CUDA OOM backoff (default: auto).",
    )
    parser.add_argument(
        "--overlap-batch-size",
        type=_parse_positive_int,
        default=64,
        help="Concurrent overlap search slots; 1 restores sequential inference.",
    )
    parser.add_argument(
        "--candidate-engine",
        choices=("vectorized", "legacy"),
        default="vectorized",
        help="Candidate decoding/validation engine (default: vectorized).",
    )
    parser.add_argument(
        "--overlap-checkpoint", action="append", type=_parse_overlap_checkpoint, default=[],
        metavar="LENGTH=PATH", help="Override a selected overlap checkpoint; repeat for multiple lengths.",
    )
    parser.add_argument(
        "--overlap-shared-checkpoint", metavar="PATH",
        help="Use one length-aware v7 checkpoint for all selected lengths; LENGTH=PATH overrides take precedence.",
    )
    parser.add_argument(
        "--repair-internal-stops", action=argparse.BooleanOptionalAction, default=False,
        help="Repair both coding frames before existing validation; preserve terminals and hard fixed bases.",
    )
    parser.add_argument(
        "--constrained-decoding", action=argparse.BooleanOptionalAction, default=False,
        help="Joint stop-free decoding (fused Triton on CUDA, exact CPU reference otherwise); requires vectorized engine. Refinement checkpoints enable this automatically.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional reproducibility seed for Python, NumPy, and Torch.",
    )
    inference = parser.add_argument_group("overlap prediction and refinement inference")
    inference.add_argument(
        "--predict-only", action="store_true",
        help="Test refinement candidates through the shared CLI generator; export diagnostics without window optimization, ESM, or S4PRED.",
    )
    inference.add_argument("--prediction-max-attempts", type=_parse_positive_int, default=100,
                           help="Total model calls per pair/length in --predict-only, across input orders.")
    inference.add_argument("--prediction-orientation", choices=("both", "forward", "swapped"), default="both")
    inference.add_argument("--prediction-identity-threshold", type=float, default=0.34,
                           help="Minimum overlap identity fraction for each protein in --predict-only.")
    inference.add_argument("--prediction-blosum-threshold", type=float, default=0.0,
                           help="Minimum mean BLOSUM62 for each protein in --predict-only.")
    inference.add_argument("--overlap-num-loops", type=_parse_positive_int, default=None,
                           help="Use fewer recurrent steps; default uses the checkpoint's trained depth.")
    inference.add_argument("--overlap-sampling-mode", choices=("dropout", "eval"), default=None,
                           help="Override model mode in both CLI paths; predict-only defaults to dropout.")
    inference.add_argument("--overlap-attention-dropout", type=float, default=None,
                           help="Attention-weight and attention-output dropout probability.")
    inference.add_argument("--overlap-ffn-dropout", type=float, default=None,
                           help="Shared-block FFN output dropout probability.")
    inference.add_argument("--overlap-output-dropout", type=float, default=None,
                           help="Final model dropout probability, before classification.")
    inference.add_argument("--overlap-prefix-mode", choices=("fixed", "sampled"), default=None,
                           help="Coding prefixes: predict-only defaults to fixed; optimizer defaults to sampled (as in v7 training).")
    inference.add_argument("--overlap-decoding", choices=("auto", "raw", "constrained"), default="auto",
                           help="auto uses constrained decoding for refinement checkpoints; raw tests uncorrected model predictions.")
    inference.add_argument("--overlap-identity-target", type=float, default=None,
                           help="Requested preservation fraction for v7 v4 checkpoints (e.g. 0.42); default 0.34.")
    inference.add_argument("--overlap-path-sampling", choices=("viterbi", "sample"), default="viterbi",
                           help="Maximum-score valid DNA or stochastic sampling among valid complete paths.")
    inference.add_argument("--overlap-temperature", type=float, default=1.0,
                           help="Positive stochastic path-sampling temperature; larger values broaden exploration.")
    inference.add_argument("--overlap-samples-per-forward", type=_parse_positive_int, default=1,
                           help="Valid DNA paths sampled per transformer example; requires --overlap-path-sampling sample. Shares coding prefixes and model dropout within each group.")
    inference.add_argument("--overlap-balance-penalty", type=float, default=None,
                           help="Combined-score points deducted per excess AA identity gap point; auto: 1 for v4, 0 for older models. Set 0 to disable.")
    inference.add_argument("--overlap-balance-tolerance", type=float, default=0.10,
                           help="Free AA identity gap as a fraction (0.10 = 10 percentage points); no upper identity cap.")
    inference.add_argument("--overlap-device", choices=("auto", "cpu", "cuda"), default="auto",
                           help="Model inference device, independent of --esm-device.")
    inference.add_argument("--torch-threads", type=_parse_positive_int, default=None,
                           help="CPU Torch threads; predict-only on CPU defaults to 1 for single-pair calls.")
    parser.add_argument(
        "--profile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Print stage-level inference timing and cache statistics.",
    )
    parser.add_argument(
        "--esm-autocast",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable fp16 autocast for ESM on CUDA (default: disabled for stability).",
    )
    parser.add_argument(
        "--require-esm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail fast if ESM features cannot be computed for a row (default: enabled).",
    )
    parser.add_argument(
        "--display-mode",
        choices=["auto", "plain", "tui", "radar"],
        default="auto",
        help="Output mode: automatic terminal detection (default), plain logs, compact dashboard (tui), or radar. Live views require a supported interactive terminal.",
    )
    parser.add_argument(
        "--display-style",
        choices=["plain", "boxed"],
        default="boxed",
        help="Live view style for tui/radar modes.",
    )
    parser.add_argument(
        "--plot-metric",
        type=_parse_plot_metrics_arg,
        default=list(DEFAULT_PLOT_METRICS),
        help=(
            "Metric(s) to render as live trend plots in --display-mode tui/radar. "
            "Use a comma-separated list (default: Combined,SS_avg,ESM_avg)."
        ),
    )
    return parser.parse_args()


def _parse_plot_metrics_arg(value: str) -> list[str]:
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("At least one plot metric is required.")
    bad = [p for p in parts if p not in ALLOWED_PLOT_METRICS]
    if bad:
        raise argparse.ArgumentTypeError(
            f"Invalid plot metric(s): {', '.join(bad)}. Allowed: {', '.join(ALLOWED_PLOT_METRICS)}"
        )
    # de-duplicate while preserving order
    return list(dict.fromkeys(parts))


def _parse_overlap_lengths(overlap_length_selected: str) -> list[int]:
    try:
        model_numbers = [int(x.strip()) for x in overlap_length_selected.split(",") if x.strip()]
        if not model_numbers:
            model_numbers = [311]
    except Exception:
        model_numbers = [311]
    return model_numbers


def _sanitize_pairs_df(df: pd.DataFrame) -> pd.DataFrame:
    for col in ["aa_seq_1", "aa_seq_2", "aa_seq_1_brackets", "aa_seq_2_brackets"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(r"\s+", "", regex=True)
        else:
            df[col] = ""
    return df


def _normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    total = sum(weights.values())
    if total > 0:
        return {k: v / total for k, v in weights.items()}
    return weights


def _load_notebook_runtime(notebook_path: Path) -> dict:
    with notebook_path.open("r", encoding="utf-8") as f:
        nb = json.load(f)

    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    if len(code_cells) < 4:
        raise RuntimeError("Unexpected notebook layout: missing code cells.")

    deps_cell = "".join(code_cells[1].get("source", []))
    main_cell = "".join(code_cells[2].get("source", []))

    # Guard this notebook call so CLI can run even when CUDA is unavailable.
    main_cell = main_cell.replace(
        "torch.cuda.get_device_name(0)",
        (
            "torch.cuda.get_device_name(0) if torch.cuda.is_available() "
            "else print('CUDA not available; using CPU')"
        ),
    )

    namespace: dict = {"__name__": "__main__"}
    exec(compile(deps_cell, str(notebook_path), "exec"), namespace)
    exec(compile(main_cell, str(notebook_path), "exec"), namespace)
    _register_notebook_classes_for_torch_unpickle(namespace)
    return namespace


def _register_notebook_classes_for_torch_unpickle(namespace: dict) -> None:
    """
    Notebook-trained .pth files may pickle model objects as __main__.TransformerModel.
    Register these classes on the current __main__ module so torch.load can resolve them.
    """
    main_mod = sys.modules.get("__main__")
    if main_mod is None:
        return

    for name in ("TransformerModel", "LoopedTransformerModel", "SinusoidalPositionalEncoding", "TransformerBlock"):
        cls = namespace.get(name)
        if cls is not None:
            setattr(main_mod, name, cls)


def _check_dependencies() -> tuple[list[str], list[str]]:
    required = {
        "torch": "torch",
        "numpy": "numpy",
        "pandas": "pandas",
        "tqdm": "tqdm",
        "Bio": "biopython",
        "openpyxl": "openpyxl",
        "skimage": "scikit-image",
    }
    optional = {
        "esm": "fair-esm",
    }

    missing_required: list[str] = []
    missing_optional: list[str] = []

    for module_name, pip_name in required.items():
        if importlib.util.find_spec(module_name) is None:
            missing_required.append(pip_name)
    for module_name, pip_name in optional.items():
        if importlib.util.find_spec(module_name) is None:
            missing_optional.append(pip_name)

    # De-duplicate while preserving order
    missing_required = list(dict.fromkeys(missing_required))
    missing_optional = list(dict.fromkeys(missing_optional))
    return missing_required, missing_optional


def _expected_weight_files(root_dir: Path) -> list[Path]:
    weights_dir = root_dir.parents[2] / "data/predictors/s4pred/weights"
    return [weights_dir / f"weights_{i}.pt" for i in range(1, 6)]


def _missing_weight_files(root_dir: Path) -> list[Path]:
    return [p for p in _expected_weight_files(root_dir) if not p.exists()]


def _download_and_extract_weights(root_dir: Path, weights_url: str) -> None:
    s4pred_dir = root_dir / "s4pred"
    if not s4pred_dir.exists():
        raise FileNotFoundError(f"s4pred directory not found at: {s4pred_dir}")

    tar_path = s4pred_dir / "weights.tar.gz"
    print(f"[SETUP] Downloading S4PRED weights from: {weights_url}")

    # The S4PRED endpoint currently presents an expired certificate.
    # This mirrors the notebook's wget --no-check-certificate setup.
    ssl_context = ssl.create_default_context()
    ssl_context.check_hostname = False
    ssl_context.verify_mode = ssl.CERT_NONE

    with urllib.request.urlopen(weights_url, context=ssl_context) as response:
        with tar_path.open("wb") as output:
            shutil.copyfileobj(response, output)

    print(f"[SETUP] Extracting weights archive: {tar_path}")
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(path=s4pred_dir)

    try:
        tar_path.unlink()
    except OSError:
        pass


def _run_setup(
    root_dir: Path,
    missing_required: list[str],
    missing_optional: list[str],
    *,
    weights_url: str,
    force_weights_download: bool,
) -> None:
    print(f"[SETUP] Root dir is: {root_dir}")

    # Mirror notebook setup packages and add anything currently missing.
    base_pkgs = ["biopython", "fair-esm", "pandas"]
    install_pkgs = list(dict.fromkeys(base_pkgs + missing_required + missing_optional))
    if install_pkgs:
        print("[SETUP] Installing Python packages:", ", ".join(install_pkgs))
        subprocess.run([os.sys.executable, "-m", "pip", "install", *install_pkgs], check=True)

    missing_weights = _missing_weight_files(root_dir)
    if force_weights_download or missing_weights:
        _download_and_extract_weights(root_dir, weights_url)
    else:
        print("[SETUP] S4PRED weights already present; skipping download.")

    missing_after = _missing_weight_files(root_dir)
    if missing_after:
        raise RuntimeError(
            "S4PRED weights are still missing after setup: "
            + ", ".join(str(p) for p in missing_after)
        )
    print("[SETUP] Setup complete.")


def _remap_model_paths(runtime: dict, root_dir: Path) -> None:
    """
    Remap Colab-style model paths in runtime['model_data'] to local aa_change_models.
    """
    if "model_data" not in runtime:
        return
    model_data = runtime["model_data"]
    if "model_pth_location" not in model_data.columns:
        return

    local_models_dir = root_dir / "aa_change_models"
    remapped = 0
    missing_after = []

    new_paths = []
    for p in model_data["model_pth_location"].astype(str):
        candidate = Path(p)
        if candidate.exists():
            new_paths.append(str(candidate))
            continue

        # Colab absolute path -> local ROOT_DIR + relative tail.
        colab_prefix = "/content/convergent_overlaps_aa_change/"
        if p.startswith(colab_prefix):
            rel = p[len(colab_prefix):]
            candidate = root_dir / rel
        else:
            # Fallback: keep filename and resolve under local aa_change_models.
            candidate = local_models_dir / Path(p).name

        if str(candidate) != p:
            remapped += 1
        if not candidate.exists():
            missing_after.append(str(candidate))
        new_paths.append(str(candidate))

    model_data = model_data.copy()
    model_data["model_pth_location"] = new_paths
    runtime["model_data"] = model_data

    print(f"[INFO] Model path remap count: {remapped}")
    if missing_after:
        preview = ", ".join(missing_after[:3])
        raise RuntimeError(
            "Some model files are missing after path remap. Example(s): "
            + preview
            + f"\nExpected under: {local_models_dir}"
        )


def _validate_s4pred_runtime(runtime: dict, root_dir: Path) -> None:
    s4pred_dir = root_dir / "s4pred"
    if not s4pred_dir.exists():
        raise RuntimeError(f"s4pred directory is missing: {s4pred_dir}")

    fn = runtime.get("predict_secondary_structure")
    if fn is None:
        return
    consts = {c for c in getattr(fn, "__code__", object()).co_consts or () if isinstance(c, str)}
    legacy = "/content/convergent_overlaps_aa_change/s4pred"
    if legacy in consts:
        raise RuntimeError(
            "Legacy Colab S4PRED path detected in running_s4pred.py. "
            "Expected local ROOT_DIR/s4pred. Update running_s4pred.py to use paths.ROOT_DIR."
        )


def _print_model_checkpoint(runtime: dict, length: int) -> None:
    model_data = runtime.get("model_data")
    if model_data is None:
        print("[CHKPT] model_data not available in runtime.", file=sys.stderr)
        return
    if "overlap_length" not in model_data.columns or "model_pth_location" not in model_data.columns:
        print("[CHKPT] model_data missing expected columns.", file=sys.stderr)
        return

    rows = model_data.loc[model_data["overlap_length"] == int(length), ["overlap_length", "model_pth_location"]]
    if rows.empty:
        print(f"[CHKPT] No model_data row for overlap_length={length}.", file=sys.stderr)
        return
    path_str = str(rows.iloc[0]["model_pth_location"])
    p = Path(path_str)
    exists = p.exists()
    size = p.stat().st_size if exists else -1
    print(
        f"[CHKPT] overlap_length={length} model_path={path_str} exists={exists} size={size}",
        file=sys.stderr,
    )


def _enable_debug_checkpoints(runtime: dict) -> None:
    torch_mod = runtime.get("torch")
    if torch_mod is None:
        print("[CHKPT] torch module missing in runtime; cannot hook torch.load", file=sys.stderr)
        return

    orig_torch_load = torch_mod.load

    def _debug_torch_load(*args, **kwargs):
        model_path = args[0] if args else kwargs.get("f", "<unknown>")
        p = Path(str(model_path))
        exists = p.exists()
        size = p.stat().st_size if exists else -1
        print(
            f"[CHKPT] torch.load path={p} exists={exists} size={size} kwargs={list(kwargs.keys())}",
            file=sys.stderr,
        )
        return orig_torch_load(*args, **kwargs)

    torch_mod.load = _debug_torch_load

    if "run_inference_for_models" in runtime:
        orig_run = runtime["run_inference_for_models"]

        def _debug_run_inference_for_models(*args, **kwargs):
            model_nums = args[0] if args else kwargs.get("model_numbers")
            print(
                f"[CHKPT] run_inference_for_models start model_numbers={model_nums}",
                file=sys.stderr,
            )
            try:
                out = orig_run(*args, **kwargs)
                shape = getattr(out, "shape", None)
                print(f"[CHKPT] run_inference_for_models success shape={shape}", file=sys.stderr)
                return out
            except Exception as exc:
                print(f"[CHKPT] run_inference_for_models EXCEPTION: {exc}", file=sys.stderr)
                traceback.print_exc(file=sys.stderr)
                raise

        runtime["run_inference_for_models"] = _debug_run_inference_for_models

    print("[CHKPT] Debug checkpoints enabled.", file=sys.stderr)


def _configure_and_validate_esm(runtime: dict, args: argparse.Namespace) -> None:
    """
    Configure ESM runtime knobs and validate ESM can produce features.
    Falls back from CUDA -> CPU in auto mode if CUDA ESM fails.
    """
    if not runtime.get("_ESM_AVAILABLE", False):
        raise RuntimeError(
            "ESM is not available in runtime (fair-esm import failed). "
            "Install with: pip install fair-esm"
        )

    torch_mod = runtime.get("torch")
    if torch_mod is None:
        raise RuntimeError("Torch not available in runtime; cannot configure ESM.")

    want_device = args.esm_device
    if want_device == "auto":
        device = torch_mod.device("cuda" if torch_mod.cuda.is_available() else "cpu")
    else:
        if want_device == "cuda" and not torch_mod.cuda.is_available():
            raise RuntimeError("Requested --esm-device cuda but CUDA is not available.")
        device = torch_mod.device(want_device)

    runtime["ESM_DEVICE"] = device
    runtime["ESM_BATCH_SIZE"] = (
        "auto" if str(args.esm_batch_size).lower() == "auto"
        else max(1, int(args.esm_batch_size))
    )
    runtime["USE_AUTOCast_FP16_IF_CUDA"] = bool(args.esm_autocast)
    runtime["USE_MODEL_FP16"] = False
    print(
        f"[INFO] ESM config: device={runtime['ESM_DEVICE']} "
        f"batch_size={runtime['ESM_BATCH_SIZE']} autocast={runtime['USE_AUTOCast_FP16_IF_CUDA']}"
    )

    try:
        runtime["_load_esm_model"]()
        print("[INFO] ESM model load passed; first-row contacts will validate inference.")
        return
    except Exception as e:
        if args.esm_device == "auto" and device.type == "cuda":
            print(f"[WARN] ESM CUDA preflight failed, retrying on CPU. Error: {e}")
            runtime["ESM_DEVICE"] = torch_mod.device("cpu")
            runtime["USE_AUTOCast_FP16_IF_CUDA"] = False
            runtime["USE_MODEL_FP16"] = False
            runtime["ESM_BATCH_SIZE"] = 1
            try:
                runtime["_load_esm_model"]()
                print("[INFO] ESM model load passed on CPU fallback.")
                return
            except Exception as e2:
                raise RuntimeError(f"ESM preflight failed on CUDA and CPU fallback. CUDA error: {e}; CPU error: {e2}") from e2
        raise RuntimeError(f"ESM preflight failed on device={device}. Error: {e}") from e


def _ensure_esm_for_row(runtime: dict, seq1: str, seq2: str) -> None:
    """
    Validate ESM features for the row's original split sequences.
    Raises if ESM cannot produce/cache features for either sequence.
    """
    s1 = seq1.strip().replace(" ", "").strip("*")
    s2 = seq2.strip().replace(" ", "").strip("*")
    concat = runtime["process_sequences"](s1, s2)
    aa1, aa2 = runtime["split_sequence"](concat)
    try:
        runtime["esm_contacts_cached"]([aa1, aa2])
    except Exception as cuda_error:
        state = runtime.get("_runtime_state")
        auto_device = getattr(state, "esm_device", None) == "auto"
        current_device = runtime.get("ESM_DEVICE")
        if not auto_device or getattr(current_device, "type", None) != "cuda":
            raise
        print(f"[WARN] First-row ESM CUDA check failed, retrying on CPU. Error: {cuda_error}")
        torch_mod = runtime["torch"]
        runtime["ESM_DEVICE"] = torch_mod.device("cpu")
        runtime["USE_AUTOCast_FP16_IF_CUDA"] = False
        runtime["USE_MODEL_FP16"] = False
        runtime["ESM_BATCH_SIZE"] = 1
        runtime["ESM_MODEL_RUNTIME"] = None
        runtime["ESM_EFFECTIVE_BATCH_SIZE"] = None
        runtime["ESM_EMB_CACHE"].clear()
        runtime["ESM_CONT_CACHE"].clear()
        runtime["ESM_PAIR_METRIC_CACHE"].clear()
        runtime["esm_contacts_cached"]([aa1, aa2])

    cont_cache = runtime.get("ESM_CONT_CACHE", {})
    missing = []
    if aa1 not in cont_cache:
        missing.append("seq1")
    if aa2 not in cont_cache:
        missing.append("seq2")
    if missing:
        raise RuntimeError(f"ESM cache missing after feature pass for: {', '.join(missing)}")


def _model_checkpoint_overrides(args):
    """Keep the existing per-length dispatch table while sharing one v7 path."""
    shared = args.overlap_shared_checkpoint
    if shared and args.candidate_engine != "vectorized":
        raise ValueError("--overlap-shared-checkpoint requires --candidate-engine vectorized.")
    overrides = ({length: shared for length in _parse_overlap_lengths(args.overlap_length_selected)}
                 if shared else {})
    overrides.update(args.overlap_checkpoint)
    return overrides


def _overlap_inference_options(args):
    return OverlapInferenceConfig(
        num_loops=args.overlap_num_loops,
        sampling_mode=args.overlap_sampling_mode or ("dropout" if args.predict_only else None),
        attention_dropout=args.overlap_attention_dropout,
        ffn_dropout=args.overlap_ffn_dropout,
        output_dropout=args.overlap_output_dropout,
        prefix_mode=args.overlap_prefix_mode or ("fixed" if args.predict_only else "sampled"),
        decoding=args.overlap_decoding,
        identity_target=args.overlap_identity_target,
        path_sampling=args.overlap_path_sampling,
        temperature=args.overlap_temperature,
        samples_per_forward=args.overlap_samples_per_forward,
        balance_penalty_weight=args.overlap_balance_penalty,
        balance_tolerance=args.overlap_balance_tolerance,
    )


def _run_prediction_cli(args, root_dir, working_dir, excel_path, inference_options):
    """Use the optimizer runtime without initializing structure-scoring services."""
    from overlap_runtime.prediction import (
        run_prediction_table, validate_prediction_models, validate_prediction_settings, prepare_prediction_row,
    )

    if args.candidate_engine != "vectorized":
        raise ValueError("--predict-only requires --candidate-engine vectorized.")
    if args.repair_internal_stops:
        raise ValueError("--predict-only uses v5 raw/constrained decoding; omit --repair-internal-stops.")
    validate_prediction_settings(args.prediction_max_attempts, args.prediction_orientation,
                                 args.prediction_identity_threshold, args.prediction_blosum_threshold)
    runtime = create_runtime(
        root_dir, require_esm=False, candidate_engine=args.candidate_engine, seed=args.seed,
        constrained_decoding=args.constrained_decoding,
        model_checkpoints=_model_checkpoint_overrides(args), overlap_inference=inference_options,
        overlap_device=args.overlap_device,
    )
    if args.torch_threads is not None or runtime["device"].type == "cpu":
        runtime["torch"].set_num_threads(args.torch_threads or 1)
    runtime["OVERLAP_BATCH_SIZE"] = args.overlap_batch_size
    runtime["PROFILE_ENABLED"] = args.profile
    runtime["reset_profile_stats"]()
    lengths = _parse_overlap_lengths(args.overlap_length_selected)
    _remap_model_paths(runtime, root_dir)
    pairs = runtime["load_pairs_table"](str(excel_path), require_brackets=False)
    if not {"aa_seq_1", "aa_seq_2"} <= set(pairs.columns):
        raise ValueError("Prediction table needs aa_seq_1 and aa_seq_2 columns.")
    if args.start_row < 1 or (args.end_row and args.end_row < args.start_row):
        raise ValueError("Use a valid 1-based row range; --end-row 0 means the end.")
    pairs = pairs.iloc[args.start_row - 1:args.end_row or None]
    if pairs.empty:
        raise ValueError("No input rows selected for prediction.")
    if args.check_only:
        validate_prediction_models(runtime, lengths)
        for _, row in pairs.iterrows():
            proteins = prepare_prediction_row(row)
            for length in lengths:
                if any(3 * len(protein) < length for protein in proteins):
                    raise ValueError("Selected overlap exceeds the processed coding sequence.")
        print("[OK] Prediction inputs, checkpoint, tokenizers, and inference settings validated.")
        return 0
    output_dir = working_dir / f"overlap_predictions_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1000000:06d}"
    errors = run_prediction_table(
        runtime, pairs, lengths, output_dir, max_attempts=args.prediction_max_attempts,
        orientation=args.prediction_orientation,
        identity_threshold=args.prediction_identity_threshold,
        blosum_threshold=args.prediction_blosum_threshold,
    )
    if args.profile:
        report = runtime["profile_report"]()
        (output_dir / "profile.json").write_text(json.dumps(report, indent=2) + "\n")
        print(safe_output("\n".join(profile_lines(report) + path_lines("Full profile", output_dir / "profile.json", completion_width()))))
    if args.archive:
        print("[PREDICT] Archive:", shutil.make_archive(str(output_dir), "zip", root_dir=output_dir))
    return 1 if errors else 0


def main() -> int:
    args = parse_args()
    run_started = time.monotonic()

    root_dir = ROOT_DIR.resolve()
    working_dir = (root_dir / args.working_dir).resolve()
    excel_path = Path(args.excel_path)
    if not excel_path.is_absolute():
        excel_path = (root_dir / excel_path).resolve()

    if not excel_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {excel_path}")

    inference_options = _overlap_inference_options(args)
    esm_escape_config = ESMEscapeConfig(
        enabled=args.esm_stall_escape, threshold=args.esm_stall_threshold, patience=args.esm_stall_patience,
        min_gain=args.esm_stall_min_gain, rounds=args.esm_escape_rounds,
        candidates=args.esm_escape_candidates, max_mutations=args.esm_escape_max_mutations)
    if esm_escape_config.enabled and (args.predict_only or not args.keep_parent or args.search_beam_width < 2):
        raise ValueError("--esm-stall-escape requires optimization, --keep-parent, and --search-beam-width at least 2.")
    if not math.isfinite(args.subsequent_identity_threshold) or not 0 <= args.subsequent_identity_threshold <= 1:
        raise ValueError("--subsequent-identity-threshold must be a finite fraction in [0, 1].")
    if args.local_search_candidates < 0:
        raise ValueError("--local-search-candidates must be nonnegative.")
    if args.local_search_pool_size is not None and args.local_search_pool_size < args.local_search_candidates:
        raise ValueError("--local-search-pool-size must be at least --local-search-candidates.")
    if args.local_search_guidance == "esm" and not args.local_search_candidates:
        raise ValueError("--local-search-guidance esm requires positive --local-search-candidates.")
    if args.search_beam_width > 1 and not args.keep_parent:
        raise ValueError("--search-beam-width above 1 requires --keep-parent.")
    if args.predict_only:
        if args.setup or args.setup_only:
            raise ValueError("Run --setup separately from --predict-only.")
        return _run_prediction_cli(args, root_dir, working_dir, excel_path, inference_options)

    checklist = (not (args.setup or args.setup_only or args.check_only or args.debug_checkpoints)
                 and resolve_display_mode(args.display_mode) != "plain")
    if checklist:
        print("GUIDED REFINEMENT    Checking dependencies and files...", flush=True)
    missing_required, missing_optional = _check_dependencies()
    missing_weights = _missing_weight_files(root_dir)

    needs_setup = bool(missing_required or missing_weights)
    if args.auto_setup and needs_setup and not args.setup_only and not args.setup:
        print("[INFO] Missing requirements detected; running automatic setup.")
        _run_setup(
            root_dir,
            missing_required,
            missing_optional,
            weights_url=args.weights_url,
            force_weights_download=bool(args.force_weights_download),
        )
        missing_required, missing_optional = _check_dependencies()
        missing_weights = _missing_weight_files(root_dir)

    if args.setup or args.setup_only:
        _run_setup(
            root_dir,
            missing_required,
            missing_optional,
            weights_url=args.weights_url,
            force_weights_download=bool(args.force_weights_download),
        )
        missing_required, missing_optional = _check_dependencies()
        missing_weights = _missing_weight_files(root_dir)

    if args.setup_only:
        return 0

    if missing_required:
        pkg_line = " ".join(missing_required)
        raise RuntimeError(
            "Missing required dependencies for notebook runtime: "
            + ", ".join(missing_required)
            + f"\nInstall with:\n  pip install {pkg_line}"
        )
    if missing_optional:
        print(
            "[WARN] Optional packages not found (needed only for ESM/contact-map paths): "
            + ", ".join(missing_optional)
        )
    if missing_weights:
        weights_dir = root_dir.parents[2] / "data/predictors/s4pred/weights"
        raise RuntimeError(
            "Missing S4PRED model weights in: "
            + str(weights_dir)
            + "\nRun setup with:\n  python run_overlap_cli.py --setup --check-only"
        )

    if args.check_only:
        print("[OK] Dependency and input checks passed.")
        return 0

    model_numbers = _parse_overlap_lengths(args.overlap_length_selected)
    if checklist:
        print(safe_output("  ✓ Required files ready    Loading runtime..."), flush=True)
    else:
        print(f"[INFO] model_numbers -> {model_numbers}")
    if args.notebook_path:
        print(
            "[WARN] --notebook-path is accepted for compatibility but ignored in modular CLI."
        )
    if not checklist:
        print("[INFO] Loading modular runtime from overlap_runtime.notebook_api")

    os.makedirs(working_dir, exist_ok=True)

    runtime = create_runtime(
        root_dir,
        esm_device=args.esm_device,
        esm_batch_size=args.esm_batch_size,
        esm_autocast=args.esm_autocast,
        require_esm=args.require_esm,
        reset_caches_per_row=args.reset_caches_per_row,
        debug_checkpoints=args.debug_checkpoints,
        candidate_engine=args.candidate_engine,
        seed=args.seed,
        repair_internal_stops=args.repair_internal_stops,
        constrained_decoding=args.constrained_decoding,
        model_checkpoints=_model_checkpoint_overrides(args),
        overlap_inference=inference_options,
        overlap_device=args.overlap_device,
    )
    if args.torch_threads is not None:
        runtime["torch"].set_num_threads(args.torch_threads)

    if "load_pairs_table" not in runtime or "optimize_pair_and_save" not in runtime:
        raise RuntimeError(
            "Missing required runtime functions: load_pairs_table or optimize_pair_and_save."
        )

    _remap_model_paths(runtime, root_dir)
    if checklist:
        print(safe_output("  ✓ Runtime ready           Checking predictors..."), flush=True)
    _validate_s4pred_runtime(runtime, root_dir)
    _configure_and_validate_esm(runtime, args)
    if args.debug_checkpoints:
        _enable_debug_checkpoints(runtime)

    runtime["RESET_CACHES_PER_ROW"] = bool(args.reset_caches_per_row)
    runtime["OVERLAP_BATCH_SIZE"] = args.overlap_batch_size
    runtime["CANDIDATE_ENGINE"] = args.candidate_engine
    runtime["RUN_SEED"] = args.seed
    runtime["PROFILE_ENABLED"] = bool(args.profile)
    if args.profile:
        runtime["reset_profile_stats"]()
    if checklist:
        print(safe_output("  ✓ Predictor checks done   Reading input..."), flush=True)
    else:
        print(f"[INFO] RESET_CACHES_PER_ROW -> {runtime['RESET_CACHES_PER_ROW']}")
        print(f"[INFO] OVERLAP_BATCH_SIZE -> {runtime['OVERLAP_BATCH_SIZE']}")
        print(f"[INFO] CANDIDATE_ENGINE -> {runtime['CANDIDATE_ENGINE']}")
        print(f"[INFO] RUN_SEED -> {runtime['RUN_SEED']}")
        print(f"[INFO] REPAIR_INTERNAL_STOPS -> {runtime['REPAIR_INTERNAL_STOPS']}")
        if args.overlap_checkpoint or args.overlap_shared_checkpoint:
            print(f"[INFO] Checkpoint overrides -> {runtime['_runtime_state'].model_checkpoints}")
        print("[INFO] Loading pairs table...")
    pairs_df = runtime["load_pairs_table"](str(excel_path))
    pairs_df = _sanitize_pairs_df(pairs_df)

    s_row = max(1, int(args.start_row))
    e_row = int(args.end_row) if args.end_row > 0 else None
    if e_row is not None and e_row < s_row:
        raise ValueError(
            f"Invalid row range: start_row={s_row}, end_row={e_row}. "
            "Use --end-row 0 to process to the end."
        )
    start_idx = s_row - 1
    df_slice = pairs_df.iloc[start_idx:e_row] if e_row is not None else pairs_df.iloc[start_idx:]
    if checklist:
        print(safe_output(f"  ✓ Input ready             Rows {len(df_slice)} · Lengths {len(model_numbers)}"))
    else:
        print(f"[INFO] Will process {len(df_slice)} rows (rows {s_row} to {'end' if e_row is None else e_row}).")

    override_weights = {
        "ss": float(args.ss_w),
        "sub": float(args.sub_w),
        "aln": float(args.aln_w),
        "esm": float(args.esm_w),
    }
    if args.normalize_override_weights:
        override_weights = _normalize_weights(override_weights)
    if not checklist:
        print("[INFO] Override weights (normalized if requested):", override_weights)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    overall_base = working_dir / f"convergent_overlap_run_{timestamp}"
    os.makedirs(overall_base, exist_ok=True)
    (overall_base / "overlap_inference.json").write_text(json.dumps({
        "inference": asdict(inference_options), "device": str(runtime["device"]),
        "model_checkpoints": runtime["_runtime_state"].model_checkpoints,
        "seed": args.seed,
        "optimization_attempts": args.optimization_attempts,
        "search": {"beam_width": args.search_beam_width, "keep_parent": args.keep_parent,
                   "subsequent_identity_threshold": args.subsequent_identity_threshold,
                   "local_search_candidates": args.local_search_candidates,
                   "local_search_guidance": args.local_search_guidance,
                   "local_search_pool_size": args.local_search_pool_size,
                   "esm_escape": asdict(esm_escape_config),
                   "first_pass_iterations": args.first_pass_iters,
                   "initial_pass_iterations": args.initial_pass_iters,
                   "second_pass_iterations": args.second_pass_iters},
    }, indent=2) + "\n")

    all_out_files: list[str] = []

    for length_index, length in enumerate(model_numbers):
        if not checklist:
            print("\n" + "#" * 80)
            print(f"[INFO] Starting processing for overlap_length = {length}")
        length_dir = overall_base / f"len_{length}"
        os.makedirs(length_dir, exist_ok=True)

        runtime["CURRENT_OVERLAP_LENGTH"] = int(length)
        runtime["model_numbers"] = [int(length)]
        runtime["CURRENT_OUTPUT_DIR"] = str(length_dir)
        runtime["working_directory"] = str(length_dir)
        runtime["working_dir"] = str(length_dir)
        if not checklist:
            print(f"[INFO] Active model_numbers for this length: {runtime['model_numbers']}")
        if args.debug_checkpoints:
            _print_model_checkpoint(runtime, int(length))

        for row_index, (i, row) in enumerate(df_slice.iterrows(), start=1):
            row_display_num = i + 1
            if checklist:
                print(safe_output(f"\nPreparing row {row_display_num} · {length} nt..."), flush=True)
            else:
                print("\n" + "-" * 60)
                print(f"[ROW] length={length} | Processing row {row_display_num} (index {i}) ...")

            seq1 = row.get("aa_seq_1")
            seq2 = row.get("aa_seq_2")
            seq1_bracket = row.get("aa_seq_1_brackets", "")
            seq2_bracket = row.get("aa_seq_2_brackets", "")

            if not seq1_bracket or str(seq1_bracket).strip() == "" or str(seq1_bracket).lower() in ("nan", "none"):
                seq1_bracket = seq1
            if not seq2_bracket or str(seq2_bracket).strip() == "" or str(seq2_bracket).lower() in ("nan", "none"):
                seq2_bracket = seq2

            if not isinstance(seq1, str) or not isinstance(seq2, str) or not seq1 or not seq2:
                print(f"[WARN] Row {row_display_num}: missing/invalid sequences, skipping.")
                continue

            if args.require_esm:
                try:
                    _ensure_esm_for_row(runtime, seq1, seq2)
                    if not checklist:
                        print(f"[INFO] ESM row precheck passed for row {row_display_num}.")
                except Exception as e:
                    raise RuntimeError(
                        f"ESM is required but failed before optimization for row {row_display_num}: {e}"
                    ) from e

            if args.use_row_weights:
                try:
                    row_weights = {
                        "ss": float(row.get("ss", args.ss_w)),
                        "sub": float(row.get("sub", args.sub_w)),
                        "aln": float(row.get("aln", args.aln_w)),
                        "esm": float(row.get("esm", args.esm_w)),
                    }
                    total = sum(row_weights.values())
                    if total > 0:
                        row_weights = {k: v / total for k, v in row_weights.items()}
                    if not checklist:
                        joined = ", ".join([f"{k}={v:.3f}" for k, v in row_weights.items()])
                        print(f"Row {row_display_num} weights: {joined}")
                except Exception as exc:
                    print(f"[WARN] Row {row_display_num}: invalid weights, falling back to override. {exc}")
                    row_weights = override_weights
            else:
                row_weights = override_weights

            live_row = resolve_display_mode(args.display_mode) != "plain"
            try:
                if live_row:
                    state = TuiState(
                        overlap_length=int(length),
                        row_display_num=int(row_display_num),
                        plot_metrics=args.plot_metric,
                        display_mode=args.display_mode,
                        display_style=args.display_style,
                        batch_position=length_index * len(df_slice) + row_index,
                        batch_total=len(model_numbers) * len(df_slice),
                    )

                    def run_optimize():
                        return runtime["optimize_pair_and_save"](
                            seq1,
                            seq2,
                            seq1_bracket,
                            seq2_bracket,
                            row_display_num,
                            row_weights,
                            first_pass_iterations=args.first_pass_iters,
                            second_pass_iterations=args.second_pass_iters,
                            optimization_attempts=args.optimization_attempts,
                            search_beam_width=args.search_beam_width,
                            keep_parent=args.keep_parent,
                            subsequent_identity_threshold=args.subsequent_identity_threshold,
                            local_search_candidates=args.local_search_candidates,
                            initial_pass_iterations=args.initial_pass_iters,
                            local_search_guidance=args.local_search_guidance,
                            local_search_pool_size=args.local_search_pool_size,
                            esm_escape_config=esm_escape_config,
                        )

                    with LiveDisplay(state):
                        out_path = run_optimize()
                    sys.stdout.write(safe_output(state.final_summary_box(out_path, relative_to=overall_base) + "\n"))
                    sys.stdout.flush()
                else:
                    out_path = runtime["optimize_pair_and_save"](
                        seq1,
                        seq2,
                        seq1_bracket,
                        seq2_bracket,
                        row_display_num,
                        row_weights,
                        first_pass_iterations=args.first_pass_iters,
                        second_pass_iterations=args.second_pass_iters,
                        optimization_attempts=args.optimization_attempts,
                        search_beam_width=args.search_beam_width,
                        keep_parent=args.keep_parent,
                        subsequent_identity_threshold=args.subsequent_identity_threshold,
                        local_search_candidates=args.local_search_candidates,
                        initial_pass_iterations=args.initial_pass_iters,
                        local_search_guidance=args.local_search_guidance,
                        local_search_pool_size=args.local_search_pool_size,
                        esm_escape_config=esm_escape_config,
                    )
                if out_path:
                    all_out_files.append(out_path)
                    if not live_row:
                        print(f"[OK] Wrote: {out_path}")
            except Exception:
                print(f"[ERROR] Row {row_display_num}: exception during optimize_pair_and_save:")
                traceback.print_exc()

    diagnostics = []
    report = None
    if args.profile:
        report = runtime["profile_report"]()
        (overall_base / "profile.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        diagnostics.append("profile.json")

    if runtime["CONSTRAINED_DECODE_STATS"]:
        decode_path = overall_base / "constrained_decode_stats.json"
        decode_path.write_text(json.dumps(dict(runtime["CONSTRAINED_DECODE_STATS"]), indent=2) + "\n")
        diagnostics.append(decode_path.name)

    if args.repair_internal_stops:
        audit_path = overall_base / "stop_repair_audit.json"
        audit_path.write_text(json.dumps({
            "stats": dict(runtime["STOP_REPAIR_STATS"]),
            "last_candidates": list(runtime["STOP_REPAIR_AUDIT"]),
            "audit_capacity": runtime["STOP_REPAIR_AUDIT"].maxlen,
        }, indent=2) + "\n")
        diagnostics.append(audit_path.name)

    overall_archive = None
    if args.archive:
        try:
            archive_base = working_dir / f"convergent_overlap_outputs_{timestamp}"
            overall_archive = shutil.make_archive(str(archive_base), "zip", root_dir=str(overall_base))
        except Exception:
            print("\n[WARN] Failed to create overall archive:")
            traceback.print_exc()

    print(safe_output(run_completion(
        overall_base, len(all_out_files), time.monotonic() - run_started,
        archive=overall_archive, report=report, diagnostics=diagnostics)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
