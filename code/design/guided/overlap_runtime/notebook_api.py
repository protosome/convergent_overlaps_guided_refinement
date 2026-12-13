from __future__ import annotations

import sys
from pathlib import Path
from collections.abc import MutableMapping

from .state import RuntimeState
from .config import OverlapInferenceConfig


class RuntimeNamespace(MutableMapping):
    """Dict-like adapter that proxies keys to module globals."""

    def __init__(self, module):
        self._module = module

    def __getitem__(self, key):
        return getattr(self._module, key)

    def __setitem__(self, key, value):
        setattr(self._module, key, value)

    def __delitem__(self, key):
        delattr(self._module, key)

    def __iter__(self):
        return iter(self._module.__dict__)

    def __len__(self):
        return len(self._module.__dict__)

    def __contains__(self, key):
        return hasattr(self._module, key)


def _register_notebook_classes_for_torch_unpickle(core_module) -> None:
    main_mod = sys.modules.get("__main__")
    if main_mod is None:
        return
    for name in ("TransformerModel", "LoopedTransformerModel", "SinusoidalPositionalEncoding", "TransformerBlock"):
        cls = getattr(core_module, name, None)
        if cls is not None:
            setattr(main_mod, name, cls)


def create_runtime(
    root_dir: Path,
    *,
    esm_device: str = "auto",
    esm_batch_size: int | str = "auto",
    esm_autocast: bool = False,
    require_esm: bool = True,
    reset_caches_per_row: bool = False,
    debug_checkpoints: bool = False,
    candidate_engine: str = "vectorized",
    seed: int | None = None,
    repair_internal_stops: bool = False,
    constrained_decoding: bool = False,
    model_checkpoints: dict[int, str | Path] | None = None,
    overlap_inference: OverlapInferenceConfig | None = None,
    overlap_device: str = "auto",
):
    overlap_inference = overlap_inference or OverlapInferenceConfig()
    if overlap_device not in ("auto", "cpu", "cuda"):
        raise ValueError("overlap_device must be auto, cpu, or cuda.")
    if not isinstance(repair_internal_stops, bool):
        raise ValueError("repair_internal_stops must be True or False.")
    if not isinstance(constrained_decoding, bool):
        raise ValueError("constrained_decoding must be True or False.")
    if constrained_decoding and candidate_engine != "vectorized":
        raise ValueError("Constrained decoding requires candidate_engine='vectorized'.")
    if constrained_decoding and overlap_inference.decoding == "raw":
        raise ValueError("Raw inference cannot be combined with constrained_decoding=True.")
    if overlap_inference.decoding == "constrained" and candidate_engine != "vectorized":
        raise ValueError("Constrained decoding requires candidate_engine='vectorized'.")
    from . import notebook_core as core
    from .models import configure_model_checkpoints

    configured_checkpoints = configure_model_checkpoints(root_dir, model_checkpoints)

    state = RuntimeState(
        root_dir=Path(root_dir).resolve(),
        esm_device=esm_device,
        esm_batch_size=esm_batch_size,
        esm_autocast=esm_autocast,
        require_esm=require_esm,
        reset_caches_per_row=reset_caches_per_row,
        debug_checkpoints=debug_checkpoints,
        candidate_engine=candidate_engine,
        seed=seed,
        repair_internal_stops=repair_internal_stops,
        constrained_decoding=constrained_decoding,
        model_checkpoints=configured_checkpoints,
        overlap_inference=overlap_inference,
        overlap_device=overlap_device,
    )

    core.ROOT_DIR = state.root_dir
    if overlap_device == "cuda" and not core.torch.cuda.is_available():
        raise ValueError("CUDA was requested for overlap inference but is unavailable.")
    core.device = core.torch.device(
        "cuda" if core.torch.cuda.is_available() else "cpu"
    ) if overlap_device == "auto" else core.torch.device(overlap_device)
    core.RESET_CACHES_PER_ROW = bool(reset_caches_per_row)
    core.ESM_BATCH_SIZE = esm_batch_size
    core.USE_AUTOCast_FP16_IF_CUDA = bool(esm_autocast)
    core.CANDIDATE_ENGINE = str(candidate_engine)
    core.RUN_SEED = seed
    core.REPAIR_INTERNAL_STOPS = repair_internal_stops
    core.CONSTRAINED_DECODING = constrained_decoding
    core.OVERLAP_INFERENCE_CONFIG = overlap_inference
    core.CONSTRAINED_DECODE_STATS.clear()
    core.STOP_REPAIR_STATS.clear()
    core.STOP_REPAIR_AUDIT.clear()
    if seed is not None:
        core.random.seed(int(seed))
        core.np.random.seed(int(seed))
        core.torch.manual_seed(int(seed))
        if core.torch.cuda.is_available():
            core.torch.cuda.manual_seed_all(int(seed))
    if esm_device == "auto":
        core.ESM_DEVICE = core.torch.device("cuda" if core.torch.cuda.is_available() else "cpu")
    else:
        core.ESM_DEVICE = core.torch.device(esm_device)
    # Device/dtype are part of the ESM cache key; force a fresh runtime if a
    # caller creates a second runtime with different settings.
    core.ESM_MODEL_RUNTIME = None
    core.ESM_EFFECTIVE_BATCH_SIZE = None
    _register_notebook_classes_for_torch_unpickle(core)

    runtime = RuntimeNamespace(core)
    runtime["_runtime_state"] = state
    return runtime


def load_pairs_table(path: str):
    from .notebook_core import load_pairs_table as _load_pairs_table

    return _load_pairs_table(path)


def optimize_pair_and_save(*args, **kwargs):
    from .notebook_core import optimize_pair_and_save as _optimize_pair_and_save

    return _optimize_pair_and_save(*args, **kwargs)


def run_batch_from_table(*args, **kwargs):
    from .pipeline import run_batch_from_table as _run_batch_from_table

    return _run_batch_from_table(*args, **kwargs)
