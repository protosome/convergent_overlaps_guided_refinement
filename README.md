![Convergent overlapping gene design header](assets/guided_refinement_header.svg)

# Convergent overlapping gene design

Generate candidate DNA overlaps for two protein targets encoded on opposite strands.
This repository contains the shared guided model, its checkpoint, constrained decoder,
and command-line design workflow.

The model supports overlap lengths from **301 to 312 nucleotides** and requested amino
acid identity targets from **0.30 to 0.75**. One checkpoint serves all supported lengths.
The default identity goal is 0.34. Each protein is compared with its own target;
requested identity is a lower-bound goal and may not be attainable for every pair.

The search scores DNA candidates using sequence identity, substitution similarity,
predicted secondary-structure agreement, and ESM contact-map similarity. These scores
are computational measures, not experimental validation of protein function.

## Install

Use Python 3.12 and a PyTorch installation appropriate for your CPU or CUDA hardware.
From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

A CUDA-capable NVIDIA GPU is recommended for full search. CPU inference is supported.
Triton is optional; constrained decoding has a CPU implementation.

## Check the model and try prediction

The shared checkpoint and tokenizers are bundled. No training corpus or structural
predictor weights are needed for model-only prediction:

```bash
python scripts/check_runtime.py
python scripts/run_design.py --predict-only --check-only --overlap-device cpu
python scripts/run_design.py --predict-only --overlap-device cpu \
  --prediction-max-attempts 2 --start-row 1 --end-row 1 --seed 44 --no-archive
```

The small synthetic [`examples/pairs.csv`](examples/pairs.csv) demonstrates the input
format. It is not a benchmark or a known successful design. A completed prediction
run can report no accepted candidates.

## Check the structural predictors

The S4PRED ensemble and ESM contact-regression weights are bundled in
`data/predictors/` for full structural scoring. The ESM2 model (about 128 MiB)
downloads from upstream on first use and is cached locally. Check that the
predictors load correctly:

```bash
python scripts/check_runtime.py --predictors
```

See [`data/predictors/README.md`](data/predictors/README.md) for the expected layout.
The check and full design runs download missing ESM weights automatically; the
first use needs internet access. Later runs reuse the cache. The CLI launcher
selects these local assets automatically.

## Run your own protein pairs

Supply a CSV or Excel workbook with these columns:

| Column | Contents |
| --- | --- |
| `aa_seq_1`, `aa_seq_2` | The two amino acid targets. |
| `aa_seq_1_brackets`, `aa_seq_2_brackets` | The same sequences, with protected blocks in square brackets where needed. Copy the plain sequences when no blocks are protected. |

Optional `ss`, `sub`, `aln`, and `esm` columns provide per-row scoring weights.
Model-only prediction needs just the two plain sequence columns and does not apply
bracket constraints. The runtime uses a C-terminal coding window of up to 104 amino
acids plus a terminal stop, with first-residue M normalization. Use standard amino
acid symbols and targets of at least 104 residues for the full 301-312 nt range.

Run a setup check and a single input row:

```bash
python scripts/run_design.py --excel-path examples/pairs.csv --check-only
python scripts/run_design.py \
  --excel-path /path/to/pairs.xlsx \
  --working-dir results/custom_run \
  --overlap-length-selected 310 \
  --start-row 1 --end-row 1 \
  --overlap-device auto --esm-device auto --seed 44
```

Input and output paths passed to `scripts/run_design.py` resolve from your current
working directory. The launcher chooses the bundled shared checkpoint and local
predictor cache automatically. Pass `--overlap-shared-checkpoint PATH` to use another
compatible checkpoint. Dependency installation and S4PRED weight setup require
`--auto-setup` or `--setup`. ESM downloads missing weights independently of those
flags when the model loads; `--check-only` does not load or download ESM.

Rows are one-based, excluding the header; `--end-row 0` processes all remaining rows.
Use a comma-separated length list, such as `--overlap-length-selected 310,311,312`,
to test several lengths. Start with one row and length before scaling up. Full search
on CPU can be slow; use `--overlap-device cpu --esm-device cpu` when needed. Lower
`--overlap-batch-size` from 64 if GPU memory is limited.

Each run writes a timestamped folder below `--working-dir`, with resolved settings,
per-length candidate files, and scoring or prediction diagnostics. ZIP archives are
created by default; pass `--no-archive` to omit them.

See [`docs/CLI.md`](docs/CLI.md) for model, decoding, identity, search, device, and
output options, or run `python scripts/run_design.py --help`.

## Package contents and article materials

| Path | Purpose |
| --- | --- |
| `scripts/run_design.py` | User-facing launcher for the shared-model CLI. |
| `scripts/check_runtime.py` | CPU model check, with optional predictor checks. |
| `code/design/guided/` | Inference, decoding, search, scoring, S4PRED source, and runtime tokenizers. |
| `data/checkpoints/guided/` | Shared checkpoint and model configuration. |
| `examples/pairs.csv` | Small synthetic input-format example. |
| `data/predictors/` | Bundled S4PRED/contact-regression weights and the ESM2 download cache. |

The companion [Zenodo package](../zenodo/README.md) contains the article's study data,
original-model comparator, benchmark launchers, analyses, training code and notebook,
logs, split manifests, and reproduction instructions. It also includes a copy of the
guided runtime and checkpoint so the article archive can run independently. The
synthetic training corpus is referenced in the manuscript and is not duplicated.
Manuscript sources are maintained separately from both release packages.

This work builds on the [original convergent overlap design tool](https://github.com/protosome/convergent_overlaps_aa_change).
Please cite the accompanying manuscript. See [`LICENSE.txt`](LICENSE.txt) and
[`docs/licenses_and_sources.md`](docs/licenses_and_sources.md) for project and
third-party notices. GitHub URL and Zenodo DOI will be added when the deposits exist.
