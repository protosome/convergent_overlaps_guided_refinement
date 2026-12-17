![Convergent overlapping gene design header](assets/convergent_workflow.gif)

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
Read the [accompanying manuscript](https://www.preprints.org/manuscript/202612.1855).

[Install](#install) / [Input format](#input-format) / [CLI commands](#cli-commands) /
[GPU search](#run-full-design-search-on-gpu) / [CLI options](#cli-options) / [Outputs](#outputs)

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

## Input format

Use a CSV or Excel workbook, with one protein pair per row. The bundled
[`examples/pairs.csv`](examples/pairs.csv) is a complete input-format example.

| Column | Model-only prediction | Full design search |
| --- | --- | --- |
| `aa_seq_1`, `aa_seq_2` | Required: the two amino acid targets. | Required: the two amino acid targets. |
| `aa_seq_1_brackets`, `aa_seq_2_brackets` | Optional; annotations containing brackets are rejected. | Required: copy the plain sequences, adding square brackets around protected blocks if needed. |
| `ss`, `sub`, `aln`, `esm` | Unused. | Optional scoring weights for this row; normalized by default. |

Use standard amino acid symbols and targets of at least **104 residues** to cover
the full supported overlap range. The model uses a C-terminal coding window of up
to 104 residues plus a terminal stop, with the first residue normalized to M.
For protected blocks, keep the complete target sequence in the bracket column;
for example, `...ACD[EFG]HIK...` marks `EFG` as protected within that sequence.

Rows are **one-based**, excluding the header. `--start-row 1 --end-row 1` selects
the first pair; `--end-row 0` processes through the last row.

## CLI commands

Run these commands from the repository root with the environment activated.
Use `scripts/run_design.py` as the launcher. It supplies the bundled checkpoint,
the example input table, and `results/design/` as the output directory. Input and
output paths passed to this launcher resolve from your current working directory.

| Mode | How to select it | What runs |
| --- | --- | --- |
| Model-only prediction | `--predict-only` | Generate and validate DNA overlap candidates; export sequence diagnostics. |
| Full design search | Omit `--predict-only` | Optimize candidates using sequence, substitution, secondary-structure, and ESM contact scores. |

The synthetic example is not a benchmark or a known successful design. A run can
complete successfully with no accepted candidates.

### Help and installation checks

```bash
# List every available CLI option.
python scripts/run_design.py --help

# Check the shared checkpoint on CPU across all supported lengths.
python scripts/check_runtime.py

# Validate prediction inputs, checkpoint, and inference settings without generating candidates.
python scripts/run_design.py --predict-only --check-only --overlap-device cpu

# Check dependencies and required files for full search.
python scripts/run_design.py --excel-path examples/pairs.csv --check-only

# Run the shared checkpoint, S4PRED, and ESM predictor checks on CPU.
python scripts/check_runtime.py --predictors
```

The full-search `--check-only` command does not run model inference or check ESM
weight availability. The predictor check loads both structural predictors and
downloads missing ESM files. The S4PRED ensemble and ESM contact-regression weights
are bundled; the main ESM2 model (about 128 MiB) is excluded from Git and downloads
on first use. Later runs reuse the cache. See the
[`predictor asset instructions`](data/predictors/README.md) for paths and cache settings.

### Live terminal dashboard

Full searches show a startup checklist and a live dashboard in supported
interactive terminals. At 100 columns or wider, sequence scores and trends sit
side by side. The radar appears at 80×24 or larger. A compact view fits 60×16.
The display adapts as you resize the terminal.

![Live dashboard at 112 columns by 30 rows, with synthetic scores](assets/cli_dashboard.svg)

The preview above uses synthetic scores. Try the real renderer without loading
models or running a design search. Its viewport is 112 columns by 30 rows.

```bash
python scripts/preview_cli.py
# Static preview suitable for a pipe or a small terminal.
python scripts/preview_cli.py --plain
# See the two-column layout.
python scripts/preview_cli.py --wide
# Match a particular terminal size.
python scripts/preview_cli.py --columns 112 --rows 30
# Preview the completion summary with synthetic scores and timings.
python scripts/preview_cli.py --finished
```

Use `--display-mode plain` for ordinary logs, `--display-mode tui` for the compact
view, or `--display-mode radar` for the radar. Radar folds into the compact layout
below 80×24. Redirected output, terminals below 60×16, and terminals with an unset
or `dumb` TERM use plain logs, including when a live mode is explicitly selected.
Prediction, setup, and check-only commands continue to print their existing output.

Both dashboard layouts and the completion summary show SS, ESM, and alignment
percentages for each sequence. The default trends are `Combined`, `SS_avg`, and
`ESM_avg`. Use `--plot-metric` to change the list or order. Each sparkline scales
to its own recent range. Small terminals show the first trends and a count of
the hidden ones.

The progress bar and ETA cover the current row at the current length. The ETA
estimates time to use the remaining window budget. A row may finish earlier.
For multiple rows or lengths, **Batch** shows the current position across all
selected combinations. **Activity** shows the current stage, its duration, and
time since the last message. Repeated messages share a counter.

When keyboard controls are available, use **V** to toggle the radar and **L**
to expand the log or return to the dashboard. **↑** and **↓** scroll through
recent messages while the run continues. **End** resumes live updates.

Set `NO_COLOR=1` for monochrome output. ASCII-only output encodings use plain
characters for the tracks and sparklines. The dashboard restores the terminal
screen on completion or interruption and leaves a score table for both sequences.
The final run summary groups the results directory, archive, and diagnostic files.
Completion cards use the dashboard colors and tight borders, with separate
sections for sequence scores and saved files.
[See the completion preview](assets/cli_completion.svg).
With `--profile`, it shows the six slowest stages and saves all stage timings and
call counts in `profile.json` inside the results directory and archive. Nested
stage times overlap and cannot be added to obtain elapsed time. Timing bars
scale to the slowest stage.

### Try model-only prediction on CPU

This small run makes at most two model calls for the first pair, using the bundled
checkpoint and tokenizers. It needs no structural predictor weights.

```bash
python scripts/run_design.py \
  --predict-only \
  --excel-path examples/pairs.csv \
  --overlap-length-selected 310 \
  --prediction-max-attempts 2 \
  --start-row 1 --end-row 1 \
  --overlap-device cpu \
  --seed 44 --no-archive
```

For GPU prediction, change `--overlap-device cpu` to `--overlap-device cuda`.
Increase `--prediction-max-attempts` for a larger search budget; prediction stops
when it finds the first passing pair or exhausts that budget.

### Run full design search on GPU

This is the standard full-search recipe: a 311 nt overlap, six optimization sweeps,
a beam of four retained pairs, and ESM-guided local search. It processes the first
input pair and shows Combined, secondary-structure, and ESM scores in the boxed
radar display.

```bash
python scripts/run_design.py \
  --excel-path examples/pairs.csv \
  --working-dir results/custom_run \
  --overlap-length-selected 311 \
  --start-row 1 --end-row 1 \
  --overlap-device cuda --esm-device cuda \
  --candidate-engine vectorized \
  --display-mode radar --display-style boxed \
  --plot-metric Combined,SS_avg,ESM_avg \
  --overlap-sampling-mode dropout \
  --overlap-attention-dropout 0.1 \
  --overlap-ffn-dropout 0.1 \
  --overlap-output-dropout 0.1 \
  --overlap-path-sampling viterbi \
  --initial-pass-iters 75 \
  --first-pass-iters 1 \
  --second-pass-iters 16 \
  --search-beam-width 4 --keep-parent \
  --local-search-pool-size 128 \
  --local-search-candidates 24 \
  --local-search-guidance esm \
  --optimization-attempts 6 \
  --overlap-balance-penalty 25 \
  --overlap-balance-tolerance 0.30 \
  --esm-stall-escape --esm-stall-threshold 80 \
  --torch-threads 1 \
  --seed 44 --profile
```

| Settings | Effect in this recipe |
| --- | --- |
| Dropout `0.1` and `viterbi` | Vary model logits with 10% dropout, then choose the highest-scoring valid DNA path for each forward pass. |
| Initial `75`, first pass `1`, second pass `16` | Use 75 second-pass slots per orientation while seeding the beam; after seeding, divide 16 slots per window among the retained pairs. |
| Beam `4` and `--keep-parent` | Keep up to four distinct scored pairs and retain incumbents as the search advances. |
| Local pool `128`, candidates `24`, guidance `esm` | Generate up to 128 valid local proposals per path and window, rank with ESM gradients, and shortlist up to 24 for exact scoring. |
| Optimization attempts `6` | Run six complete window sweeps per pair and overlap length. |
| Balance penalty `25`, tolerance `0.30` | Allow a 30 percentage-point amino acid identity gap between the proteins; subtract 25 combined-score points per excess gap point. |
| Stall escape below `80` | Enable broader proposals when a protein's ESM score is below 80% and progress stalls. The default patience is six windows. |
| Radar, boxed, and `--profile` | Show the live radar display and record stage timings and cache statistics. |

The balance penalty acts on the gap between the two proteins' identities. For
example, a 35 percentage-point gap exceeds this recipe's tolerance by 5 points and
deducts 125 points from the weighted score. The requested identity goal uses its
default of 0.34. Output folders and ZIP archives are written under `results/custom_run/`.

`--overlap-device` selects the DNA proposal model's device; `--esm-device` selects
the ESM scorer's device. Set both to `auto` to use available hardware automatically.
Explicit `cuda` requires a CUDA-capable PyTorch installation and a visible NVIDIA GPU.

For a full search on CPU, use a smaller batch and iteration budget:

```bash
python scripts/run_design.py \
  --excel-path examples/pairs.csv \
  --working-dir results/design/cpu \
  --overlap-length-selected 310 \
  --start-row 1 --end-row 1 \
  --overlap-device cpu --esm-device cpu \
  --overlap-batch-size 4 --torch-threads 4 \
  --optimization-attempts 1 --second-pass-iters 5 \
  --seed 44 --no-archive
```

Full structural search on CPU can be slow. If GPU memory is limited, lower
`--overlap-batch-size` from its default of 64; `--esm-batch-size auto` backs off
after ESM out-of-memory errors.

### Process a table at several lengths

Replace `examples/pairs.csv` with your CSV or Excel file to use your own targets.
This command processes every row at each selected length using the default search budgets.

```bash
python scripts/run_design.py \
  --excel-path examples/pairs.csv \
  --working-dir results/design/custom \
  --overlap-length-selected 301,305,310,312 \
  --start-row 1 --end-row 0 \
  --overlap-device auto --esm-device auto \
  --seed 44
```

To run a subset, change the row range; for example, `--start-row 5 --end-row 10`
processes rows 5 through 10, inclusive.

### Set an identity goal and sample alternative DNA paths

Identity values are fractions: `0.42` means 42%. The identity target conditions the
model; the prediction threshold controls candidate acceptance. With the bundled
checkpoint, acceptance also respects the requested identity target. Both proteins
must pass their own thresholds. A higher goal can reduce the number of accepted pairs.

```bash
python scripts/run_design.py \
  --predict-only \
  --excel-path examples/pairs.csv \
  --start-row 1 --end-row 1 \
  --overlap-identity-target 0.42 \
  --prediction-identity-threshold 0.42 \
  --prediction-blosum-threshold 0.0 \
  --overlap-path-sampling sample \
  --overlap-temperature 1.2 --overlap-samples-per-forward 4 \
  --prediction-max-attempts 100 \
  --overlap-device auto --seed 44 --no-archive
```

The default path selection is `viterbi`, which chooses the highest-scoring valid
DNA path. `sample` explores alternatives; higher temperatures broaden sampling.
More than one sample per forward pass requires `--overlap-path-sampling sample`.

### Retain several candidates and add ESM-guided local search

This full-search example keeps four pairs per window, scores extra DNA neighbors,
and enables broader proposals when ESM improvement stalls. It also shows the live
terminal dashboard and timing report.

```bash
python scripts/run_design.py \
  --excel-path examples/pairs.csv \
  --start-row 1 --end-row 1 \
  --search-beam-width 4 --keep-parent \
  --second-pass-iters 32 \
  --local-search-candidates 8 \
  --local-search-guidance esm --local-search-pool-size 32 \
  --esm-stall-escape \
  --display-mode tui --plot-metric Combined,SS_avg,ESM_avg \
  --profile --seed 44 --no-archive
```

Larger beams and local search add scoring work. ESM stall escape requires full
search, `--keep-parent`, and a beam width of at least 2. The local search pool must
be at least as large as `--local-search-candidates`.

### Override the scoring weights

Use `--no-use-row-weights` to apply the CLI weights to every row even when the table
contains weight columns. This example gives ESM a weight of 0.4 and each other
score a weight of 0.2.

```bash
python scripts/run_design.py \
  --excel-path examples/pairs.csv \
  --start-row 1 --end-row 1 \
  --no-use-row-weights \
  --ss-w 0.2 --sub-w 0.2 --aln-w 0.2 --esm-w 0.4 \
  --normalize-override-weights \
  --seed 44 --no-archive
```

Weights apply to full search. With row weights enabled, values from each row take
precedence over the corresponding CLI values and are normalized together.

## CLI options

Defaults below apply to **`scripts/run_design.py` with the bundled checkpoint**.
Most boolean options accept `--flag` and `--no-flag` forms, such as `--archive` and
`--no-archive`. `--predict-only` is an enable-only switch.
The [complete runtime reference](docs/CLI.md) also documents the lower-level entry
point, whose input, output, checkpoint, and automatic setup defaults differ from
the launcher. `--help` lists that underlying parser's options.

### Input, output, and run selection

| Option | Default | Meaning |
| --- | --- | --- |
| `--excel-path PATH` | `examples/pairs.csv` | Input CSV or Excel workbook. |
| `--working-dir PATH` | `results/design/` | Parent directory for timestamped run folders and archives. |
| `--overlap-length-selected L[,L...]` | `310` | One or more overlap lengths in nucleotides, from 301 to 312. |
| `--start-row N` | `1` | First input data row, inclusive. |
| `--end-row N` | `0` | Last data row, inclusive; `0` means the end of the table. |
| `--predict-only` | off | Generate candidates and diagnostics without structural search. |
| `--check-only` | off | Validate setup and exit; prediction mode also validates its checkpoint and inputs. |
| `--seed N` | unset | Seed Python, NumPy, and Torch random generators. |
| `--archive` / `--no-archive` | on | Create or skip the output ZIP archive. |

### Prediction acceptance and model controls

The `--prediction-*` options apply only to `--predict-only`. The `--overlap-*`
inference options below apply to both prediction and full search.

| Option | Default | Meaning |
| --- | --- | --- |
| `--prediction-max-attempts N` | `100` | Maximum model calls per pair and length, shared across input orientations. Stops at the first passing pair. |
| `--prediction-orientation {both,forward,swapped}` | `both` | Try the original target order, reversed order, or alternate between both. |
| `--prediction-identity-threshold F` | `0.34` | Minimum overlap amino acid identity for each protein, also subject to the model's identity target. |
| `--prediction-blosum-threshold S` | `0.0` | Minimum mean BLOSUM62 score for each protein. |
| `--overlap-identity-target F` | `0.34` | Requested identity fraction; the bundled checkpoint supports 0.30 to 0.75. |
| `--overlap-decoding {auto,raw,constrained}` | `auto` | `auto` uses constrained decoding with the bundled refinement checkpoint; `raw` exposes uncorrected predictions. |
| `--overlap-path-sampling {viterbi,sample}` | `viterbi` | Choose the best valid DNA path or sample among valid paths. |
| `--overlap-temperature T` | `1.0` | Positive path-sampling temperature; larger values broaden sampling. |
| `--overlap-samples-per-forward N` | `1` | Valid paths per model example; values above 1 require path sampling set to `sample`. |
| `--overlap-num-loops N` | checkpoint depth (`3`) | Recurrent refinement passes; may be reduced from the trained depth. |
| `--overlap-sampling-mode {dropout,eval}` | mode dependent | Override model mode; prediction defaults to dropout. Fixed prefixes, `eval`, and `viterbi` make repeated predictions deterministic for each orientation. |
| `--overlap-prefix-mode {fixed,sampled}` | mode dependent | Coding prefixes: fixed in prediction, sampled during full search. |
| `--overlap-balance-penalty W` | `1` for bundled model | Combined-score penalty per percentage point of identity gap beyond the tolerance; `0` disables it. |
| `--overlap-balance-tolerance F` | `0.10` | Allowed identity gap between the proteins, as a fraction (0.10 = 10 percentage points). |

### Search budgets and scoring

These options control full design search. `--subsequent-identity-threshold` compares
each later candidate with its current parent; it is separate from identity to the
original target and from `--overlap-identity-target`.

| Option | Default | Meaning |
| --- | --- | --- |
| `--first-pass-iters N` | `1` | First-pass optimization iterations. |
| `--second-pass-iters N` | `75` | Second-pass iteration budget per window, divided among retained pairs. |
| `--optimization-attempts N` | `2` | Complete window sweeps per input pair and length. |
| `--search-beam-width N` | `1` | Distinct scored pairs retained per window; values above 1 require `--keep-parent`. |
| `--initial-pass-iters N` | unset | Override the initial seed pool's second-pass slots per orientation. |
| `--keep-parent` / `--no-keep-parent` | on | Retain incumbents so a window cannot lower the best combined score. |
| `--subsequent-identity-threshold F` | `0.80` | Minimum identity to the current parent after the first successful window. |
| `--local-search-candidates N` | `0` | Additional valid DNA neighbors scored per path and window. |
| `--local-search-guidance {none,esm}` | `none` | Use ESM gradients to rank local proposals before exact scoring. Requires positive local-search candidates. |
| `--local-search-pool-size N` | automatic | Generate this many valid proposals before shortlisting; must be at least the local-search candidate count. |
| `--use-row-weights` / `--no-use-row-weights` | on | Read and normalize per-row scoring weights, or use the CLI weights for every row. |
| `--ss-w W` | `0.15` | Predicted secondary-structure agreement weight. |
| `--sub-w W` | `0.15` | Substitution similarity weight. |
| `--aln-w W` | `0.10` | Positional amino acid identity weight. |
| `--esm-w W` | `0.60` | ESM contact-map similarity weight. |
| `--normalize-override-weights` | off | Normalize the CLI weights to sum to one. |

### Devices, memory, and progress

| Option | Default | Meaning |
| --- | --- | --- |
| `--overlap-device {auto,cpu,cuda}` | `auto` | Device for the DNA proposal model. |
| `--esm-device {auto,cpu,cuda}` | `auto` | Device for ESM; `auto` tries CUDA and falls back to CPU. |
| `--overlap-batch-size N` | `64` | Concurrent candidate inference slots; reduce for lower memory use, or use `1` for sequential inference. |
| `--esm-batch-size N` or `--esm-batch-size auto` | `auto` | ESM batch size; automatic mode backs off after CUDA out-of-memory errors. |
| `--torch-threads N` | automatic | Torch CPU thread count; CPU prediction defaults to 1. |
| `--esm-autocast` | off | Use fp16 autocast for ESM on CUDA. |
| `--require-esm` / `--no-require-esm` | on | Fail before optimizing a row if its ESM features cannot be computed. Disabling this check does not disable ESM model loading. |
| `--reset-caches-per-row` | off | Clear internal model and predictor caches between full-search rows. |
| `--profile` | off | Print stage timings and cache statistics; write a profiling report. |
| `--debug-checkpoints` | off | Print model-loading and inference details. |
| `--display-mode {auto,plain,tui,radar}` | `auto` | Automatically select radar or compact TUI for supported interactive terminals; use plain logs for pipes. Explicit modes remain available. |
| `--display-style {plain,boxed}` | `boxed` | Layout style for the live dashboard. |
| `--plot-metric LIST` | `Combined,SS_avg,ESM_avg` | Comma-separated trends in display order. |

<details>
<summary>Advanced options: ESM stall escape, checkpoint overrides, decoding, dropout, and setup</summary>

ESM stall escape is available in full search with `--keep-parent` and
`--search-beam-width` of at least 2.

| Option | Default | Meaning |
| --- | --- | --- |
| `--esm-stall-escape` | off | Enable broader proposals when ESM progress stalls below the threshold. |
| `--esm-stall-threshold P` | `60` | ESM percentage below which escape can trigger. |
| `--esm-stall-patience N` | `6` | Windows without sufficient improvement before escape. |
| `--esm-stall-min-gain P` | `0.5` | ESM percentage-point gain that resets the stall counter. |
| `--esm-escape-rounds N` | `2` | Windows in each escape burst. |
| `--esm-escape-candidates N` | `32` | Extra candidates scored per escape window. |
| `--esm-escape-max-mutations N` | `6` | Maximum simultaneous nucleotide edits per proposal, from 2 to 12. |
| `--overlap-shared-checkpoint PATH` | `data/checkpoints/guided/model_epoch_1.pth` | One compatible length-aware checkpoint for all selected lengths. |
| `--overlap-checkpoint LENGTH=PATH` | none | Override one length's checkpoint; repeat for several lengths. Takes precedence over the shared checkpoint. |
| `--candidate-engine {vectorized,legacy}` | `vectorized` | Candidate decoding and validation engine; the bundled shared checkpoint requires `vectorized`. |
| `--constrained-decoding` | automatic for bundled model | Joint stop-free decoding; requires the vectorized engine. |
| `--repair-internal-stops` | off | Repair both frames while preserving terminal codons and hard fixed bases. Full search only. |
| `--overlap-attention-dropout P` | runtime default | Override attention-weight and attention-output dropout. |
| `--overlap-ffn-dropout P` | runtime default | Override shared-block feed-forward output dropout. |
| `--overlap-output-dropout P` | runtime default | Override final dropout before classification. |
| `--setup` | off | Install setup dependencies and fetch missing S4PRED weights before continuing. |
| `--setup-only` | off | Perform setup, then exit. Run separately from `--predict-only`. |
| `--auto-setup` / `--no-auto-setup` | **off in launcher** | Automatically run setup when required dependencies or S4PRED weights are missing. |
| `--weights-url URL` | S4PRED upstream URL | Override the S4PRED weight archive source. |
| `--force-weights-download` | off | Force S4PRED weight download when setup runs. |
| `--notebook-path PATH` | legacy setting | Accepted for compatibility; ignored by this modular runtime. |

ESM downloads missing model and contact-regression files independently of
`--setup` and `--auto-setup` when the model loads. To prepare those files before a
full search, run `python scripts/check_runtime.py --predictors`.

</details>

## Outputs

Each run creates a timestamped folder below `--working-dir`. The default parent is
`results/design/`. ZIP archives are enabled by default; use `--no-archive` to skip them.

| Mode | Run folder | Main files |
| --- | --- | --- |
| Model-only prediction | `overlap_predictions_<timestamp>_<id>/` | `summary.csv` and `constrained_decode_stats.json`; per-length, per-row CSV diagnostics and metadata. |
| Full design search | `convergent_overlap_run_<timestamp>/` | `overlap_inference.json`, per-length Excel candidate tables, and decoding diagnostics. |

Prediction outputs are organized as `len_<length>/row_<row>/`. Start with
`summary.csv`: `accepted` means a pair passed the sequence criteria,
`no_candidates` means the budget completed without a passing pair, and `error`
indicates a failed row. Each row folder includes `metadata.json`, `attempts.csv`,
`loops.csv`, and `accepted_candidates.csv`; the accepted-candidate table can be empty.

Full search writes tables such as `len_310/length_310_row_1.xlsx`, containing
candidate sequences, component scores, the combined score, identity balance,
and window-selection records. If no candidates are produced, it writes an empty
table with the expected columns. `--profile` adds timing and cache diagnostics;
ESM stall escape adds an audit file when enabled.

## Package contents and article materials

| Path | Purpose |
| --- | --- |
| `scripts/run_design.py` | User-facing launcher for the shared-model CLI. |
| `scripts/check_runtime.py` | CPU model check, with optional predictor checks. |
| `code/design/guided/` | Inference, decoding, search, scoring, S4PRED source, and runtime tokenizers. |
| `data/checkpoints/guided/` | Shared checkpoint and model configuration. |
| `examples/pairs.csv` | Small synthetic input-format example. |
| `data/predictors/` | Bundled S4PRED/contact-regression weights and the ESM2 download cache. |

### Article and project references

- **Manuscript:** Please cite the
  [accompanying manuscript](https://www.preprints.org/manuscript/202612.1855).
  Manuscript sources are maintained separately from both release packages.
- **Zenodo archive:** The [companion package](https://zenodo.org/records/25166397)
  contains the article's study data, original-model comparator, benchmark launchers,
  analyses, training code and notebook, logs, split manifests, and reproduction
  instructions. It includes the guided runtime and checkpoint so the article archive
  can run independently. The synthetic training corpus is referenced in the manuscript
  and is not duplicated.
- **Upstream tool:** This work builds on the
  [original convergent overlap design tool](https://github.com/protosome/convergent_overlaps_aa_change).
- **Licensing:** See [`LICENSE.txt`](LICENSE.txt) and
  [`docs/licenses_and_sources.md`](docs/licenses_and_sources.md) for project and
  third-party notices.
- **Project repository:** The GitHub URL will be added when available.
