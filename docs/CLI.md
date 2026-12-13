# CLI option reference

Run `python scripts/run_design.py --help` from the repository root for the complete CLI help.
The launcher selects the bundled shared checkpoint, `examples/pairs.csv`, the local
predictor cache, and `results/design/`. Override input, output, and checkpoint paths
as needed; relative paths passed to this launcher resolve from your current directory.
It disables automatic dependency and S4PRED setup unless you explicitly pass
`--auto-setup` or `--setup`. ESM downloads missing model/contact-regression weights
when it loads, independently of those setup flags. `--check-only` does not load or
download ESM; run `python scripts/check_runtime.py --predictors` to check the
predictors and download missing ESM weights.

The tables below describe the underlying runtime. Its lower-level entry point is
`code/design/guided/run_overlap_cli.py`. When using that entry point directly, pass
absolute input, output, and checkpoint paths; relative paths resolve from the runtime
directory. Set `TORCH_HOME` to the absolute path of `data/predictors/torch` for full scoring.

Boolean options accept `--flag` and `--no-flag` forms. The lower-level defaults shown
below can differ from the launcher's package paths.

### Input and run handling

| Option | Default | Description |
| --- | --- | --- |
| `--excel-path PATH` | `examples/aa_1_aa_2.xlsx` | Input `.xlsx`, `.xls`, or `.csv`; pass explicitly because this legacy default file is not bundled. |
| `--working-dir PATH` | `artifacts/runs` | Directory for timestamped run output. |
| `--overlap-length-selected L[,L...]` | `310` | One overlap length or a comma-separated list. |
| `--start-row N` | `1` | One-based first input data row. |
| `--end-row N` | `0` | One-based final data row; `0` processes to the end. |
| `--archive` / `--no-archive` | archive | Create or skip a ZIP archive of the run. |
| `--notebook-path PATH` | legacy path | Accepted for compatibility; ignored by the modular runtime. |
| `--check-only` | off | Check dependencies and required inputs, then exit. |
| `--seed N` | unset | Seed Python, NumPy, and Torch random generators. |

### Objective weights

| Option | Default | Description |
| --- | --- | --- |
| `--use-row-weights` / `--no-use-row-weights` | on | Use `ss`, `sub`, `aln`, `esm` values from each input row when present. Row weights are normalized. |
| `--ss-w W` | `0.15` | Override secondary-structure agreement weight. |
| `--sub-w W` | `0.15` | Override substitution-score weight. |
| `--aln-w W` | `0.10` | Override mean positional-identity weight. |
| `--esm-w W` | `0.60` | Override ESM contact-map similarity weight. |
| `--normalize-override-weights` / `--no-normalize-override-weights` | off | Normalize the override weights to sum to one. |

### Search and local proposals

| Option | Default | Description |
| --- | --- | --- |
| `--first-pass-iters N` | `1` | Iterations in the initial optimization pass. |
| `--second-pass-iters N` | `75` | Iterations in later window passes. |
| `--optimization-attempts N` | `2` | Window sweeps per pair and length. |
| `--search-beam-width N` | `1` | Number of distinct scored candidates retained per window. |
| `--initial-pass-iters N` | unset | Second-pass slots per orientation for the initial seed pool. |
| `--keep-parent` / `--no-keep-parent` | on | Retain incumbents so a window cannot lower the best combined score. |
| `--subsequent-identity-threshold F` | `0.80` | Minimum identity to the current parent after the first successful window. |
| `--local-search-candidates N` | `0` | Additional valid DNA neighbors to score per path and window. |
| `--local-search-guidance {none,esm}` | `none` | Rank local proposals using gradients from the frozen ESM scorer. |
| `--local-search-pool-size N` | unset | Number of valid local proposals generated before shortlisting. |
| `--reset-caches-per-row` / `--no-reset-caches-per-row` | off | Clear internal model/predictor caches between input rows. |

### ESM stall escape

| Option | Default | Description |
| --- | --- | --- |
| `--esm-stall-escape` / `--no-esm-stall-escape` | off | Enable broader proposals when ESM progress stalls below threshold. |
| `--esm-stall-threshold P` | `60` | ESM percentage below which escape can be triggered. |
| `--esm-stall-patience N` | `6` | Windows without sufficient ESM gain before escape. |
| `--esm-stall-min-gain P` | `0.5` | ESM percentage-point gain that resets the stall counter. |
| `--esm-escape-rounds N` | `2` | Windows in each escape burst. |
| `--esm-escape-candidates N` | `32` | Extra candidates exactly scored during a burst. |
| `--esm-escape-max-mutations N` | `6` | Maximum simultaneous nucleotide edits in escape proposals (2-12). |

### Checkpoints, decoding, and model inference

| Option | Default | Description |
| --- | --- | --- |
| `--overlap-shared-checkpoint PATH` | configured checkpoint | Use one length-aware shared checkpoint for all selected lengths. |
| `--overlap-checkpoint LENGTH=PATH` | none | Override a checkpoint for one length; repeat for multiple lengths. These overrides take precedence over the shared checkpoint. |
| `--candidate-engine {vectorized,legacy}` | `vectorized` | Candidate decoding/validation implementation. Constrained decoding requires `vectorized`. |
| `--constrained-decoding` / `--no-constrained-decoding` | off | Enable joint stop-free decoding. Refinement checkpoints enable it automatically. |
| `--repair-internal-stops` / `--no-repair-internal-stops` | off | Repair both coding frames while preserving terminal codons and hard fixed bases. |
| `--predict-only` | off | Generate and export refinement diagnostics without search, ESM, or S4PRED. |
| `--prediction-max-attempts N` | `100` | Model calls per pair/length in predict-only mode across input orientations. |
| `--prediction-orientation {both,forward,swapped}` | `both` | Input order(s) evaluated in predict-only mode. |
| `--prediction-identity-threshold F` | `0.34` | Minimum overlap identity fraction for each protein in predict-only mode. |
| `--prediction-blosum-threshold S` | `0.0` | Minimum mean BLOSUM62 score for each protein in predict-only mode. |
| `--overlap-num-loops N` | checkpoint depth | Use fewer recurrent refinement passes. |
| `--overlap-sampling-mode {dropout,eval}` | context dependent | Override inference mode; predict-only defaults to dropout. |
| `--overlap-attention-dropout P` | checkpoint setting | Override attention dropout. |
| `--overlap-ffn-dropout P` | checkpoint setting | Override feed-forward dropout. |
| `--overlap-output-dropout P` | checkpoint setting | Override output dropout. |
| `--overlap-prefix-mode {fixed,sampled}` | context dependent | Prefixes default to fixed in predict-only mode and sampled in optimization. |
| `--overlap-decoding {auto,raw,constrained}` | `auto` | Use checkpoint-appropriate decoding, raw logits, or constrained decoding. |
| `--overlap-identity-target F` | `0.34` for target-conditioned checkpoint | Requested amino-acid preservation fraction. |
| `--overlap-path-sampling {viterbi,sample}` | `viterbi` | Select the maximum-score valid DNA path or sample among valid paths. |
| `--overlap-temperature T` | `1.0` | Temperature for stochastic path sampling; higher values broaden sampling. |
| `--overlap-samples-per-forward N` | `1` | Valid paths sampled per model forward; requires sampling mode. |
| `--overlap-balance-penalty W` | checkpoint dependent | Points deducted per percentage point of excess identity gap; inferred from checkpoint metadata when omitted. |
| `--overlap-balance-tolerance F` | `0.10` | Allowed identity gap as a fraction (0.10 = 10 percentage points). |

### Devices, setup, and display

| Option | Default | Description |
| --- | --- | --- |
| `--overlap-device {auto,cpu,cuda}` | `auto` | Device for the DNA proposal model. |
| `--esm-device {auto,cuda,cpu}` | `auto` | Device for ESM features; auto tries CUDA and falls back to CPU. |
| `--esm-batch-size N\|auto` | `auto` | ESM batch size; auto backs off after CUDA out-of-memory errors. |
| `--overlap-batch-size N` | `64` | Concurrent candidate inference slots; use `1` for sequential inference. |
| `--torch-threads N` | automatic | CPU Torch thread count. |
| `--esm-autocast` / `--no-esm-autocast` | off | Enable fp16 autocast for ESM on CUDA. |
| `--require-esm` / `--no-require-esm` | on | Fail early if ESM cannot be computed for an input row. |
| `--profile` / `--no-profile` | off | Print stage-level timings and cache statistics. |
| `--setup` / `--no-setup` | off | Install missing dependencies and download/extract S4PRED weights. |
| `--setup-only` / `--no-setup-only` | off | Perform setup and exit. |
| `--auto-setup` / `--no-auto-setup` | on | Automatically run setup when dependencies or S4PRED weights are missing. |
| `--weights-url URL` | S4PRED upstream URL | Choose the S4PRED weight archive URL. |
| `--force-weights-download` / `--no-force-weights-download` | off | Redownload S4PRED weights even if present. |
| `--debug-checkpoints` / `--no-debug-checkpoints` | off | Print model-loading and inference details. |
| `--display-mode {plain,tui,radar}` | `plain` | Plain logs, live terminal interface, or radar display. |
| `--display-style {plain,boxed}` | `boxed` | Box style for live displays. |
| `--plot-metric LIST` | `Combined` | Comma-separated live metrics, for example `Combined,SS_avg,ESM_avg`. |
