# Predictor assets

The following assets support full structural scoring. Model-only prediction
(`--predict-only`) does not use them. The S4PRED ensemble and ESM contact-regression
weights are bundled. The ESM2 model is downloaded on first use and excluded from Git.

```text
data/predictors/
  s4pred/weights/weights_1.pt
  s4pred/weights/weights_2.pt
  s4pred/weights/weights_3.pt
  s4pred/weights/weights_4.pt
  s4pred/weights/weights_5.pt
  torch/hub/checkpoints/esm2_t12_35M_UR50D.pt
  torch/hub/checkpoints/esm2_t12_35M_UR50D-contact-regression.pt
```

Check the predictors from the repository root:

```bash
python scripts/check_runtime.py --predictors
```

The check and full design runs use fair-esm to download either missing ESM file
from upstream into `data/predictors/torch/hub/checkpoints/`. The main model is about
128 MiB; internet access is required for a download. Existing cached files are
reused. Missing S4PRED weights still cause the checker to fail.

`scripts/check_runtime.py` uses this local Torch cache. `scripts/run_design.py`
selects it unless `TORCH_HOME` is already set. When calling the lower-level runtime
directly, set `TORCH_HOME` to the absolute path of `data/predictors/torch`. The CLI's
`--check-only` mode does not load or download ESM; use the predictor check above to
prepare it. Copies of these assets are also preserved in the companion Zenodo archive.
