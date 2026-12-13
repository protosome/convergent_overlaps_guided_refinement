# Licenses and sources

Project-authored code retains the existing [MIT license](../LICENSE.txt), copyright
Jason Morgan. Third-party code and model assets retain their own terms.

S4PRED source is included in `code/design/guided/s4pred/`, with its supplied
[GPLv3 license](../code/design/guided/s4pred/LICENSE), README, and change log.
Upstream: https://github.com/psipred/s4pred. Weight-path resolution was adapted to
`data/predictors/s4pred/weights/`; predictor equations are unchanged. The five
ensemble weights are bundled at that location for full scoring.

fair-esm is installed through `requirements.txt`. Its [MIT license](../third_party/esm/LICENSE.txt),
copyright Meta Platforms and affiliates, is retained. Upstream:
https://github.com/facebookresearch/esm. The ESM2 model `esm2_t12_35M_UR50D` and
contact-regression weights are cached in `data/predictors/torch/hub/checkpoints/`.
The contact-regression weights are bundled; the main ESM2 model is excluded from
Git and downloaded from upstream on first use. Both files are also preserved in
the companion archive.

The bundled guided checkpoint is the selected epoch-one shared model. Runtime
tokenizers retain the vocabulary IDs used for training. Training records, split
manifests, original comparator checkpoints, study provenance, plotting fonts, and
article analyses are preserved in the companion Zenodo archive. Their inclusion
there does not assign a new license to source datasets or manuscript material.

`examples/pairs.csv` contains synthetic sequences solely to demonstrate the input
format. No article benchmark inputs are required by the GitHub quick start.
