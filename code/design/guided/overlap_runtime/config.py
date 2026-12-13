from __future__ import annotations

from dataclasses import dataclass
import math


S4PRED_WEIGHTS_URL = (
    "https://bioinf.cs.ucl.ac.uk/downloads/s4pred/weights.tar.gz"
)
ALLOWED_PLOT_METRICS = ("Combined", "ESM_avg", "ESM1", "ESM2", "SS_avg", "Align1", "Align2", "Sub1", "Sub2")


@dataclass(frozen=True)
class ESMConfig:
    device: str = "auto"
    batch_size: int = 4
    autocast: bool = False
    require_esm: bool = True


@dataclass(frozen=True)
class OverlapInferenceConfig:
    """Optional overrides shared by prediction diagnostics and the optimizer."""

    num_loops: int | None = None
    sampling_mode: str | None = None
    attention_dropout: float | None = None
    ffn_dropout: float | None = None
    output_dropout: float | None = None
    prefix_mode: str = "sampled"
    decoding: str = "auto"
    identity_target: float | None = None
    path_sampling: str = "viterbi"
    temperature: float = 1.0
    samples_per_forward: int = 1
    balance_penalty_weight: float | None = None  # Auto: 1.0 for v4, 0.0 for older models.
    balance_tolerance: float = 0.10

    def __post_init__(self):
        if self.num_loops is not None and (type(self.num_loops) is not int or self.num_loops < 1):
            raise ValueError("num_loops must be a positive integer or None.")
        if self.sampling_mode not in (None, "eval", "dropout"):
            raise ValueError("sampling_mode must be eval, dropout, or None.")
        if self.prefix_mode not in ("fixed", "sampled"):
            raise ValueError("prefix_mode must be fixed or sampled.")
        if self.decoding not in ("auto", "raw", "constrained"):
            raise ValueError("decoding must be auto, raw, or constrained.")
        if self.path_sampling not in ("viterbi", "sample"):
            raise ValueError("path_sampling must be viterbi or sample.")
        if self.path_sampling == "sample" and self.decoding == "raw":
            raise ValueError("Stochastic path sampling requires constrained decoding.")
        if type(self.samples_per_forward) is not int or self.samples_per_forward < 1:
            raise ValueError("samples_per_forward must be a positive integer.")
        if self.samples_per_forward > 1 and self.path_sampling != "sample":
            raise ValueError("--overlap-samples-per-forward > 1 requires --overlap-path-sampling sample.")
        if (isinstance(self.temperature, bool) or not math.isfinite(self.temperature)
                or self.temperature <= 0):
            raise ValueError("Sampling temperature must be positive and finite.")
        if self.identity_target is not None and (
                isinstance(self.identity_target, bool) or not math.isfinite(self.identity_target)
                or not 0 <= self.identity_target <= 1):
            raise ValueError("Identity target must be a finite fraction in [0, 1].")
        if self.balance_penalty_weight is not None and (
                isinstance(self.balance_penalty_weight, bool)
                or not math.isfinite(self.balance_penalty_weight) or self.balance_penalty_weight < 0):
            raise ValueError("Balance penalty weight must be finite and nonnegative.")
        if (isinstance(self.balance_tolerance, bool) or not math.isfinite(self.balance_tolerance)
                or not 0 <= self.balance_tolerance <= 1):
            raise ValueError("Balance tolerance must be a finite fraction in [0, 1].")
        for name in ("attention_dropout", "ffn_dropout", "output_dropout"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not math.isfinite(value) or not 0 <= value < 1):
                raise ValueError(f"{name} must be None or a finite probability in [0, 1).")

    def configure_model(self, model):
        if hasattr(model, "validate_identity_target"):
            model.validate_identity_target(0.34 if self.identity_target is None else self.identity_target)
        elif self.identity_target is not None:
            raise ValueError("--overlap-identity-target requires a v7 v4 target-conditioned checkpoint.")
        if self.sampling_mode is not None:
            model.train(self.sampling_mode == "dropout")
        if self.num_loops is not None:
            if not hasattr(model, "_num_loops"):
                raise ValueError("--overlap-num-loops requires a looped Transformer checkpoint.")
            model._num_loops(self.num_loops)
        if hasattr(model, "shared_block"):
            block = model.shared_block
            if self.attention_dropout is not None:
                block.attention.dropout = self.attention_dropout
                block.dropout1.p = self.attention_dropout
            if self.ffn_dropout is not None:
                block.dropout2.p = self.ffn_dropout
        elif self.attention_dropout is not None or self.ffn_dropout is not None:
            raise ValueError("Separate attention/FFN overrides require a looped checkpoint.")
        if self.output_dropout is not None:
            model.dropout.p = self.output_dropout
