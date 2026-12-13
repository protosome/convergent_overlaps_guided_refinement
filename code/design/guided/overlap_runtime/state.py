from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from .config import OverlapInferenceConfig


@dataclass
class RuntimeState:
    """Mutable runtime context shared by CLI and notebook wrapper."""

    root_dir: Path
    esm_device: str = "auto"
    esm_batch_size: Any = "auto"
    esm_autocast: bool = False
    require_esm: bool = True
    reset_caches_per_row: bool = False
    debug_checkpoints: bool = False
    candidate_engine: str = "vectorized"
    seed: int | None = None
    repair_internal_stops: bool = False
    constrained_decoding: bool = False
    model_checkpoints: dict[int, str] = field(default_factory=dict)
    overlap_inference: OverlapInferenceConfig = field(default_factory=OverlapInferenceConfig)
    overlap_device: str = "auto"
    extras: dict[str, Any] = field(default_factory=dict)
