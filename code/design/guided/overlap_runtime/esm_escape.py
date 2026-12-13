"""Bounded, opt-in exploration when one incumbent ESM score stalls."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ESMEscapeConfig:
    enabled: bool = False
    threshold: float = 60.0
    patience: int = 6
    min_gain: float = 0.5
    rounds: int = 2
    cooldown: int = 6
    candidates: int = 32  # Extra exact-scored candidates per window, across all paths.
    max_mutations: int = 6
    window: int = 24
    max_score_drop: float = 3.0
    max_other_loss: float = 3.0

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a boolean.")
        for name in ("patience", "rounds", "candidates", "max_mutations", "window"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if type(self.cooldown) is not int or self.cooldown < 0:
            raise ValueError("cooldown must be a nonnegative integer.")
        for name in ("threshold", "min_gain", "max_score_drop", "max_other_loss"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if self.threshold > 100 or self.min_gain <= 0:
            raise ValueError("threshold must be at most 100 and min_gain must be positive.")
        if not 2 <= self.max_mutations <= 12 or not 10 <= self.window <= 105:
            raise ValueError("max_mutations must be 2..12 and window must be 10..105.")


class ESMStallController:
    """Watch significant per-protein progress on the Combined incumbent.

    A scheduled burst starts on the NEXT window. Failed windows consume a burst
    round but never manufacture an ESM observation. Cooldown bounds retriggering.
    """
    def __init__(self, config: ESMEscapeConfig):
        self.config = config
        self.anchors = [None, None]
        self.stalled = [0, 0]
        self.target = None
        self.remaining = 0
        self.cooldown = 0
        self.step = 0
        self.events = []

    @property
    def active_target(self):
        return self.target if self.remaining else None

    def observe(self, scores=None):
        self.step += 1
        active = self.remaining > 0
        if active:
            self.remaining -= 1
            if not self.remaining:
                self.cooldown = self.config.cooldown
        elif self.cooldown:
            self.cooldown -= 1
        if not self.config.enabled or scores is None:
            return None
        if len(scores) != 2 or not all(math.isfinite(s) and 0 <= s <= 100 for s in scores):
            raise ValueError("Stall observations must be two finite ESM scores in [0,100].")
        for slot, score in enumerate(scores):
            if self.anchors[slot] is None or score >= self.anchors[slot] + self.config.min_gain:
                self.anchors[slot] = score
                self.stalled[slot] = 0
            else:
                self.stalled[slot] += 1
        if active or self.cooldown:
            return None
        eligible = [i for i in (0, 1) if scores[i] < self.config.threshold
                    and self.stalled[i] >= self.config.patience]
        if not eligible:
            return None
        slot = min(eligible, key=lambda i: (scores[i], -self.stalled[i], i))
        self.target, self.remaining = slot + 1, self.config.rounds
        event = dict(event=len(self.events) + 1, after_window=self.step,
                     target_protein=self.target, esm1=float(scores[0]), esm2=float(scores[1]),
                     stalled_windows=self.stalled[slot], rounds=self.remaining)
        self.events.append(event)
        self.stalled[slot] = 0
        return event


def choose_escape_window(parent, target, overlap_length, original_contacts, candidate_contacts, *, width, rng):
    """Target a contact-disagreement region in the selected protein's AA coordinates.

    The scorer removes contact-map residue zero, so map index i corresponds to
    amino-acid index i+1. Missing maps fall back to a seeded overlap-region draw.
    """
    dna = str(parent[f"modified_sequence_{target}"])
    low = max(0, (len(dna) - overlap_length) // 3)
    high = len(dna) // 3 - 1  # Exclude terminal stop.
    span = min(width, high - low)
    starts = list(range(low, high - span + 1))
    if span <= 0 or not starts:
        return (low, low)
    try:
        original, candidate = np.asarray(original_contacts), np.asarray(candidate_contacts)
        if (original.shape != candidate.shape or original.ndim != 2 or original.size == 0
                or not np.isfinite(original).all() or not np.isfinite(candidate).all()):
            raise ValueError("Unavailable contact maps")
        error = np.mean(np.abs(original - candidate), axis=1)
        per_residue = np.zeros(high)
        end = min(high - 1, len(error))
        per_residue[1:1 + end] = error[:end]
        totals = np.array([per_residue[start:start + span].sum() for start in starts])
        if totals.max() <= 0:
            raise ValueError("No contact disagreement")
        # Pick among three spatially separated high-error windows, rather than
        # repeatedly making the same move at exactly the same position.
        choices = []
        for index in np.argsort(-totals, kind="stable"):
            if totals[index] <= 0:
                break
            start = starts[index]
            if all(abs(start - previous) >= max(1, span // 3) for previous in choices):
                choices.append(start)
                if len(choices) == 3:
                    break
        start = rng.choice(choices)
    except (TypeError, ValueError):
        start = rng.choice(starts)
    return (start, start + span)


def retain_escape_explorer(candidates, beam, target, config, *, min_identity):
    """Reserve one bounded exploration slot; never replace the Combined elite."""
    if len(beam) < 2 or candidates.empty:
        return beam
    elite = beam.iloc[0]
    other = 3 - target
    eligible = candidates[
        candidates.candidate_source.eq("escape")
        & candidates.combined_score.ge(float(elite.combined_score) - config.max_score_drop)
        & candidates[f"esm{other}"].ge(float(elite[f"esm{other}"]) - config.max_other_loss)
        & candidates.align1.ge(100 * min_identity) & candidates.align2.ge(100 * min_identity)
        & candidates[f"translated_aa_seq_{target}"].astype(str).str.rstrip("*").ne(
            str(elite[f"translated_aa_seq_{target}"]).rstrip("*"))
    ]
    eligible = eligible.sort_values([f"esm{target}", "combined_score"], ascending=False, kind="stable")
    if eligible.empty:
        return beam
    explorer = eligible.iloc[[0]]
    first, second = explorer.iloc[0][["translated_aa_seq_1", "translated_aa_seq_2"]]
    present = beam.translated_aa_seq_1.eq(first) & beam.translated_aa_seq_2.eq(second)
    if present.any():
        return beam
    return pd.concat([beam.iloc[:-1], explorer], ignore_index=True, sort=False)
