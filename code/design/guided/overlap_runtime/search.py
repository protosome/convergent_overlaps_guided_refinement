"""Selection and budget allocation for bounded population search."""
from __future__ import annotations

import math

import pandas as pd


def allocate_budget(total: int, width: int) -> list[int]:
    """Distribute a candidate budget across at most ``width`` active parents.

    Earlier (higher-ranked) parents receive the remainder. No active parent
    receives zero, and the total allocation never exceeds the requested budget.
    """
    if type(total) is not int or total < 0:
        raise ValueError("total must be a nonnegative integer.")
    if type(width) is not int or width < 1:
        raise ValueError("width must be a positive integer.")
    if total == 0:
        return []
    active = min(total, width)
    base, extra = divmod(total, active)
    return [base + (index < extra) for index in range(active)]


def _sequence_pair(row) -> tuple[str, str]:
    return tuple(str(row[column]).replace("*", "").strip()
                 for column in ("translated_aa_seq_1", "translated_aa_seq_2"))


def _distance(first: str, second: str) -> float:
    length = max(len(first), len(second))
    if length == 0:
        return 0.0
    mismatches = sum(left != right for left, right in zip(first, second))
    return (mismatches + abs(len(first) - len(second))) / length


def select_diverse_beam(candidates: pd.DataFrame, width: int,
                        min_distance: float = 0.03) -> pd.DataFrame:
    """Retain the objective elite and distinct, well-scoring alternative paths.

    Distance is normalized Hamming distance across the two translated protein
    strings. When too few candidates meet the distance threshold, remaining
    slots use the highest-scoring distinct pairs. Input rows are never changed.
    """
    if type(width) is not int or width < 1:
        raise ValueError("width must be a positive integer.")
    if (isinstance(min_distance, bool) or not isinstance(min_distance, (int, float))
            or not math.isfinite(min_distance) or not 0 <= min_distance <= 1):
        raise ValueError("min_distance must be a finite fraction in [0, 1].")
    required = {"combined_score", "translated_aa_seq_1", "translated_aa_seq_2"}
    if not required.issubset(candidates.columns):
        raise ValueError(f"Candidate beam is missing columns: {sorted(required - set(candidates.columns))}")
    if candidates.empty:
        return candidates.copy().reset_index(drop=True)
    scores = pd.to_numeric(candidates["combined_score"], errors="coerce").fillna(-math.inf)
    order = scores.reset_index(drop=True).sort_values(ascending=False, kind="stable").index
    ranked = []
    seen_pairs = set()
    for position in order:
        pair = _sequence_pair(candidates.iloc[position])
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            ranked.append((position, "".join(pair)))
    selected = []
    selected_strings = []
    for position, sequence in ranked:
        if all(_distance(sequence, previous) >= min_distance for previous in selected_strings):
            selected.append(position)
            selected_strings.append(sequence)
            if len(selected) == width:
                break
    if len(selected) < width:
        selected_set = set(selected)
        selected.extend(position for position, _ in ranked if position not in selected_set)
    return candidates.iloc[selected[:width]].copy().reset_index(drop=True)
