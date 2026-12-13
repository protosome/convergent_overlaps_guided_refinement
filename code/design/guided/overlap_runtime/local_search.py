"""Model-free, valid DNA neighbors for scoring with the existing objective.

The search changes shared nucleotides, then translates both real coding frames.
It never treats the two protein sequences as independently mutable proposals.
"""
from __future__ import annotations

import math
import random
from collections.abc import Mapping

import pandas as pd
from Bio.Seq import Seq

from blosum62_matrix import calculate_blosum62_similarity


_BASES = "ACGT"
_COMPLEMENT = str.maketrans("ACGT", "TGCA")
_COLUMNS = [
    "modified_sequence_1", "modified_sequence_2",
    "integrated_seq_1", "integrated_seq_2",
    "translated_aa_seq_1", "translated_aa_seq_2",
    "translated_integrated_seq_1", "translated_integrated_seq_2",
    "candidate_source",
]


def _reverse_complement(dna: str) -> str:
    return dna.translate(_COMPLEMENT)[::-1]


def _translate(dna: str) -> str:
    return str(Seq(dna).translate())


def propose_local_candidates(
    parent: Mapping,
    originals: tuple[str, str],
    overlap_length: int,
    aa_window: tuple[int, int],
    count: int,
    *,
    rng=None,
    min_identity: float = 0.34,
    protected_positions=None,
    target_protein: int = 1,
    mutation_orders: tuple[int, ...] | None = None,
) -> pd.DataFrame:
    """Return up to ``count`` distinct protein-changing valid DNA neighbors.

    ``aa_window`` is a half-open interval in the selected modified protein tail,
    including its terminal stop. Protected positions are zero-based AA indices
    in the two modified tails; all bases of their codons remain unchanged.
    For at least four requested candidates, roughly half are reserved for single
    substitutions, one quarter for doubles, and the remainder for triples.
    Higher orders use bounded random proposals; unavailable quotas are filled
    from valid lower-order neighbors. Budgets of up to three use singles only.
    No transformer, S4PRED, or ESM inference occurs.

    ``target_protein`` selects the window's coordinate system (default 1).
    Explicit ``mutation_orders`` requests a bounded mix of edit sizes instead
    of the ordinary single/double/triple allocation, for stall escape bursts.

    Identity and nonnegative BLOSUM filters match the generator's overlapped-AA
    acceptance convention, against ``originals`` rather than a drifting parent.
    Returned rows intentionally contain no inherited parent score values.
    """
    if type(count) is not int or count < 0:
        raise ValueError("count must be a nonnegative integer.")
    if type(overlap_length) is not int or overlap_length < 6:
        raise ValueError("overlap_length must be an integer of at least six bases.")
    if (len(aa_window) != 2 or any(type(v) is not int for v in aa_window)
            or not 0 <= aa_window[0] <= aa_window[1]):
        raise ValueError("aa_window must be a nonnegative half-open AA interval.")
    if (isinstance(min_identity, bool) or not math.isfinite(min_identity)
            or not 0 <= min_identity <= 1):
        raise ValueError("min_identity must be a finite fraction in [0, 1].")
    if len(originals) != 2:
        raise ValueError("Supply two original protein tails.")
    if type(target_protein) is not int or target_protein not in (1, 2):
        raise ValueError("target_protein must be 1 or 2.")
    if mutation_orders is not None and (not mutation_orders
            or any(type(order) is not int or not 1 <= order <= 12 for order in mutation_orders)
            or len(set(mutation_orders)) != len(mutation_orders)):
        raise ValueError("mutation_orders must contain distinct integers from 1 to 12.")
    if count == 0:
        return pd.DataFrame(columns=_COLUMNS)

    rng = random if rng is None else rng
    modified = tuple(str(parent[f"modified_sequence_{slot}"]) for slot in (1, 2))
    integrated = tuple(str(parent[f"integrated_seq_{slot}"]) for slot in (1, 2))
    for dna in modified + integrated:
        if len(dna) < overlap_length or len(dna) % 3 or set(dna) - set(_BASES):
            raise ValueError("Parent coding DNA must be complete uppercase DNA codons spanning the overlap.")
    dna = modified[1][-overlap_length:]
    reverse = _reverse_complement(dna)
    if (modified[0][-overlap_length:] != reverse
            or integrated[0][-overlap_length:] != reverse
            or integrated[1][-overlap_length:] != dna):
        raise ValueError("Parent coding DNA does not describe one compatible shared overlap.")
    parent_proteins = tuple(map(_translate, modified))
    for protein in parent_proteins + tuple(map(_translate, integrated)):
        if not protein.endswith("*") or protein.count("*") != 1:
            raise ValueError("Parent coding DNA must contain one terminal stop and no internal stops.")

    protected = (set(), set()) if protected_positions is None else tuple(map(set, protected_positions))
    if len(protected) != 2 or any(type(p) is not int or p < 0 for positions in protected for p in positions):
        raise ValueError("protected_positions must contain two sets of nonnegative AA indices.")
    prefix_lengths = tuple(len(value) - overlap_length for value in modified)
    # Raw DNA reads backwards in protein 1 and forwards in protein 2. The first
    # and last three raw bases are the two terminal stop codons in every phase.
    mutable = [
        pos for pos in range(3, overlap_length - 3)
        if aa_window[0] <= ((prefix_lengths[0] + overlap_length - 1 - pos) // 3
                           if target_protein == 1 else (prefix_lengths[1] + pos) // 3) < aa_window[1]
        and (prefix_lengths[0] + overlap_length - 1 - pos) // 3 not in protected[0]
        and (prefix_lengths[1] + pos) // 3 not in protected[1]
    ]
    if not mutable:
        return pd.DataFrame(columns=_COLUMNS)

    overlap_aas = int(round((overlap_length if overlap_length % 3 == 0 else overlap_length + 1) / 3))
    original_tails = tuple((str(seq).strip().rstrip("*") + "*")[-overlap_aas:] for seq in originals)
    if any(len(seq) != overlap_aas for seq in original_tails):
        raise ValueError("Original protein tails are too short for the selected overlap.")
    modified_prefixes = tuple(value[:-overlap_length] for value in modified)
    integrated_prefixes = tuple(value[:-overlap_length] for value in integrated)
    seen_dna = {dna}
    seen_pairs = {parent_proteins}
    rows = []

    def consider(edits):
        bases = list(dna)
        for position, base in edits:
            bases[position] = base
        candidate = "".join(bases)
        if candidate in seen_dna:
            return
        seen_dna.add(candidate)
        overlaps = (_reverse_complement(candidate), candidate)
        candidate_modified = tuple(prefix + overlap for prefix, overlap in zip(modified_prefixes, overlaps))
        proteins = tuple(map(_translate, candidate_modified))
        if proteins in seen_pairs or any(not p.endswith("*") or p.count("*") != 1 for p in proteins):
            return
        tails = tuple(p[-overlap_aas:] for p in proteins)
        for original, tail in zip(original_tails, tails):
            identity = sum(a == b for a, b in zip(original, tail)) / overlap_aas
            if identity < min_identity or round(calculate_blosum62_similarity(original, tail) / overlap_aas, 2) < 0:
                return
        candidate_integrated = tuple(prefix + overlap for prefix, overlap in zip(integrated_prefixes, overlaps))
        integrated_proteins = tuple(map(_translate, candidate_integrated))
        # Integrated sequences can have longer fixed prefixes than the model
        # tails; validate their actual coding junctions too.
        if any(not p.endswith("*") or p.count("*") != 1 for p in integrated_proteins):
            return
        seen_pairs.add(proteins)
        rows.append(dict(zip(_COLUMNS, (
            *candidate_modified, *candidate_integrated, *proteins,
            *integrated_proteins, "local",
        ))))

    if mutation_orders is not None:
        orders = [order for order in mutation_orders if order <= len(mutable)]
        if not orders:
            return pd.DataFrame(columns=_COLUMNS)
        base, extra = divmod(count, len(orders))
        for index, order in enumerate(orders):
            quota = base + (index < extra)
            if quota == 0 or len(rows) >= count:
                continue
            target = min(count, len(rows) + quota)
            for _ in range(max(64, count * 20)):
                positions = rng.sample(mutable, order)
                consider(tuple((pos, rng.choice([b for b in _BASES if b != dna[pos]])) for pos in positions))
                if len(rows) >= target:
                    break
        # Refill any unavailable high-order quotas without unbounded retries.
        for _ in range(max(64, count * 20)):
            if len(rows) >= count:
                break
            order = rng.choice(orders)
            positions = rng.sample(mutable, order)
            consider(tuple((pos, rng.choice([b for b in _BASES if b != dna[pos]])) for pos in positions))
        return pd.DataFrame(rows, columns=_COLUMNS)

    singles = [(pos, base) for pos in mutable for base in _BASES if base != dna[pos]]
    rng.shuffle(singles)
    single_target = count if count <= 3 else (count + 1) // 2
    double_target = 0 if count <= 3 else count // 4
    triple_target = count - single_target - double_target
    single_cursor = 0

    def add_singles(target):
        nonlocal single_cursor
        while single_cursor < len(singles) and len(rows) < target:
            edit = singles[single_cursor]
            single_cursor += 1
            consider((edit,))

    def add_random_order(order, target):
        if len(mutable) < order or len(rows) >= target:
            return
        for _ in range(max(64, count * 20)):
            positions = rng.sample(mutable, order)
            consider(tuple((pos, rng.choice([base for base in _BASES if base != dna[pos]]))
                           for pos in positions))
            if len(rows) >= target:
                break

    add_singles(single_target)
    add_random_order(2, len(rows) + double_target)
    add_random_order(3, len(rows) + triple_target)
    # A constrained window may not contain enough valid high-order neighbors.
    # Spend its unused slots on remaining singles and then doubles, rather than
    # silently discarding the candidate budget or retrying without a bound.
    add_singles(count)
    if count >= 4:
        add_random_order(2, count)
    return pd.DataFrame(rows, columns=_COLUMNS)
