"""Minimum-edit stop repair shared by notebook and runtime inference.

Repairs one shared DNA molecule jointly in its direct/reverse coding frames.
No model calls, random draws, optimizer operations, or scoring thresholds.
"""

import torch
from Bio.Data import CodonTable
from Bio.Seq import Seq


def repair_internal_stops(dna, coding_prefixes, logits, base_ids, *, fixed_bases=None):
    """Remove internal stops jointly, preserving DNA length and terminal codons.

    The first protein uses reverse-complement DNA; the second uses direct DNA.
    Minimize nucleotide substitutions first, then maximize the sum of the
    model's log probabilities among repairs with that minimum edit count.
    coding_prefixes must be the actual flanking DNA used by the candidate.
    A dynamic program retains the last two bases, sufficient for both reading
    frames' codon constraints, including codons crossing the prefix junction.
    """
    info = {"success": False, "status": "unavailable", "edits": [], "edit_count": 0}
    if not dna or set(dna) - set("ACGT"):
        info["status"] = "repair_skipped_non_DNA_output"
        return dna, info
    if len(coding_prefixes) != 2:
        raise ValueError("Repair needs the two ordered coding-DNA prefixes.")
    if any(set(prefix) - set("ACGT") for prefix in coding_prefixes):
        info["status"] = "repair_skipped_non_DNA_prefix"
        return dna, info
    length = len(dna)
    if logits.ndim != 2 or logits.shape[0] < length or not torch.isfinite(logits).all():
        raise ValueError("Repair needs finite [output_position, class] logits aligned to DNA.")
    if set(base_ids) != set("ACGT") or len(set(base_ids.values())) != 4 or any(
        not isinstance(index, int) or not 0 <= index < logits.shape[1]
        for index in base_ids.values()
    ):
        raise ValueError("base_ids must map A, C, G, T to four valid output class IDs.")
    log_probs = logits.detach().to(device="cpu", dtype=torch.float64).log_softmax(-1)
    scores = [{base: float(log_probs[pos, index]) for base, index in base_ids.items()}
              for pos in range(length)]
    complement = dict(zip("ACGT", "TGCA"))
    stop_codons = set(CodonTable.unambiguous_dna_by_id[1].stop_codons)
    constraints = [[] for _ in dna]
    fixed_bases = dict(fixed_bases or {})
    for position, base in fixed_bases.items():
        if not isinstance(position, int) or not 0 <= position < length or base not in "ACGT":
            raise ValueError("Fixed bases must map valid zero-based DNA positions to A/C/G/T.")
        if dna[position] != base:
            info["status"] = "repair_fixed_bases_disagree_with_raw_output"
            return dna, info
    original_coding, original_aa = [], []

    for slot, prefix in enumerate(coding_prefixes):
        overlap = str(Seq(dna).reverse_complement()) if slot == 0 else dna
        prefix_length = len(prefix)
        coding = prefix + overlap
        if len(coding) % 3:
            info["status"] = "repair_skipped_incomplete_coding_frame"
            return dna, info
        aa = str(Seq(coding).translate())
        original_coding.append(coding)
        original_aa.append(aa)
        # This repair deliberately does not invent or move terminal stops.
        if not aa.endswith("*"):
            info["status"] = "repair_skipped_missing_terminal_stop"
            return dna, info
        prefix = coding[:prefix_length]
        for start in range(0, len(coding), 3):
            terminal = start == len(coding) - 3
            terms = []
            for offset in range(start, start + 3):
                if offset < prefix_length:
                    terms.append((None, prefix[offset], False))
                else:
                    local_index = offset - prefix_length
                    raw_index = length - 1 - local_index if slot == 0 else local_index
                    terms.append((raw_index, None, slot == 0))
                    if terminal:
                        fixed_bases[raw_index] = dna[raw_index]
            variable_indices = [index for index, _, _ in terms if index is not None]
            required_codon = coding[start:start + 3] if terminal else None
            if not variable_indices:
                fixed_codon = "".join(base for _, base, _ in terms)
                if (terminal and fixed_codon != required_codon) or (
                    not terminal and fixed_codon in stop_codons
                ):
                    info["status"] = "repair_impossible_fixed_prefix_stop"
                    return dna, info
            else:
                assert max(variable_indices) - min(variable_indices) <= 2
                constraints[max(variable_indices)].append((terms, required_codon))

    raw_score = sum(scores[pos][base] for pos, base in enumerate(dna))
    if all(aa.endswith("*") and aa.count("*") == 1 for aa in original_aa):
        info.update(success=True, status="already_stop_free", raw_log_score=raw_score,
                    repaired_log_score=raw_score, log_score_cost=0.0)
        return dna, info

    # state -> (edit_count, log_score, DNA prefix); edit count takes priority.
    states = {"": (0, 0.0, "")}
    for pos in range(length):
        next_states = {}
        alternatives = fixed_bases[pos] if pos in fixed_bases else "ACGT"
        for state, (edits, score, path) in states.items():
            for base in alternatives:
                recent = state + base
                left_index = pos - len(recent) + 1
                permitted = True
                for terms, required_codon in constraints[pos]:
                    codon = ""
                    for index, constant, reverse in terms:
                        nucleotide = constant if index is None else recent[index - left_index]
                        codon += complement[nucleotide] if reverse else nucleotide
                    if (required_codon is not None and codon != required_codon) or (
                        required_codon is None and codon in stop_codons
                    ):
                        permitted = False
                        break
                if not permitted:
                    continue
                new_edits = edits + (base != dna[pos])
                new_score = score + scores[pos][base]
                suffix = recent[-2:]
                previous = next_states.get(suffix)
                if previous is None or (-new_edits, new_score) > (-previous[0], previous[1]):
                    next_states[suffix] = (new_edits, new_score, path + base)
        states = next_states
        if not states:
            info["status"] = "repair_impossible_with_fixed_terminal_codons"
            return dna, info
    edit_count, repaired_score, repaired = max(states.values(), key=lambda item: (-item[0], item[1]))
    for slot, prefix in enumerate(coding_prefixes):
        overlap = str(Seq(repaired).reverse_complement()) if slot == 0 else repaired
        coding = prefix + overlap
        aa = str(Seq(coding).translate())
        if not (aa.endswith("*") and aa.count("*") == 1) or coding[-3:] != original_coding[slot][-3:]:
            raise RuntimeError("Repair failed its independent translation/terminal-codon check.")
    edits = [{"output_position": pos + 1, "original_base": old, "repaired_base": new,
              "log_score_cost": scores[pos][old] - scores[pos][new]}
             for pos, (old, new) in enumerate(zip(dna, repaired)) if old != new]
    info.update(success=True, status="repaired", edit_count=edit_count, edits=edits,
                raw_log_score=raw_score, repaired_log_score=repaired_score,
                log_score_cost=raw_score - repaired_score)
    return repaired, info
