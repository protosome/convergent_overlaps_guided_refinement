"""Exact batched maximum-score DNA decoding with two-frame constraints.

CUDA uses a fused Triton recurrence and traceback, not one launch per base.
The torch implementation is a CPU reference and correctness oracle.
"""
from dataclasses import dataclass

import torch

from .coding_constraints import BASES, transition_mask


@dataclass
class DecodedDNA:
    bases: torch.Tensor  # [B,L], A/C/G/T = 0/1/2/3; -1 for infeasible rows
    feasible: torch.Tensor
    scores: torch.Tensor

    def strings(self):
        """Transfer results together, only when downstream CPU code needs DNA."""
        return ["" if row[0] < 0 else "".join(BASES[index] for index in row)
                for row in self.bases.cpu().tolist()]


def _decode_torch(scores, allowed):
    batch, length, _ = scores.shape
    state = scores.new_full((batch, 16), -torch.inf)
    state[:, 0] = 0
    back = torch.empty((batch, length, 16), dtype=torch.long, device=scores.device)
    for pos in range(length):
        candidates = state[:, :, None] + scores[:, pos, None, :]
        candidates = candidates.masked_fill(~allowed[:, pos].view(batch, 16, 4), -torch.inf)
        state, back[:, pos] = candidates.view(batch, 4, 16).max(1)
    best_score, suffix = state.max(-1)
    feasible = torch.isfinite(best_score)
    result = torch.empty((batch, length), dtype=torch.long, device=scores.device)
    rows = torch.arange(batch, device=scores.device)
    for pos in range(length - 1, -1, -1):
        result[:, pos] = suffix % 4
        suffix = back[rows, pos, suffix] * 4 + suffix // 4
    result.masked_fill_(~feasible[:, None], -1)
    return DecodedDNA(result, feasible, best_score)


def decode_dna(logits, prefixes, *, length=None, base_ids=None, fixed_bases=None, backend="auto"):
    """Decode highest-scoring valid DNA, or report infeasibility explicitly.

    logits: [B,T,V] (or [T,V]); prefixes: [(reverse_prefix,direct_prefix),...].
    base_ids maps A/C/G/T to output vocabulary IDs; None means four A/C/G/T
    logits. Negative infinity can exclude bases; NaN or +inf invalidates a row.
    """
    if logits.ndim == 2:
        logits = logits.unsqueeze(0)
    if logits.ndim != 3 or not logits.is_floating_point():
        raise ValueError("Expected floating-point [B,T,V] logits.")
    length = logits.shape[1] if length is None else length
    if not 3 <= length <= logits.shape[1] or logits.shape[0] != len(prefixes):
        raise ValueError("Invalid DNA length or coding-prefix batch size.")
    if base_ids is None:
        if logits.shape[-1] != 4:
            raise ValueError("Supply base_ids when logits have more than four classes.")
        indices = list(range(4))
    else:
        if set(base_ids) != set(BASES):
            raise ValueError("base_ids must map exactly A/C/G/T.")
        indices = [base_ids[b] for b in BASES]
        if len(set(indices)) != 4 or any(not isinstance(i, int) or not 0 <= i < logits.shape[-1]
                                         for i in indices):
            raise ValueError("Invalid nucleotide vocabulary IDs.")
    scores = logits[:, :length, indices].detach()
    invalid = (torch.isnan(scores) | torch.isposinf(scores)).any(dim=(1, 2))
    scores = scores.masked_fill(invalid[:, None, None], -torch.inf).contiguous()
    allowed = transition_mask(prefixes, length, fixed_bases=fixed_bases, device=scores.device)
    if backend not in ("auto", "torch", "triton"):
        raise ValueError("Decoder backend must be auto, torch, or triton.")
    if backend == "triton" or (backend == "auto" and scores.is_cuda):
        from .constrained_decode_triton import decode_triton
        return decode_triton(scores, allowed)
    if scores.is_cuda:
        raise ValueError("Use the fused Triton decoder on CUDA; torch is the CPU reference.")
    return _decode_torch(scores, allowed)


# Keep this distribution in parity with the self-contained v7 v4 notebook.
def _forward_log_masses(scores, allowed):
    """Log partition recurrence on the SAME 16-state graph used by Viterbi."""
    batch, length, _ = scores.shape
    state = scores.new_full((batch, 16), -torch.inf)
    state[:, 0] = 0.0
    history = [state]
    for pos in range(length):
        candidates = state[:, :, None] + scores[:, pos, None, :]
        candidates = candidates.masked_fill(~allowed[:, pos].view(batch, 16, 4), -torch.inf)
        state = candidates.view(batch, 4, 16).logsumexp(dim=1)
        history.append(state)
    return torch.stack(history, dim=1)


@torch.no_grad()
def sample_dna(logits, prefixes, *, length=None, base_ids=None, fixed_bases=None,
               temperature=1.0, generator=None, backend="auto"):
    """Sample exactly from exp(sum(logit)/temperature) conditioned on valid coding.

    Uses log-sum-exp forward masses and categorical backward draws. CUDA fuses
    the recurrence and draws into one kernel; CPU retains its torch reference.
    Unlike changing temperature before Viterbi, this explores alternative valid paths.
    Infeasible/invalid rows return -1 bases, matching DecodedDNA's existing contract.
    """
    if logits.ndim == 2:
        logits = logits.unsqueeze(0)
    if logits.ndim != 3 or not logits.is_floating_point():
        raise ValueError("Expected floating-point [B,T,V] logits.")
    if backend not in ("auto", "torch", "triton"):
        raise ValueError("Sampler backend must be auto, torch, or triton.")
    length = logits.shape[1] if length is None else length
    if type(length) is not int or not 3 <= length <= logits.shape[1] or len(prefixes) != len(logits):
        raise ValueError("Invalid DNA length or prefix batch size.")
    if base_ids is None:
        if logits.shape[-1] != 4:
            raise ValueError("Supply base_ids for vocabulary logits.")
        indices = list(range(4))
    else:
        if set(base_ids) != set(BASES):
            raise ValueError("base_ids must map exactly A/C/G/T.")
        indices = [base_ids[b] for b in BASES]
        if len(set(indices)) != 4 or any(type(i) is not int or not 0 <= i < logits.shape[-1] for i in indices):
            raise ValueError("Invalid nucleotide vocabulary IDs.")
    temperatures = torch.as_tensor(temperature, device=logits.device, dtype=torch.float32)
    if temperatures.ndim == 0:
        temperatures = temperatures.expand(len(logits))
    if (temperatures.shape != (len(logits),) or not torch.isfinite(temperatures).all()
            or (temperatures <= 0).any()):
        raise ValueError("Temperature must be positive, finite, and scalar or [B].")
    scores = logits[:, :length, indices].float() / temperatures[:, None, None]
    invalid = (torch.isnan(scores) | torch.isposinf(scores)).any(dim=(1, 2))
    scores = scores.masked_fill(invalid[:, None, None], -torch.inf)
    allowed = transition_mask(prefixes, length, fixed_bases=fixed_bases, device=scores.device)
    if backend == "triton" or (backend == "auto" and scores.is_cuda):
        if not scores.is_cuda:
            raise ValueError("The Triton sampler requires CUDA; use torch on CPU.")
        from .constrained_decode_triton import sample_triton
        return sample_triton(scores, allowed, generator=generator)
    history = _forward_log_masses(scores, allowed)
    feasible = torch.isfinite(history[:, -1].logsumexp(-1))
    rows = torch.arange(len(scores), device=scores.device)
    # Safe dummy distributions avoid multinomial(NaN) for infeasible rows.
    final = history[:, -1].masked_fill(~feasible[:, None], 0.0)
    suffix = torch.multinomial(final.softmax(-1), 1, generator=generator).squeeze(1)
    result = torch.empty((len(scores), length), dtype=torch.long, device=scores.device)
    oldest = torch.arange(4, device=scores.device)[None, :]
    for pos in range(length - 1, -1, -1):
        result[:, pos] = suffix % 4
        predecessors = oldest * 4 + suffix[:, None] // 4
        transitions = oldest * 16 + suffix[:, None]
        weights = history[:, pos].gather(1, predecessors)
        weights = weights.masked_fill(~allowed[:, pos].gather(1, transitions), -torch.inf)
        weights = weights.masked_fill(~feasible[:, None], 0.0)
        chosen = torch.multinomial(weights.softmax(-1), 1, generator=generator).squeeze(1)
        suffix = chosen * 4 + suffix // 4
    path_scores = scores.gather(2, result[:, :, None]).squeeze(2).sum(1)
    path_scores.masked_fill_(~feasible, -torch.inf)
    result.masked_fill_(~feasible[:, None], -1)
    return DecodedDNA(result, feasible, path_scores)
