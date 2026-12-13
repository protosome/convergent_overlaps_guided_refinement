"""One GPU program per candidate: 16-state recurrence and on-device traceback."""
import torch
import triton
import triton.language as tl

from .constrained_decode import DecodedDNA


@triton.jit
def _viterbi_kernel(Scores, Allowed, Back, Result, Best, Feasible, LENGTH: tl.constexpr):
    row = tl.program_id(0)
    suffix = tl.arange(0, 16)
    oldest = tl.arange(0, 4)
    state = tl.where(suffix == 0, 0.0, -float("inf"))
    for pos in range(LENGTH):
        # Matrix rows enumerate the dropped oldest base; columns enumerate the
        # new suffix. Every column has exactly four possible predecessors.
        predecessor = oldest[:, None] * 4 + suffix[None, :] // 4
        previous = tl.gather(state, tl.reshape(predecessor, (64,)), 0)
        previous = tl.reshape(previous, (4, 16))
        unary = tl.load(Scores + row * LENGTH * 4 + pos * 4 + suffix % 4)
        allowed = tl.load(Allowed + row * LENGTH * 64 + pos * 64
                          + oldest[:, None] * 16 + suffix[None, :])
        values = tl.where(allowed, previous + unary[None, :], -float("inf"))
        state = tl.max(values, 0)
        # Match torch's first-predecessor tie breaking.
        parent = tl.min(tl.where(values == state[None, :], oldest[:, None], 4), 0)
        tl.store(Back + row * LENGTH * 16 + pos * 16 + suffix, parent)
    best = tl.max(state, 0)
    end = tl.min(tl.where(state == best, suffix, 16), 0)
    feasible = (best > -float("inf")) & (best < float("inf"))
    tl.store(Best + row, best)
    tl.store(Feasible + row, feasible)
    current = end
    for step in range(LENGTH):
        pos = LENGTH - 1 - step
        tl.store(Result + row * LENGTH + pos, tl.where(feasible, current % 4, -1))
        parent = tl.load(Back + row * LENGTH * 16 + pos * 16 + current)
        current = parent.to(tl.int32) * 4 + current // 4


def decode_triton(scores, allowed):
    batch, length, _ = scores.shape
    scores = scores.float().contiguous()
    back = torch.empty((batch, length, 16), dtype=torch.uint8, device=scores.device)
    bases = torch.empty((batch, length), dtype=torch.long, device=scores.device)
    best = torch.empty(batch, dtype=torch.float32, device=scores.device)
    feasible = torch.empty(batch, dtype=torch.bool, device=scores.device)
    _viterbi_kernel[(batch,)](scores, allowed, back, bases, best, feasible, length, num_warps=4)
    return DecodedDNA(bases, feasible, best)


@triton.jit
def _sample_kernel(Scores, Allowed, Uniforms, History, Result, PathScore, Feasible,
                   LENGTH: tl.constexpr):
    """Exact forward-filter/backward-sample on the 16-state coding graph."""
    row = tl.program_id(0)
    suffix = tl.arange(0, 16)
    oldest = tl.arange(0, 4)
    state = tl.where(suffix == 0, 0.0, -float("inf"))
    tl.store(History + row * (LENGTH + 1) * 16 + suffix, state)
    for pos in range(LENGTH):
        predecessor = oldest[:, None] * 4 + suffix[None, :] // 4
        previous = tl.gather(state, tl.reshape(predecessor, (64,)), 0)
        previous = tl.reshape(previous, (4, 16))
        unary = tl.load(Scores + row * LENGTH * 4 + pos * 4 + suffix % 4)
        allowed = tl.load(Allowed + row * LENGTH * 64 + pos * 64
                          + oldest[:, None] * 16 + suffix[None, :])
        values = tl.where(allowed, previous + unary[None, :], -float("inf"))
        maximum = tl.max(values, 0)
        # All-infeasible columns must stay -inf, without evaluating -inf--inf.
        shift = tl.where(maximum > -float("inf"), maximum, 0.0)
        state = tl.log(tl.sum(tl.exp(values - shift[None, :]), 0)) + shift
        tl.store(History + row * (LENGTH + 1) * 16 + (pos + 1) * 16 + suffix, state)

    maximum = tl.max(state, 0)
    feasible = (maximum > -float("inf")) & (maximum < float("inf"))
    weights = tl.exp(tl.where(feasible, state - maximum, 0.0))
    cumulative = tl.cumsum(weights, 0)
    draw = tl.load(Uniforms + row * (LENGTH + 1) + LENGTH) * tl.sum(weights, 0)
    # Strict comparison skips zero-probability entries even when uniform==0.
    current = tl.min(tl.where(cumulative > draw, suffix, 16), 0)
    # A float product can round a near-one uniform up to the total mass.
    # Fall back to its last positive entry, which is necessarily reachable.
    last_positive = tl.max(tl.where(weights > 0.0, suffix, 0), 0)
    current = tl.minimum(current, last_positive)
    path_score = 0.0
    for step in range(LENGTH):
        pos = LENGTH - 1 - step
        base = current % 4
        tl.store(Result + row * LENGTH + pos, tl.where(feasible, base, -1))
        path_score += tl.load(Scores + row * LENGTH * 4 + pos * 4 + base)
        backward_previous = tl.load(History + row * (LENGTH + 1) * 16 + pos * 16
                                    + oldest * 4 + current // 4)
        backward_allowed = tl.load(Allowed + row * LENGTH * 64 + pos * 64 + oldest * 16 + current)
        log_weights = tl.where(backward_allowed, backward_previous, -float("inf"))
        backward_maximum = tl.max(log_weights, 0)
        backward_weights = tl.exp(tl.where(feasible, log_weights - backward_maximum, 0.0))
        backward_cumulative = tl.cumsum(backward_weights, 0)
        backward_draw = tl.load(Uniforms + row * (LENGTH + 1) + pos) * tl.sum(backward_weights, 0)
        chosen = tl.min(tl.where(backward_cumulative > backward_draw, oldest, 4), 0)
        last_positive_parent = tl.max(tl.where(backward_weights > 0.0, oldest, 0), 0)
        chosen = tl.minimum(chosen, last_positive_parent)
        current = chosen * 4 + current // 4
    tl.store(PathScore + row, tl.where(feasible, path_score, -float("inf")))
    tl.store(Feasible + row, feasible)


def sample_triton(scores, allowed, *, generator=None, uniforms=None):
    """Sample all bases in one GPU launch, with torch-owned reproducible RNG.

    ``scores`` already includes temperature scaling and invalid-row masking.
    Optional uniforms support paired CPU/GPU tests; production draws once from
    the supplied torch generator instead of launching one draw per nucleotide.
    """
    batch, length, _ = scores.shape
    scores = scores.float().contiguous()
    if uniforms is None:
        uniforms = torch.rand((batch, length + 1), dtype=torch.float32,
                              device=scores.device, generator=generator)
    elif uniforms.shape != (batch, length + 1) or uniforms.device != scores.device:
        raise ValueError("uniforms must have shape [B,L+1] on the scores device.")
    uniforms = uniforms.float().contiguous()
    history = torch.empty((batch, length + 1, 16), dtype=torch.float32, device=scores.device)
    bases = torch.empty((batch, length), dtype=torch.long, device=scores.device)
    path_score = torch.empty(batch, dtype=torch.float32, device=scores.device)
    feasible = torch.empty(batch, dtype=torch.bool, device=scores.device)
    _sample_kernel[(batch,)](scores, allowed, uniforms, history, bases, path_score,
                             feasible, length, num_warps=4)
    return DecodedDNA(bases, feasible, path_score)
