"""Joint coding-frame constraints for one shared DNA molecule.

Base order is A,C,G,T throughout this module. Slot zero reads the reverse
complement; slot one reads direct DNA. Only the two actual frames are checked.
"""
from functools import lru_cache

import torch
from Bio.Data import CodonTable

BASES = "ACGT"
BASE_INDEX = {base: index for index, base in enumerate(BASES)}
STOP_CODES = (48, 50, 56)  # TAA, TAG, TGA in base-four A,C,G,T encoding.
CONTEXT_DIM = 22  # two three-way phases and two two-base prefix suffixes.


@lru_cache(maxsize=16384)
def prefix_metadata(prefix, length):
    if length < 3:
        raise ValueError("The constrained decoder requires at least three DNA bases.")
    if not isinstance(prefix, str) or set(prefix) - set(BASES):
        raise ValueError("Coding prefixes must contain only uppercase A/C/G/T.")
    if (len(prefix) + length) % 3:
        raise ValueError("Each coding prefix plus overlap must form complete codons.")
    stops = CodonTable.unambiguous_dna_by_id[1].stop_codons
    valid = not any(prefix[i:i + 3] in stops for i in range(0, len(prefix) - 2, 3))
    tail = ("AA" + prefix)[-2:]
    return len(prefix), BASE_INDEX[tail[0]], BASE_INDEX[tail[1]], valid


def prefix_tensors(prefixes, length, device):
    if not prefixes or any(len(pair) != 2 for pair in prefixes):
        raise ValueError("Supply two ordered coding prefixes for every batch row.")
    return torch.tensor([[prefix_metadata(p, length) for p in pair] for pair in prefixes],
                        dtype=torch.long, device=device)


def refinement_context(prefixes, length, max_length, device=None):
    """Return [B,max_length,22] phase and actual boundary-base features."""
    if max_length < length:
        raise ValueError("The DNA length exceeds the model canvas.")
    meta = prefix_tensors(prefixes, length, device)
    pos = torch.arange(max_length, device=device)
    reverse = (meta[:, 0, 0, None] + length - 1 - pos) % 3
    direct = (meta[:, 1, 0, None] + pos) % 3
    phases = torch.cat([torch.nn.functional.one_hot(reverse, 3),
                        torch.nn.functional.one_hot(direct, 3)], -1)
    suffix = torch.nn.functional.one_hot(meta[:, :, 1:3], 4).flatten(1)
    result = torch.cat([phases, suffix[:, None].expand(-1, max_length, -1)], -1).float()
    return result * (pos < length)[None, :, None]


def transition_mask(prefixes, length, *, fixed_bases=None, device=None):
    """Allowed [B,L,64] transitions (old two-base suffix, new base).

    Construct masks with tensor operations on the destination device. Prefix
    validation is cached; no Python search over candidate DNA is performed.
    Terminal codons may be any standard stop unless hard locks restrict them.
    """
    meta = prefix_tensors(prefixes, length, device)
    batch = len(prefixes)
    code = torch.arange(64, device=device)
    a, b, c = code // 16, code // 4 % 4, code % 4
    reverse_code = (3 - c) * 16 + (3 - b) * 4 + (3 - a)
    stop = torch.zeros(64, dtype=torch.bool, device=device)
    stop[list(STOP_CODES)] = True
    pos = torch.arange(length, device=device)[None, :, None]
    allowed = torch.ones((batch, length, 64), dtype=torch.bool, device=device)

    # Fully variable codons in the two actual frames; reverse codons close at
    # the largest raw DNA index even though coding proceeds right to left.
    direct_full = (pos >= 2) & ((meta[:, 1, 0, None, None] + pos - 2) % 3 == 0)
    reverse_full = (pos >= 2) & ((meta[:, 0, 0, None, None] + length - 1 - pos) % 3 == 0)
    allowed &= ~direct_full | (stop[code][None, None] == (pos == length - 1))
    allowed &= ~reverse_full | (stop[reverse_code][None, None] == (pos == 2))

    # Junction codons with one or two bases from the fixed coding prefix.
    for slot in (0, 1):
        phase = meta[:, slot, 0, None, None] % 3
        penultimate = meta[:, slot, 1, None, None]
        last = meta[:, slot, 2, None, None]
        if slot == 1:
            junction_one = last * 16 + b * 4 + c
            junction_two = penultimate * 16 + last * 4 + c
            at_one, at_two = pos == 1, pos == 0
        else:
            junction_one = last * 16 + (3 - c) * 4 + (3 - b)
            junction_two = penultimate * 16 + last * 4 + (3 - c)
            at_one = at_two = pos == length - 1
        allowed &= ~((phase == 1) & at_one) | ~stop[junction_one]
        allowed &= ~((phase == 2) & at_two) | ~stop[junction_two]

    locks = fixed_bases or {}
    if isinstance(locks, dict):
        locks = [locks] * batch
    if len(locks) != batch:
        raise ValueError("Hard locks must have one mapping per batch row.")
    lock_array = torch.full((batch, length), -1, dtype=torch.long)
    for row, mapping in enumerate(locks):
        for index, base in mapping.items():
            if not isinstance(index, int) or not 0 <= index < length or base not in BASE_INDEX:
                raise ValueError("Hard locks must map in-range DNA positions to A/C/G/T.")
            lock_array[row, index] = BASE_INDEX[base]
    lock_array = lock_array.to(device)
    allowed &= (lock_array[:, :, None] < 0) | (lock_array[:, :, None] == c)
    allowed &= meta[:, :, 3].bool().all(-1)[:, None, None]
    return allowed.contiguous()
