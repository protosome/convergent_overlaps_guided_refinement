"""Rank valid DNA proposals using the frozen ESM objective's input gradients.

Guidance changes proposal order only. The optimizer still scores the selected
DNA candidates using its existing ESM, S4PRED, identity and substitution scores.
"""
from __future__ import annotations

from collections.abc import Mapping
import weakref

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWYX"
_AA_INDEX = {aa: index for index, aa in enumerate(AMINO_ACIDS)}
_EMBEDDING_CACHE = weakref.WeakKeyDictionary()


def torch_contact_ssim(original: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
    """Differentiable skimage-default SSIM, data_range=1 and valid 7x7 windows.

    The sample-covariance correction is 49/48. Return one score per map, or a
    scalar for a single map. No clipping or score rounding is applied here.
    """
    if (original.shape != candidate.shape or original.ndim not in (2, 3)
            or original.shape[-1] != original.shape[-2] or original.shape[-1] < 7):
        raise ValueError("Contact maps must have matching square [N,N] or [B,N,N] shapes with N >= 7.")
    dtype = torch.float64 if torch.float64 in (original.dtype, candidate.dtype) else torch.float32
    x = original.to(dtype).reshape(-1, 1, *original.shape[-2:])
    y = candidate.to(dtype).reshape_as(x)
    average = lambda value: F.avg_pool2d(value, 7, stride=1)
    ux, uy = average(x), average(y)
    vx = (average(x * x) - ux.square()) * (49.0 / 48.0)
    vy = (average(y * y) - uy.square()) * (49.0 / 48.0)
    vxy = (average(x * y) - ux * uy) * (49.0 / 48.0)
    values = (((2 * ux * uy + .01 ** 2) * (2 * vxy + .03 ** 2))
              / ((ux.square() + uy.square() + .01 ** 2) * (vx + vy + .03 ** 2)))
    result = values.mean(dim=(1, 2, 3))
    return result[0] if original.ndim == 2 else result


def _clean(sequence) -> str:
    sequence = str(sequence).strip().replace(" ", "").rstrip("*")
    if not sequence or set(sequence) - set(AMINO_ACIDS):
        raise ValueError("ESM guidance needs nonempty protein tails without internal stops.")
    return sequence


def _amino_acid_embeddings(model, alphabet) -> torch.Tensor:
    layer = model.embed_tokens
    ids = tuple(alphabet.get_idx(aa) for aa in AMINO_ACIDS)
    weight = layer.weight
    signature = (weight.data_ptr(), weight._version, str(weight.device), weight.dtype, ids)
    cached = _EMBEDDING_CACHE.get(layer)
    if cached is None or cached[0] != signature:
        vectors = weight.detach().index_select(0, torch.tensor(ids, device=weight.device)).clone()
        _EMBEDDING_CACHE[layer] = (signature, vectors)
        return vectors
    return cached[1]


def esm_mutation_scores(
    parent: Mapping,
    original_tails: tuple[str, str],
    *,
    model_alphabet_converter,
    original_contacts,
    contact_forward,
    cache: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-position replacement gains in pair-mean ESM score points.

    Each array is [protein_length, len(AMINO_ACIDS)]. A gain is the first-order
    change for replacing one residue's embedding, with both proteins weighted
    equally. Cached gains are valid while the frozen model and references stay
    fixed; callers should use a per-row cache.
    """
    model, alphabet, converter = model_alphabet_converter
    sequences = tuple(_clean(parent[f"translated_aa_seq_{slot}"]) for slot in (1, 2))
    originals = tuple(map(_clean, original_tails))
    if len(originals) != 2 or len(original_contacts) != 2:
        raise ValueError("Supply two original protein tails and two cached contact maps.")
    if any(len(sequence) != len(original) for sequence, original in zip(sequences, originals)):
        raise ValueError("Parent and original protein tails must have matching lengths.")
    key = (*sequences, *originals, id(model))
    if cache is not None and key in cache:
        return cache[key]

    flags = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    modes = [(module, module.training) for module in model.modules()]
    captured = []
    rotary_caches = []
    handle = None
    try:
        for parameter, _ in flags:
            parameter.requires_grad_(False)
        model.eval()
        with torch.inference_mode(False), torch.enable_grad():
            # The scorer warms ESM's rotary tables inside inference_mode.
            # Autograd cannot save those inference tensors for backward; use
            # ordinary clones temporarily and restore the scorer's cache state.
            for module in model.modules():
                if all(hasattr(module, name) for name in ("_cos_cached", "_sin_cached", "_seq_len_cached")):
                    previous = {name: getattr(module, name) for name in
                                ("_cos_cached", "_sin_cached", "_seq_len_cached")}
                    rotary_caches.append((module, previous))
                    for name in ("_cos_cached", "_sin_cached"):
                        value = previous[name]
                        if isinstance(value, torch.Tensor) and torch.is_inference(value):
                            setattr(module, name, value.clone())
            _, _, tokens = converter([(str(index), sequence) for index, sequence in enumerate(sequences)])
            tokens = tokens.to(model.embed_tokens.weight.device)

            def capture_embedding(_module, _inputs, output):
                leaf = output.detach().clone().requires_grad_(True)
                captured.append(leaf)
                return leaf

            handle = model.embed_tokens.register_forward_hook(capture_embedding)
            contacts = contact_forward(model, tokens)
            handle.remove()
            handle = None
            if len(captured) != 1:
                raise RuntimeError("ESM guidance expected exactly one token-embedding lookup.")
            scores = []
            for slot, sequence in enumerate(sequences):
                # Preserve the CLI's existing contact-map slice, including its
                # first-residue removal. The final scorer remains unchanged.
                predicted = contacts[slot, 1:1 + len(sequence), 1:1 + len(sequence)]
                reference = torch.as_tensor(np.asarray(original_contacts[slot]), device=predicted.device)
                if reference.shape != predicted.shape:
                    raise ValueError("Cached reference contact shape disagrees with the CLI crop of the parent prediction.")
                scores.append(torch_contact_ssim(reference, predicted))
            objective = 50.0 * (scores[0] + scores[1])
            gradient = torch.autograd.grad(objective, captured[0])[0]
            vectors = _amino_acid_embeddings(model, alphabet)
            gains = []
            offset = int(alphabet.prepend_bos)
            for slot, sequence in enumerate(sequences):
                selected_gradient = gradient[slot, offset:offset + len(sequence)]
                residue_ids = torch.tensor([_AA_INDEX[aa] for aa in sequence], device=vectors.device)
                original_vectors = vectors.index_select(0, residue_ids)
                replacements = selected_gradient @ vectors.T
                replacements = replacements - (selected_gradient * original_vectors).sum(-1, keepdim=True)
                gains.append(replacements.detach().float().cpu().numpy())
            if not all(np.isfinite(gain).all() for gain in gains):
                raise FloatingPointError("ESM mutation guidance produced non-finite replacement gains.")
    finally:
        if handle is not None:
            handle.remove()
        for module, previous in rotary_caches:
            for name, value in previous.items():
                setattr(module, name, value)
        for parameter, flag in flags:
            parameter.requires_grad_(flag)
        for module, mode in modes:
            module.training = mode
    result = tuple(gains)
    if cache is not None:
        cache[key] = result
    return result


def rank_local_candidates(
    parent: Mapping,
    candidates: pd.DataFrame,
    original_tails: tuple[str, str],
    *,
    model_alphabet_converter,
    original_contacts,
    contact_forward,
    cache: dict | None = None,
    protein_weights: tuple[float, float] = (1.0, 1.0),
) -> pd.DataFrame:
    """Return candidates ranked by ESM gradient guidance, preserving indices.

    ``guidance_score`` is diagnostic and never replaces the exact Combined
    score. Proposals must already satisfy the shared-DNA coding constraints.
    """
    ranked = candidates.copy()
    if (len(protein_weights) != 2 or not all(np.isfinite(weight) and weight >= 0 for weight in protein_weights)
            or sum(protein_weights) <= 0):
        raise ValueError("protein_weights must contain two finite nonnegative values with positive sum.")
    if ranked.empty:
        ranked["guidance_score"] = pd.Series(dtype=float)
        return ranked
    gains = esm_mutation_scores(
        parent, original_tails, model_alphabet_converter=model_alphabet_converter,
        original_contacts=original_contacts, contact_forward=contact_forward, cache=cache)
    scores = np.zeros(len(ranked), dtype=float)
    for slot, gain in enumerate(gains, 1):
        for index, sequence in enumerate(ranked[f"translated_aa_seq_{slot}"]):
            clean = _clean(sequence)
            if len(clean) != len(gain):
                raise ValueError("Candidate and parent protein tails must have matching lengths.")
            scores[index] += protein_weights[slot - 1] * gain[np.arange(len(clean)), [_AA_INDEX[aa] for aa in clean]].sum()
    ranked["guidance_score"] = scores
    return ranked.sort_values("guidance_score", ascending=False, kind="stable")
