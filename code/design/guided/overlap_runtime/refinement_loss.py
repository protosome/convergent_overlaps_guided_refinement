"""GPU differentiable codon losses in the actual two coding frames."""
import itertools

import torch
import torch.nn.functional as F
from Bio.Align import substitution_matrices
from Bio.Data import CodonTable

from .coding_constraints import BASES, BASE_INDEX, STOP_CODES, prefix_metadata

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY*"
AA_INDEX = {aa: index for index, aa in enumerate(AMINO_ACIDS)}


def _reward_table():
    table = CodonTable.unambiguous_dna_by_id[1]
    blosum = substitution_matrices.load("BLOSUM62")
    translated = [table.forward_table.get("".join(codon), "*")
                  for codon in itertools.product(BASES, repeat=3)]
    rewards = []
    for expected in AMINO_ACIDS:
        rewards.append([0.0 if actual == "*" or expected == "*" else
                        .5 * (expected == actual) + .5 * (float(blosum[expected, actual]) + 4) / 15
                        for actual in translated])
    return torch.tensor(rewards)


class TwoFrameLoss(torch.nn.Module):
    """CE for labeled rows; stop, terminal and similarity losses for every row.

    Labels use the saved output vocabulary; -100 marks unlabeled shuffled rows.
    Expected-AA similarity rewards are an equally weighted identity/BLOSUM62
    surrogate. They do not require either protein to match exactly.
    """

    def __init__(self, base_token_ids=(2, 3, 4, 1), stop_weight=1.,
                 terminal_weight=1., similarity_weight=1., iteration_weights=(.2, .3, .5)):
        super().__init__()
        self.register_buffer("base_token_ids", torch.tensor(base_token_ids))
        self.register_buffer("rewards", _reward_table())
        stop = torch.zeros(64, dtype=torch.bool)
        stop[list(STOP_CODES)] = True
        self.register_buffer("stop_codons", stop)
        self.stop_weight = stop_weight
        self.terminal_weight = terminal_weight
        self.similarity_weight = similarity_weight
        self.iteration_weights = iteration_weights

    def _frame_losses(self, probabilities, suffix, target, slot):
        batch, length, _ = probabilities.shape
        if slot == 0:
            probabilities = probabilities.flip((1, 2))  # reverse plus complement ACGT -> TGCA
        device = probabilities.device
        coding = torch.cat([suffix, probabilities], 1)
        count = (length + 2) // 3
        positions = (torch.arange(count, device=device)[:, None] * 3 - (-length % 3)
                     + torch.arange(3, device=device)[None] + 2)
        per_base = coding[:, positions]
        joint = (per_base[:, :, 0, :, None, None] * per_base[:, :, 1, None, :, None]
                 * per_base[:, :, 2, None, None, :]).flatten(-3)
        q_stop = joint[:, :, self.stop_codons].sum(-1)
        eps = torch.finfo(probabilities.dtype).eps
        internal_penalty = -torch.log1p(-q_stop.clamp(max=1 - eps))
        stop_loss = internal_penalty[:, :-1].sum() / max(1, batch * (count - 1))
        terminal_loss = -q_stop[:, -1].clamp_min(eps).log().mean()
        reward = (joint * self.rewards[target]).sum(-1)
        similarity_loss = (1 - reward[:, :-1]).sum() / max(1, batch * (count - 1))
        expected_stops = q_stop[:, :-1].sum() / batch
        return stop_loss, terminal_loss, similarity_loss, expected_stops

    def forward(self, iteration_logits, labels, proteins, prefixes):
        if isinstance(iteration_logits, torch.Tensor):
            iteration_logits = [iteration_logits]
        length = len(proteins[0][0]) * 3 - len(prefixes[0][0])
        if any(3 * len(p[slot]) - len(prefix[slot]) != length
               for p, prefix in zip(proteins, prefixes) for slot in (0, 1)):
            raise ValueError("All examples in a batch must have one overlap length.")
        frame_data = []
        for slot in (0, 1):
            suffixes, targets = [], []
            for pair, prefix_pair in zip(proteins, prefixes):
                protein, prefix = pair[slot], prefix_pair[slot]
                prefix_metadata(prefix, length)
                if not protein.endswith("*") or "*" in protein[:-1]:
                    raise ValueError("Expected proteins must have one terminal stop.")
                suffixes.append([BASE_INDEX[b] for b in ("AA" + prefix)[-2:]])
                targets.append([AA_INDEX[a] for a in protein[-((length + 2) // 3):]])
            device = iteration_logits[0].device
            frame_data.append((F.one_hot(torch.tensor(suffixes, device=device), 4).float(),
                               torch.tensor(targets, device=device)))
        target = labels[:, :length]
        mapped = torch.full_like(target, -100)
        for index, token_id in enumerate(self.base_token_ids):
            mapped = torch.where(target == token_id, index, mapped)
        if ((target != -100) & (mapped == -100)).any():
            raise ValueError("DNA labels must be nucleotide IDs or -100 for unlabeled rows.")
        if len(iteration_logits) == len(self.iteration_weights):
            weights = self.iteration_weights
        else:
            weights = [1 / len(iteration_logits)] * len(iteration_logits)
        total, diagnostics = 0., []
        for weight, logits in zip(weights, iteration_logits):
            nucleotide = logits[:, :length, self.base_token_ids].float()
            ce = F.cross_entropy(nucleotide.flatten(0, 1), mapped.flatten(),
                                 ignore_index=-100, reduction="sum") / (mapped != -100).sum().clamp_min(1)
            probabilities = nucleotide.softmax(-1)
            frame = [self._frame_losses(probabilities, *frame_data[slot], slot)
                     for slot in (0, 1)]
            stop = sum(v[0] for v in frame) / 2
            terminal = sum(v[1] for v in frame) / 2
            similarity = sum(v[2] for v in frame) / 2
            loss = ce + self.stop_weight * stop + self.terminal_weight * terminal + self.similarity_weight * similarity
            total = total + weight * loss
            diagnostics.append({"loss": loss.detach(), "ce": ce.detach(), "stop": stop.detach(),
                                "terminal": terminal.detach(), "similarity": similarity.detach(),
                                "expected_internal_stops": sum(v[3] for v in frame).detach()})
        return total, diagnostics
