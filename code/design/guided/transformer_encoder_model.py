"""Model definition for the learned-iteration looped Transformer notebook.

The notebook trains one shared Transformer block repeatedly and adds a learned
embedding for each iteration.  ``TransformerModel`` preserves the architecture
used by legacy full-module checkpoints.
"""

import json
import math
from collections.abc import Mapping
from pathlib import Path

import torch
import torch.nn as nn


# Notebook configuration defaults.  Training runs can override these when
# constructing the model.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
max_length = 315
vocab_size = 27
embedding_dim = 156
num_heads = 13
ffn_dim = 192
num_blocks = 3  # Number of recurrent iterations, not independent blocks.
dropout_rate = 0.1
num_classes = vocab_size


class TransformerBlock(nn.Module):
    """Post-norm residual attention and feed-forward block."""

    def __init__(self, embedding_dim, num_heads, ffn_dim, dropout_rate=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embedding_dim, num_heads, dropout=dropout_rate, batch_first=True
        )
        self.dropout1 = nn.Dropout(dropout_rate)
        self.norm1 = nn.LayerNorm(embedding_dim, eps=1e-6)

        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, ffn_dim),
            nn.ReLU(),
            nn.Linear(ffn_dim, embedding_dim),
        )
        self.dropout2 = nn.Dropout(dropout_rate)
        self.norm2 = nn.LayerNorm(embedding_dim, eps=1e-6)

    def forward(self, x, return_attn=False, average_attn_weights=False):
        """Apply the block, optionally returning attention and sublayer outputs."""
        attn_out, attn_weights = self.attention(
            x,
            x,
            x,
            need_weights=return_attn,
            average_attn_weights=average_attn_weights,
        )
        attn_out = self.dropout1(attn_out)
        out1 = self.norm1(x + attn_out)

        ffn_out = self.ffn(out1)
        ffn_out = self.dropout2(ffn_out)
        out2 = self.norm2(out1 + ffn_out)

        if return_attn:
            return out2, attn_weights, attn_out, ffn_out
        return out2


class SinusoidalPositionalEncoding(nn.Module):
    """Sinusoidal sequence positions, added once before recurrent iterations."""

    def __init__(self, embedding_dim, max_length=max_length):
        super().__init__()
        position = torch.arange(0, max_length).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embedding_dim, 2)
            * -(torch.log(torch.tensor(10000.0)) / embedding_dim)
        )
        pe = torch.zeros(max_length, embedding_dim)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # Matches the notebook checkpoint format: this deterministic encoding
        # is a buffer for device movement, but is not stored in state_dicts.
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len].to(x.device)


class LoopedTransformerModel(nn.Module):
    """Recurrent-depth encoder with a shared block and learned step embeddings."""

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        num_blocks,
        num_heads,
        ffn_dim,
        max_length,
        dropout_rate,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.num_blocks = num_blocks
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.max_length = max_length
        self.dropout_rate = dropout_rate

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.pos_encoding = SinusoidalPositionalEncoding(embedding_dim, max_length)
        self.shared_block = TransformerBlock(
            embedding_dim, num_heads, ffn_dim, dropout_rate
        )

        self.iteration_embedding = nn.Embedding(num_blocks, embedding_dim)
        nn.init.normal_(self.iteration_embedding.weight, mean=0.0, std=0.02)

        self.norm = nn.LayerNorm(embedding_dim, dtype=torch.float32)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(embedding_dim, vocab_size, dtype=torch.float32)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def _iteration_input(self, h, iteration_idx):
        """Add this step's learned vector, broadcast over batch and sequence."""
        step = self.iteration_embedding.weight[iteration_idx].view(1, 1, -1)
        return h + step

    def _num_loops(self, num_loops):
        # Some older full-module checkpoints were serialized before
        # ``num_blocks`` was retained on the model instance.  The learned
        # iteration table has exactly one row per configured iteration, so it
        # is the authoritative fallback for those objects.
        configured_loops = getattr(self, "num_blocks", None)
        if configured_loops is None:
            iteration_embedding = getattr(self, "iteration_embedding", None)
            if not isinstance(iteration_embedding, nn.Embedding):
                raise AttributeError(
                    "LoopedTransformerModel needs num_blocks or an iteration_embedding"
                )
            configured_loops = iteration_embedding.num_embeddings
            self.num_blocks = configured_loops

        loops = configured_loops if num_loops is None else num_loops
        if (
            not isinstance(loops, int)
            or isinstance(loops, bool)
            or not 1 <= loops <= configured_loops
        ):
            raise ValueError(
                f"num_loops must be an integer from 1 to {configured_loops}; got {loops}"
            )
        return loops

    def forward(self, x, num_loops=None, skip_iteration_idx=None):
        """Return token logits, optionally limiting or ablating loop iterations."""
        loops = self._num_loops(num_loops)
        if skip_iteration_idx is not None and not 0 <= skip_iteration_idx < loops:
            raise ValueError(f"skip_iteration_idx must be in [0, {loops - 1}]")

        h = self.embedding(x).to(dtype=torch.float32)
        h = self.pos_encoding(h)

        for iteration_idx in range(loops):
            if iteration_idx == skip_iteration_idx:
                continue
            h = self.shared_block(self._iteration_input(h, iteration_idx))

        h = self.norm(h)
        h = self.dropout(h)
        return self.fc(h)


class RefinementLoopedTransformerModel(LoopedTransformerModel):
    """Three-pass DNA refinement with differentiable prediction feedback.

    The legacy block and vocabulary are retained for warm starts. Actual
    boundary features are supplied explicitly, before stochastic inference.
    """

    def __init__(self, vocab_size, embedding_dim, num_blocks, num_heads, ffn_dim,
                 max_length, dropout_rate, dna_length=311,
                 base_token_ids=(2, 3, 4, 1), feedback_enabled=True):
        super().__init__(vocab_size, embedding_dim, num_blocks, num_heads, ffn_dim,
                         max_length, dropout_rate)
        if not 3 <= dna_length <= max_length:
            raise ValueError("DNA length must fit the output canvas.")
        if len(set(base_token_ids)) != 4 or any(not 0 < i < vocab_size for i in base_token_ids):
            raise ValueError("Supply distinct A/C/G/T vocabulary IDs, excluding PAD.")
        self.register_buffer("dna_length_value", torch.tensor(dna_length, dtype=torch.long))
        self.register_buffer("base_token_ids", torch.tensor(base_token_ids, dtype=torch.long))
        self.dna_length = dna_length
        self.base_id_order = tuple(base_token_ids)
        self.feedback_enabled = feedback_enabled
        self.dna_feedback = nn.Linear(4, embedding_dim, bias=False)
        self.coding_context = nn.Linear(22, embedding_dim, bias=False)
        nn.init.zeros_(self.dna_feedback.weight)
        nn.init.zeros_(self.coding_context.weight)
        allowed = torch.zeros(max_length, vocab_size, dtype=torch.bool)
        allowed[:dna_length, list(base_token_ids)] = True
        allowed[dna_length:, 0] = True
        self.register_buffer("allowed_output", allowed, persistent=False)

    def forward(self, x, num_loops=None, skip_iteration_idx=None, *, coding_context=None,
                return_iteration_logits=False, feedback_enabled=None):
        if x.ndim != 2 or not self.dna_length <= x.shape[1] <= self.max_length:
            raise ValueError("Input must be padded to a canvas covering the requested DNA length.")
        if coding_context is None or coding_context.shape != (x.shape[0], x.shape[1], 22):
            raise ValueError("Refinement requires coding_context [B,T,22] from actual prefixes.")
        loops = self._num_loops(num_loops)
        if skip_iteration_idx is not None and not 0 <= skip_iteration_idx < loops:
            raise ValueError("Invalid skipped iteration.")
        if loops == 1 and skip_iteration_idx == 0:
            raise ValueError("At least one refinement iteration must run.")
        use_feedback = self.feedback_enabled if feedback_enabled is None else feedback_enabled
        h = self.pos_encoding(self.embedding(x).float())
        context = self.coding_context(coding_context.to(device=h.device, dtype=h.dtype))
        prediction = h.new_zeros((*h.shape[:2], 4))
        outputs = []
        for iteration in range(loops):
            if iteration == skip_iteration_idx:
                continue
            feedback = self.dna_feedback(prediction) if use_feedback else 0
            h = self.shared_block(self._iteration_input(h, iteration) + context + feedback)
            logits = self.fc(self.dropout(self.norm(h)))
            logits = logits.masked_fill(~self.allowed_output[:x.shape[1]], -torch.inf)
            outputs.append(logits)
            # No detached/argmax feedback: later-loop losses train earlier DNA
            # proposals. Padded positions carry no nucleotide probabilities.
            nucleotide = logits[:, :self.dna_length, self.base_token_ids].softmax(-1)
            prediction = torch.nn.functional.pad(nucleotide, (0, 0, 0, x.shape[1] - self.dna_length))
        return outputs if return_iteration_logits else outputs[-1]

    @classmethod
    def from_looped(cls, model, *, dna_length=311, base_token_ids=(2, 3, 4, 1),
                    feedback_enabled=True):
        result = cls(model.vocab_size, model.embedding_dim, model.num_blocks, model.num_heads,
                     model.ffn_dim, model.max_length, model.dropout_rate, dna_length,
                     base_token_ids, feedback_enabled)
        missing, unexpected = result.load_state_dict(model.state_dict(), strict=False)
        if set(missing) != {"dna_length_value", "base_token_ids", "dna_feedback.weight", "coding_context.weight"} or unexpected:
            raise ValueError(f"Unexpected warm-start keys: {missing}, {unexpected}")
        return result.to(next(model.parameters()).device)


class LengthConditionedRefinementLoopedTransformerModel(LoopedTransformerModel):
    """Shared refinement model explicitly conditioned on a requested nucleotide length."""

    def __init__(self, vocab_size, embedding_dim, num_blocks, num_heads, ffn_dim,
                 max_length, dropout_rate, training_lengths=tuple(range(199, 313)),
                 base_token_ids=(2, 3, 4, 1), feedback_enabled=True):
        super().__init__(vocab_size, embedding_dim, num_blocks, num_heads, ffn_dim,
                         max_length, dropout_rate)
        lengths = tuple(sorted(training_lengths))
        if (not lengths or len(set(lengths)) != len(lengths)
                or any(type(n) is not int or not 199 <= n <= min(312, max_length) for n in lengths)):
            raise ValueError("Training lengths must be distinct integers from 199 through 312 and fit the canvas.")
        if len(set(base_token_ids)) != 4 or any(not 0 < n < vocab_size for n in base_token_ids):
            raise ValueError("Supply distinct nucleotide vocabulary IDs, excluding PAD.")
        self.training_lengths = lengths
        self.register_buffer("trained_lengths", torch.tensor(lengths, dtype=torch.long))
        self.register_buffer("base_token_ids", torch.tensor(base_token_ids, dtype=torch.long))
        self.base_id_order = tuple(base_token_ids)
        self.feedback_enabled = feedback_enabled
        self.dna_feedback = nn.Linear(4, embedding_dim, bias=False)
        self.coding_context = nn.Linear(22, embedding_dim, bias=False)
        self.length_embedding = nn.Embedding(114, embedding_dim)
        self.length_projection = nn.Linear(1, embedding_dim, bias=False)
        nn.init.normal_(self.length_embedding.weight, std=0.02)
        nn.init.zeros_(self.dna_feedback.weight)
        nn.init.zeros_(self.coding_context.weight)

    def _target_context(self, h, identity_target):
        if identity_target is not None:
            raise ValueError("Identity-target conditioning requires a v7 v4 checkpoint.")
        return 0

    def forward(self, x, num_loops=None, skip_iteration_idx=None, *, overlap_length,
                coding_context=None, return_iteration_logits=False, feedback_enabled=None,
                identity_target=None):
        if type(overlap_length) is not int or overlap_length not in self.training_lengths:
            raise ValueError(f"Requested length must be one of {self.training_lengths}.")
        length = overlap_length
        if x.ndim != 2 or not length <= x.shape[1] <= self.max_length:
            raise ValueError("Input canvas must cover the requested DNA length.")
        if coding_context is None or coding_context.shape != (*x.shape, 22):
            raise ValueError("Supply actual-prefix coding_context [B,T,22].")
        loops = self._num_loops(num_loops)
        if skip_iteration_idx is not None and not 0 <= skip_iteration_idx < loops:
            raise ValueError("Invalid skipped iteration.")
        if loops == 1 and skip_iteration_idx == 0:
            raise ValueError("At least one refinement iteration must run.")
        use_feedback = self.feedback_enabled if feedback_enabled is None else feedback_enabled
        h = self.pos_encoding(self.embedding(x).float())
        index = torch.tensor(length - 199, device=h.device)
        numeric = h.new_tensor([[(length - 199) / 113]])
        length_context = (self.length_embedding(index) + self.length_projection(numeric)).view(1, 1, -1)
        context = (self.coding_context(coding_context.to(h)) + length_context
                   + self._target_context(h, identity_target))
        # Construct the mask for THIS request; no mutable model-wide length state.
        allowed = torch.zeros(x.shape[1], self.vocab_size, dtype=torch.bool, device=h.device)
        allowed[:length, self.base_token_ids] = True
        allowed[length:, 0] = True
        prediction = h.new_zeros((*x.shape, 4))
        outputs = []
        for iteration in range(loops):
            if iteration == skip_iteration_idx:
                continue
            feedback = self.dna_feedback(prediction) if use_feedback else 0
            h = self.shared_block(self._iteration_input(h, iteration) + context + feedback)
            logits = self.fc(self.dropout(self.norm(h))).masked_fill(~allowed, -torch.inf)
            outputs.append(logits)
            nucleotide = logits[:, :length, self.base_token_ids].softmax(-1)
            prediction = nn.functional.pad(nucleotide, (0, 0, 0, x.shape[1] - length))
        return outputs if return_iteration_logits else outputs[-1]


class IdentityConditionedRefinementLoopedTransformerModel(LengthConditionedRefinementLoopedTransformerModel):
    """Notebook v7 v4 weights: shared length and requested identity conditioning."""

    def __init__(self, *args, training_identity_range=(0.34, 0.50), **kwargs):
        super().__init__(*args, **kwargs)
        bounds = tuple(training_identity_range)
        if (len(bounds) != 2 or not all(math.isfinite(v) for v in bounds)
                or not 0 <= bounds[0] < bounds[1] <= 1):
            raise ValueError("Invalid training identity range.")
        self.training_identity_range = bounds
        self.register_buffer("trained_identity_range", torch.tensor(bounds))
        self.target_projection = nn.Linear(1, self.embedding_dim, bias=False)
        nn.init.normal_(self.target_projection.weight, std=0.02)

    def validate_identity_target(self, value):
        target = torch.as_tensor(value)
        if target.dtype == torch.bool or target.is_complex():
            raise ValueError("Identity targets must be real numbers, not booleans.")
        lower, upper = self.training_identity_range
        if (not torch.isfinite(target).all() or (target < lower - 1e-7).any()
                or (target > upper + 1e-7).any()):
            raise ValueError(f"Identity targets must lie in the trained range {self.training_identity_range}.")

    def _target_context(self, h, identity_target):
        target = 0.34 if identity_target is None else identity_target
        self.validate_identity_target(target)
        targets = torch.as_tensor(target, device=h.device, dtype=torch.float32)
        if targets.ndim == 0:
            targets = targets.expand(h.shape[0])
        if targets.shape != (h.shape[0],):
            raise ValueError("Identity targets must be scalar or one value per example.")
        lower, upper = self.training_identity_range
        return self.target_projection(((targets - lower) / (upper - lower))[:, None])[:, None, :]


class TransformerModel(nn.Module):
    """Legacy encoder stack, also used when unpickling older model objects."""

    def __init__(self, vocab_size, embedding_dim, num_blocks, num_heads, ffn_dim,
                 max_length, dropout_rate):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.pos_encoding = SinusoidalPositionalEncoding(embedding_dim, max_length)
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(embedding_dim, num_heads, ffn_dim, dropout_rate)
            for _ in range(num_blocks)
        ])
        self.norm = nn.LayerNorm(embedding_dim, dtype=torch.float32)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(embedding_dim, vocab_size, dtype=torch.float32)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        h = self.pos_encoding(self.embedding(x).to(dtype=torch.float32))
        for block in self.transformer_blocks:
            h = block(h)
        return self.fc(self.dropout(self.norm(h)))


def load_transformer_checkpoint(model_path, map_location="cpu", config=None):
    """Load a full model or reconstruct an encoder from its saved weights.

    Notebook run_config.json supplies attention heads, dropout and sequence
    length, which cannot all be inferred from weights. Standalone state dicts
    use this module's notebook defaults, with optional explicit config overrides.
    """
    checkpoint = torch.load(model_path, map_location=map_location, weights_only=False)
    if isinstance(checkpoint, nn.Module):
        return checkpoint.to(map_location)
    if not isinstance(checkpoint, Mapping):
        raise TypeError(f"Unsupported Transformer checkpoint type: {type(checkpoint).__name__}")

    model_path = Path(model_path).resolve()
    settings = {}
    for directory in model_path.parents:
        config_path = directory / "run_config.json"
        if config_path.is_file():
            settings = json.loads(config_path.read_text())
            ancestor_names = {parent.name for parent in model_path.parents}
            runs = settings.get("runs", [])
            matching_runs = [run for run in runs if run.get("run_name") in ancestor_names]
            if len(matching_runs) == 1:
                settings.update(matching_runs[0])
            elif len(runs) == 1:
                settings.update(runs[0])
            break
    settings.update(config or {})

    weights = checkpoint
    saved_vocab_size, saved_embedding_dim = weights["embedding.weight"].shape
    if "iteration_embedding.weight" in weights:
        if "length_embedding.weight" in weights:
            model_class = (IdentityConditionedRefinementLoopedTransformerModel
                           if "target_projection.weight" in weights
                           else LengthConditionedRefinementLoopedTransformerModel)
        else:
            model_class = (RefinementLoopedTransformerModel if "dna_feedback.weight" in weights
                           else LoopedTransformerModel)
        saved_num_blocks = weights["iteration_embedding.weight"].shape[0]
        block_prefix = "shared_block"
    elif "transformer_blocks.0.ffn.0.weight" in weights:
        model_class = TransformerModel
        saved_num_blocks = len({
            key.split(".")[1] for key in weights if key.startswith("transformer_blocks.")
        })
        block_prefix = "transformer_blocks.0"
    else:
        raise ValueError("Checkpoint has no recognized Transformer block weights")

    saved_pe = weights.get("pos_encoding.pe")
    extra = {}
    if issubclass(model_class, LengthConditionedRefinementLoopedTransformerModel):
        trained_lengths = tuple(weights["trained_lengths"].tolist())
        if ("lengths_to_train" in settings
                and tuple(settings["lengths_to_train"]) != trained_lengths):
            raise ValueError("Checkpoint weights and metadata disagree about training lengths.")
        extra = {"training_lengths": trained_lengths,
                 "base_token_ids": weights["base_token_ids"].tolist(),
                 "feedback_enabled": settings.get("feedback_enabled", True)}
        if model_class is IdentityConditionedRefinementLoopedTransformerModel:
            saved_range = weights["trained_identity_range"]
            bounds = settings.get("training_identity_range", settings.get("training_settings", {}).get(
                "training_identity_range", saved_range.tolist()))
            if not torch.equal(saved_range.cpu(), torch.tensor(bounds, dtype=saved_range.dtype)):
                raise ValueError("Checkpoint weights and metadata disagree about training identity range.")
            extra["training_identity_range"] = bounds
    elif model_class is RefinementLoopedTransformerModel:
        extra = {"dna_length": int(weights["dna_length_value"]),
                 "base_token_ids": weights["base_token_ids"].tolist(),
                 "feedback_enabled": settings.get("feedback_enabled", True)}
    model = model_class(
        vocab_size=saved_vocab_size,
        embedding_dim=saved_embedding_dim,
        num_blocks=saved_num_blocks,
        num_heads=settings.get("num_heads", num_heads),
        ffn_dim=weights[f"{block_prefix}.ffn.0.weight"].shape[0],
        max_length=settings.get("max_length", saved_pe.shape[1] if saved_pe is not None else max_length),
        dropout_rate=settings.get("dropout_rate", dropout_rate),
        **extra,
    )
    # Legacy state dicts sometimes persist the deterministic position table.
    if saved_pe is not None:
        model.pos_encoding.register_buffer("pe", saved_pe, persistent=True)
    model.load_state_dict(weights, strict=True)
    return model.to(map_location)


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
