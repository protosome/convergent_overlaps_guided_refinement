"""Bounded CLI diagnostics using the optimizer's actual candidate generator."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

import pandas as pd
import torch


def prepare_protein(sequence):
    sequence = "".join(str(sequence).split()).upper().removesuffix("*")
    if set(sequence) - set("ACDEFGHIKLMNPQRSTVWY"):
        raise ValueError("Prediction inputs must contain standard amino acids and an optional terminal '*'.")
    if len(sequence) < 103:
        raise ValueError("Each prediction input needs at least 103 amino acids.")
    return "M" + sequence[-104:][1:] + "*"


def prepare_prediction_row(row):
    proteins = [prepare_protein(row.get(name, "")) for name in ("aa_seq_1", "aa_seq_2")]
    for name in ("aa_seq_1_brackets", "aa_seq_2_brackets"):
        annotation = row.get(name, "")
        if isinstance(annotation, str) and ("[" in annotation or "]" in annotation):
            raise ValueError("--predict-only does not apply bracket constraints; use a plain-pair table or the full optimizer.")
    return proteins


def validate_prediction_settings(max_attempts, orientation, identity_threshold, blosum_threshold):
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("Prediction attempts must be a positive integer.")
    if orientation not in ("forward", "swapped", "both"):
        raise ValueError("Prediction orientation must be forward, swapped, or both.")
    if not math.isfinite(identity_threshold) or not 0 <= identity_threshold <= 1 or not math.isfinite(blosum_threshold):
        raise ValueError("Use a finite identity threshold in [0, 1] and a finite BLOSUM threshold.")


def fixed_coding_prefixes(proteins, length):
    """The prediction notebook's first sorted synonymous codon convention."""
    from . import notebook_core as core

    choices = {}
    for codon, aa in sorted(core._CODON_TO_AA.items()):
        choices.setdefault(aa, codon)
    prefixes = []
    for protein in proteins:
        size = 3 * len(protein) - length
        if size < 0:
            raise ValueError("Selected overlap exceeds the processed coding sequence.")
        prefixes.append("".join(choices[aa] for aa in protein)[:size])
    return prefixes


def aligned_raw_dna(logits, length, base_ids):
    """Keep the exact DNA/PAD layout; never remove internal padding."""
    if logits.ndim == 2:
        logits = logits.unsqueeze(0)
    inverse = {index: base for base, index in base_ids.items()}
    result = []
    invalid = (torch.isnan(logits) | torch.isposinf(logits)).any(dim=(1, 2)).cpu().tolist()
    for row, bad in zip(logits.argmax(-1).cpu().tolist(), invalid):
        valid = not bad and all(index in inverse for index in row[:length]) and all(index == 0 for index in row[length:])
        result.append("".join(inverse[index] for index in row[:length]) if valid else "")
    return result


def sequence_diagnostics(dna, proteins, prefixes, length, alignment_thresholds, blosum_thresholds):
    from . import notebook_core as core

    affected = math.ceil(length / 3)
    overlaps = [dna.translate(core._DNA_COMPLEMENT)[::-1], dna]
    rows = []
    for slot, (protein, prefix, overlap) in enumerate(zip(proteins, prefixes, overlaps)):
        coding = prefix + overlap if dna else ""
        translated = core._translate_dna_fast(coding) if dna else ""
        if translated and len(translated) != len(protein):
            raise ValueError("Prediction translation changed the processed protein length.")
        identity, blosum = None, None
        if dna:
            count, score, _ = core._sequence_scores_fast(protein[-affected:], translated[-affected:])
            identity, blosum = count / affected, score / affected
        valid = translated.endswith("*") and translated.count("*") == 1
        rows.append(dict(
            slot=slot, strand="reverse_complement" if slot == 0 else "direct",
            expected_aa=protein, predicted_aa=translated, prefix_dna=prefix,
            overlap_dna=overlap, coding_dna=coding, overlap_nt=len(dna),
            internal_stop_count=translated[:-1].count("*") if dna else None,
            terminal_stop=translated.endswith("*"), passes_stop_rule=valid,
            overlap_identity=identity, overlap_blosum62=blosum,
            passes_quality=bool(valid and identity >= alignment_thresholds[slot]
                                and round(blosum, 2) >= blosum_thresholds[slot]),
        ))
    return rows


def pair_metrics(rows):
    return {
        "valid": all(row["passes_stop_rule"] for row in rows),
        "accepted": all(row["passes_quality"] for row in rows),
        "internal_stops": sum(row["internal_stop_count"] or 0 for row in rows),
        **{f"identity_{i}": row["overlap_identity"] for i, row in enumerate(rows)},
        **{f"blosum_{i}": row["overlap_blosum62"] for i, row in enumerate(rows)},
    }


def prediction_audit(logits, iterations, proteins, prefixes, length, base_ids, selected_dna,
                     alignment_thresholds, blosum_thresholds, stage, *, accepted):
    from .constrained_decode import decode_dna

    logits = logits.detach().float().cpu()
    raw_dna = aligned_raw_dna(logits, length, base_ids)[0]
    # Even a raw-selection trial reports the decoder comparison explicitly.
    constrained_dna = (selected_dna if stage == "constrained" else
                       decode_dna(logits, [prefixes], length=length, base_ids=base_ids,
                                  backend="torch").strings()[0])
    sequences, loop_rows = [], []
    for name, dna in (("raw", raw_dna), ("constrained", constrained_dna)):
        sequences.extend({"stage": name, **row} for row in sequence_diagnostics(
            dna, proteins, prefixes, length, alignment_thresholds, blosum_thresholds))
    for index, output in enumerate(iterations, 1):
        dna = aligned_raw_dna(output, length, base_ids)[0]
        rows = sequence_diagnostics(dna, proteins, prefixes, length,
                                    alignment_thresholds, blosum_thresholds)
        loop_rows.append({"iteration": index, "dna": dna, **pair_metrics(rows)})
    return dict(logits=logits, raw_dna=raw_dna, constrained_dna=constrained_dna,
                sequences=sequences, loops=loop_rows, selected_stage=stage, accepted=accepted)


def _selected_tables(event, base_ids):
    from . import notebook_core as core

    sequences = pd.DataFrame(event["sequences"])
    residues = []
    for slot in (0, 1):
        raw = sequences[(sequences.slot == slot) & (sequences.stage == "raw")].iloc[0]
        decoded = sequences[(sequences.slot == slot) & (sequences.stage == "constrained")].iloc[0]
        selected = raw if event["selected_stage"] == "raw" else decoded
        for pos, aa in enumerate(raw.expected_aa):
            start = 3 * pos
            prefix_length = len(raw.prefix_dna)
            residues.append(dict(
                sequence=int(raw.sequence), aa_position=pos + 1, expected_aa=aa,
                raw_predicted_aa=raw.predicted_aa[pos:pos + 1],
                constrained_predicted_aa=decoded.predicted_aa[pos:pos + 1],
                selected_aa=selected.predicted_aa[pos:pos + 1],
                match=aa == selected.predicted_aa[pos:pos + 1],
                raw_codon=raw.coding_dna[start:start + 3],
                constrained_codon=decoded.coding_dna[start:start + 3],
                source=("unchanged_prefix" if start + 3 <= prefix_length else
                        "junction" if start < prefix_length else "model_overlap"),
            ))
    logits = event["logits"]
    probs = logits.softmax(-1)
    tokens, edits = [], []
    selected_dna = event["raw_dna"] if event["selected_stage"] == "raw" else event["constrained_dna"]
    for pos, index in enumerate(logits.argmax(-1).tolist()):
        raw = event["raw_dna"][pos:pos + 1]
        decoded = event["constrained_dna"][pos:pos + 1]
        token = dict(output_position=pos + 1, raw_class=index, raw_base=raw,
                     constrained_base=decoded, selected_base=selected_dna[pos:pos + 1],
                     raw_probability=float(probs[pos, index]))
        for cls in range(logits.shape[-1]):
            label = "PAD" if cls == 0 else core.overlap_tokenizer.index_word.get(cls, "UNUSED")
            token[f"logit_{cls}_{label}"] = float(logits[pos, cls])
            token[f"prob_{cls}_{label}"] = float(probs[pos, cls])
        tokens.append(token)
        if raw and decoded and raw != decoded:
            edits.append(dict(output_position=pos + 1, raw_base=raw, constrained_base=decoded,
                              log_score_cost=float(logits[pos, base_ids[raw]] - logits[pos, base_ids[decoded]])))
    return {"sequences": sequences, "amino_acids": pd.DataFrame(residues),
            "tokens": pd.DataFrame(tokens), "edits": pd.DataFrame(edits, columns=[
                "output_position", "raw_base", "constrained_base", "log_score_cost"])}


def validate_prediction_models(runtime, lengths):
    """Load the same selected checkpoints used by the optimizer, before any run."""
    models = {}
    for length in lengths:
        matches = runtime["model_data"].loc[runtime["model_data"].overlap_length.eq(length)]
        if matches.empty:
            raise ValueError(f"No checkpoint configured for length {length}.")
        path = str(matches.iloc[0].model_pth_location)
        model = runtime["get_cached_overlap_model"](path)
        if not hasattr(model, "dna_feedback"):
            raise ValueError("--predict-only requires a refinement checkpoint (v5/v6 or length-aware v7).")
        runtime["_model_overlap_length"](model, length)
        expected_base_ids = tuple(int(runtime["overlap_tokenizer"].word_index[token])
                                  for token in ("b", "u", "j", "o"))
        if model.base_id_order != expected_base_ids:
            raise ValueError("Refinement checkpoint nucleotide IDs disagree with the runtime tokenizer.")
        runtime["OVERLAP_INFERENCE_CONFIG"].configure_model(model)
        models[length] = (model, path)
    return models


def run_prediction_table(runtime, pairs, lengths, output_dir, *, max_attempts=100,
                         orientation="both", identity_threshold=0.34, blosum_threshold=0.0):
    """One total attempt budget per input pair and length, alternating input order."""
    validate_prediction_settings(max_attempts, orientation, identity_threshold, blosum_threshold)
    models = validate_prediction_models(runtime, lengths)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    options = runtime["OVERLAP_INFERENCE_CONFIG"]
    base_ids = {base: int(runtime["overlap_tokenizer"].word_index[token])
                for token, base in {"b": "A", "u": "C", "j": "G", "o": "T"}.items()}
    summary = []
    errors = 0
    for length, (model, path) in models.items():
        # Several lengths may point to this same cached v7 model instance.
        model._overlap_runtime_dna_length = int(length)
        checkpoint_hash = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for row_index, row in pairs.iterrows():
            row_number = int(row_index) + 1
            folder = output_dir / f"len_{length}" / f"row_{row_number}"
            folder.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            try:
                proteins = prepare_prediction_row(row)
                orders = ["forward", "swapped"] if orientation == "both" else [orientation]
                deterministic = (options.sampling_mode == "eval" and options.prefix_mode == "fixed"
                                 and options.path_sampling == "viterbi")
                budget = min(max_attempts, len(orders)) if deterministic else max_attempts
                history, loops = [], []
                candidate = None
                # Cached optimizer models may retain the last window transform.
                model._overlap_runtime_output_transform = None
                model._overlap_runtime_hard_fixed_bases = {}
                for attempt in range(1, budget + 1):
                    current = orders[(attempt - 1) % len(orders)]
                    order = (0, 1) if current == "forward" else (1, 0)
                    text = " ".join(proteins[order[0]] + proteins[order[1]])
                    audit = []
                    candidate = runtime["find_partially_matching_sequence_batch"](
                        model, text, 1, 1, identity_threshold, identity_threshold,
                        blosum_threshold, blosum_threshold, audit=audit,
                    )[0]
                    event = audit[0]
                    for item in event["sequences"]:
                        item["sequence"] = order[item["slot"]] + 1
                    for stage in ("raw", "constrained"):
                        rows = [item for item in event["sequences"] if item["stage"] == stage]
                        history.append(dict(attempt=attempt, orientation=current, stage=stage,
                                            selected=stage == event["selected_stage"],
                                            pair_passed_search=candidate is not None,
                                            **pair_metrics(rows)))
                    loops.extend(dict(attempt=attempt, orientation=current, **item) for item in event["loops"])
                    if attempt == 1 or candidate is not None or attempt == budget or attempt % 10 == 0:
                        selected = next(item for item in history[-2:] if item["selected"])
                        print(f"[PREDICT] length={length} row={row_number} attempt={attempt}/{budget} "
                              f"order={current} raw_valid={history[-2]['valid']} "
                              f"selected_valid={selected['valid']} accepted={candidate is not None} "
                              f"identity=({selected['identity_0']}, {selected['identity_1']})")
                    if candidate is not None:
                        break
                tables = _selected_tables(event, base_ids)
                tables["attempts"] = pd.DataFrame(history)
                tables["loops"] = pd.DataFrame(loops)
                accepted = candidate.to_frame() if candidate is not None else pd.DataFrame(columns=[
                    "amino_acid_sequence", "overlap_seq", "overlap_length", "modified_sequence", "translated_sequence"])
                if not accepted.empty:
                    accepted.insert(0, "sequence", [order[0] + 1, order[1] + 1])
                    accepted.insert(0, "orientation", current)
                tables["accepted_candidates"] = accepted
                for name, table in tables.items():
                    table.to_csv(folder / f"{name}.csv", index=False)
                metadata = dict(
                    found=candidate is not None, attempts_run=attempt, max_attempts=max_attempts,
                    effective_budget=budget, selected_orientation=current,
                    selection_stage=event["selected_stage"], acceptance_rule="quality",
                    selection="first passing pair" if candidate is not None else "final rejected pair",
                    identity_threshold=identity_threshold, blosum_threshold=blosum_threshold,
                    processed_sequences=proteins, checkpoint=str(Path(path).resolve()),
                    checkpoint_sha256=checkpoint_hash, seed=runtime["RUN_SEED"],
                    inference=asdict(options), model_class=type(model).__name__,
                    trained_loops=model.num_blocks, num_loops=model._num_loops(options.num_loops),
                    feedback_enabled=model.feedback_enabled, dna_length=length,
                    device=str(next(model.parameters()).device),
                    prefix_dna=[item["prefix_dna"] for item in event["sequences"][:2]],
                    metric_scope="last ceil(overlap_nt/3) residues including junction and terminal stop",
                    seconds=time.perf_counter() - started,
                    skipped_stages=["window optimization", "ESM scoring", "secondary structure scoring"],
                )
                (folder / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
                selected = next(item for item in history[-2:] if item["selected"])
                summary.append(dict(length=length, row=row_number, status="accepted" if candidate is not None else "no_candidates",
                                    attempts=attempt, orientation=current, seconds=metadata["seconds"],
                                    **{key: selected[key] for key in ("valid", "identity_0", "identity_1", "blosum_0", "blosum_1")},
                                    output_dir=str(folder)))
            except Exception as exc:
                errors += 1
                print(f"[ERROR] length={length} row={row_number}: {exc}")
                (folder / "error.json").write_text(json.dumps({"error": str(exc)}, indent=2) + "\n")
                summary.append(dict(length=length, row=row_number, status="error", error=str(exc), output_dir=str(folder)))
    pd.DataFrame(summary).to_csv(output_dir / "summary.csv", index=False)
    (output_dir / "constrained_decode_stats.json").write_text(json.dumps(runtime["CONSTRAINED_DECODE_STATS"], indent=2) + "\n")
    print(f"[PREDICT] {sum(item['status'] == 'accepted' for item in summary)}/{len(summary)} pairs accepted. Results: {output_dir}")
    return errors
