from __future__ import annotations

from . import notebook_core as core
from pathlib import Path
import json

load_model = core.load_model
run_inference_for_models = core.run_inference_for_models


def configure_model_checkpoints(root_dir, checkpoints=None):
    """Override selected lengths without changing optimizer model selection."""
    root_dir = Path(root_dir).resolve()
    resolved = {}
    for length, value in (checkpoints or {}).items():
        if not isinstance(length, int) or isinstance(length, bool) or length < 1:
            raise ValueError("Checkpoint overrides must use positive integer overlap lengths.")
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = root_dir / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Overlap checkpoint does not exist: {path}")
        for parent in path.parents:
            config_path = parent / "run_config.json"
            if config_path.is_file():
                trained_lengths = json.loads(config_path.read_text()).get("lengths_to_train", [])
                if trained_lengths and length not in trained_lengths:
                    raise ValueError(f"Checkpoint run was trained for {trained_lengths}, not length {length}.")
                break
        for filename, expected in (("concat_tokenizer.pkl", core.concat_tokenizer),
                                   ("overlap_tokenizer.pkl", core.overlap_tokenizer)):
            saved_path = next((parent / filename for parent in path.parents
                               if (parent / filename).is_file()), None)
            if saved_path is not None:
                saved = core.load_tokenizer(saved_path)
                if any(getattr(saved, attr, None) != getattr(expected, attr, None)
                       for attr in ("word_index", "index_word", "lower", "split", "num_words", "char_level")):
                    raise ValueError(f"Checkpoint {filename} does not match the runtime vocabulary: {saved_path}")
        resolved[length] = str(path)

    table = core.DEFAULT_MODEL_DATA.copy(deep=True)
    for length, path in resolved.items():
        mask = table["overlap_length"].eq(length)
        if mask.any():
            table.loc[mask, "model_pth_location"] = path
        else:
            table.loc[len(table)] = {"overlap_length": length, "model_pth_location": path}
    core.model_data = table
    return resolved


def remap_model_paths(model_data, root_dir: Path):
    """Remap Colab-trained model paths to local aa_change_models paths."""
    if "model_pth_location" not in model_data.columns:
        return model_data

    local_models_dir = Path(root_dir) / "aa_change_models"
    new_paths = []
    for p in model_data["model_pth_location"].astype(str):
        candidate = Path(p)
        if candidate.exists():
            new_paths.append(str(candidate))
            continue

        colab_prefix = "/content/convergent_overlaps_aa_change/"
        if p.startswith(colab_prefix):
            rel = p[len(colab_prefix):]
            candidate = Path(root_dir) / rel
        else:
            candidate = local_models_dir / Path(p).name
        new_paths.append(str(candidate))

    out = model_data.copy()
    out["model_pth_location"] = new_paths
    return out


__all__ = ["load_model", "run_inference_for_models", "remap_model_paths", "configure_model_checkpoints"]
