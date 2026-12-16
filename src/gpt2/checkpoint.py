"""Saving and loading models.

    model.pt            our own training runs, full precision
    model.safetensors   for sharing: half the size, see `export_model`
"""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .config import GPTConfig
from .model import GPTModel


def save_checkpoint(path: str | Path, model: GPTModel, **extra) -> None:
    """Store the weights together with the config needed to rebuild the model."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write elsewhere, then rename: a crash while saving cannot destroy the previous file
    partial = path.with_name(path.name + ".part")
    torch.save({"config": model.cfg.to_dict(), "model": model.state_dict(), **extra}, partial)
    partial.replace(path)


def export_model(checkpoint: str | Path, path: str | Path) -> None:
    """Convert a checkpoint into a small file that is safe to share.

    16 instead of 32 bits per number halves the download and does not change the answers
    noticeably. Unlike a .pt file, a .safetensors file can only hold numbers and text.
    """
    saved = read_checkpoint(checkpoint)
    weights = {name: w.half().contiguous() for name, w in saved.pop("model").items()}
    if saved["config"]["tie_weights"]:
        del weights["out_head.weight"]  # the same numbers as tok_emb.weight
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_file(weights, path, metadata={name: json.dumps(value) for name, value in saved.items()})


def _read_exported(path: str | Path, device) -> dict:
    with safe_open(path, framework="pt", device=str(device)) as f:
        saved = {name: json.loads(value) for name, value in f.metadata().items()}
        # CPUs compute much faster with 32 bits
        weights = {name: f.get_tensor(name).float() for name in f.keys()}
    if saved["config"]["tie_weights"]:
        weights["out_head.weight"] = weights["tok_emb.weight"]
    return {**saved, "model": weights}


def read_checkpoint(path: str | Path, device="cpu") -> dict:
    if Path(path).suffix == ".safetensors":
        return _read_exported(path, device)
    # weights_only=True refuses files that try to run code while being loaded
    # mmap reads each tensor from the file when it is first used, instead of all at once
    on_cpu = torch.device(device).type == "cpu"
    return torch.load(path, map_location=device, weights_only=True, mmap=on_cpu)


def load_model(path: str | Path, device="cpu") -> GPTModel:
    """Rebuild a saved model, ready for generating text."""
    return build_model(read_checkpoint(path), device)


def build_model(saved: dict, device="cpu") -> GPTModel:
    # "meta" builds the layers without weights: every one of them is replaced anyway
    with torch.device("meta"):
        model = GPTModel(GPTConfig(**saved["config"]))
    model.load_state_dict(saved["model"], assign=True)
    if model.cfg.tie_weights:
        model.out_head.weight = model.tok_emb.weight  # assign=True separated the tied pair
    return model.to(device).eval()


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
