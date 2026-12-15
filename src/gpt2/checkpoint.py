"""Saving and loading models """

from pathlib import Path

import torch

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


def read_checkpoint(path: str | Path, device="cpu") -> dict:
    # weights_only=True refuses files that try to run code while being loaded
    return torch.load(path, map_location=device, weights_only=True)


def load_model(path: str | Path, device="cpu") -> GPTModel:
    """Rebuild a saved model, ready for generating text."""
    saved = read_checkpoint(path, device)
    model = GPTModel(GPTConfig(**saved["config"]))
    model.load_state_dict(saved["model"])
    return model.to(device).eval()


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
