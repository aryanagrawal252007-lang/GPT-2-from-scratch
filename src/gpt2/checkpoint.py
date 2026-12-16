"""Saving, finding and loading models."""

from pathlib import Path

import torch

from .config import GPTConfig
from .model import GPTModel

# Where our training commands save their models: name -> (file, command that creates it)
TRAINED = {
    "assistant": (Path("runs/assistant/model.pt"), "gpt2.finetune_instruct"),
    "spam": (Path("runs/spam/model.pt"), "gpt2.finetune_spam"),
}


def save_checkpoint(path: str | Path, model: GPTModel, **extra) -> None:
    """Store the weights together with the config needed to rebuild the model."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write elsewhere, then rename: a crash while saving cannot destroy the previous file
    partial = path.with_name(path.name + ".part")
    torch.save({"config": model.cfg.to_dict(), "model": model.state_dict(), **extra}, partial)
    partial.replace(path)


def find_checkpoint(name_or_path: str) -> Path:
    """The file of a model you trained, given by name ("assistant", "spam") or path."""
    path, command = TRAINED.get(name_or_path, (Path(name_or_path), None))
    if path.is_file():
        return path
    if command:
        raise FileNotFoundError(f"The {name_or_path} model has not been trained on this computer "
                                f"yet. Train it with: uv run python -m {command}")
    raise FileNotFoundError(f"{name_or_path!r} is neither a file nor one of {', '.join(TRAINED)}")


def read_checkpoint(path: str | Path, device="cpu") -> dict:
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
