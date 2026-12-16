"""Load the GPT-2 weights that OpenAI published into our model.

Training GPT-2 took OpenAI a large cluster and 40 GB of web text. Our architecture is
identical, so we can copy the result: every one of their tensors has a place in our
model, it is only named, and sometimes shaped, differently.

    model = load_gpt2("gpt2-small")
"""

import os
from pathlib import Path

import torch
from safetensors import safe_open

from .checkpoint import TRAINED, find_checkpoint, load_model
from .config import GPTConfig, config_for
from .data import download
from .model import GPTModel

MODELS_DIR = Path(os.environ.get("GPT2_MODELS_DIR", "models"))

_URL = "https://huggingface.co/openai-community/{}/resolve/main/model.safetensors"
WEIGHTS = {  # download size
    "gpt2-small": _URL.format("gpt2"),  # 0.5 GB
    "gpt2-medium": _URL.format("gpt2-medium"),  # 1.5 GB
    "gpt2-large": _URL.format("gpt2-large"),  # 3.2 GB
    "gpt2-xl": _URL.format("gpt2-xl"),  # 6.4 GB
}

# their name -> our name, inside one transformer block
_LINEAR = {"attn.c_proj": "att.out_proj", "mlp.c_fc": "ff.layers.0", "mlp.c_proj": "ff.layers.2"}
_NORM = {"ln_1": "norm1", "ln_2": "norm2"}


def convert(get, n_layers: int) -> dict[str, torch.Tensor]:
    """Translate OpenAI's tensors to our names. `get(name)` returns one of theirs."""
    state = {
        "tok_emb.weight": get("wte.weight"),
        "pos_emb.weight": get("wpe.weight"),
        "final_norm.scale": get("ln_f.weight"),
        "final_norm.shift": get("ln_f.bias"),
    }
    # GPT-2 has no separate output layer: it reuses the token embedding
    state["out_head.weight"] = state["tok_emb.weight"]

    for i in range(n_layers):
        theirs, ours = f"h.{i}.", f"trf_blocks.{i}."
        # They store query, key and value side by side in one tensor
        weight = get(theirs + "attn.c_attn.weight").chunk(3, dim=-1)
        bias = get(theirs + "attn.c_attn.bias").chunk(3, dim=-1)
        for name, w, b in zip(("W_query", "W_key", "W_value"), weight, bias):
            state[f"{ours}att.{name}.weight"] = w.T.contiguous()
            state[f"{ours}att.{name}.bias"] = b.clone()
        # Their matrices are (in, out), nn.Linear expects (out, in): transpose
        for a, b in _LINEAR.items():
            state[f"{ours}{b}.weight"] = get(f"{theirs}{a}.weight").T.contiguous()
            state[f"{ours}{b}.bias"] = get(f"{theirs}{a}.bias")
        for a, b in _NORM.items():
            state[f"{ours}{b}.scale"] = get(f"{theirs}{a}.weight")
            state[f"{ours}{b}.shift"] = get(f"{theirs}{a}.bias")
    return state


def load_weights_file(path: str | Path, cfg: GPTConfig, device="cpu") -> GPTModel:
    """Build a model from a GPT-2 `model.safetensors` file."""
    # "meta" creates the layers without memory or random numbers, since every weight is
    # replaced anyway. That halves the RAM needed and skips a slow initialization.
    with torch.device("meta"):
        model = GPTModel(cfg)
    with safe_open(path, framework="pt", device="cpu") as f:
        # Copy each tensor: what safetensors returns can be a view into the file itself
        state = convert(lambda name: f.get_tensor(name).clone(), cfg.n_layers)
    # strict=True raises an error if any weight is missing, left over or of wrong shape
    model.load_state_dict(state, strict=True, assign=True)
    model.out_head.weight = model.tok_emb.weight  # assign=True separated the tied pair
    return model.to(device).eval()


def load_gpt2(size: str = "gpt2-small", device="cpu", dropout: float = 0.0) -> GPTModel:
    """Download OpenAI's weights on first use and return a ready model.

    Dropout only matters if you train the model further.
    """
    cfg = config_for(size, qkv_bias=True, tie_weights=True,
                     drop_emb=dropout, drop_attn=dropout, drop_shortcut=dropout)
    return load_weights_file(download(WEIGHTS[size], MODELS_DIR / f"{size}.safetensors"), cfg, device)


def load_any(name_or_path: str, device="cpu") -> GPTModel:
    """Accepts "gpt2-small" and friends, "assistant", "spam", or the path of a checkpoint."""
    if name_or_path in WEIGHTS:
        return load_gpt2(name_or_path, device)
    if name_or_path not in TRAINED and not Path(name_or_path).is_file():
        names = ", ".join([*WEIGHTS, *TRAINED])
        raise FileNotFoundError(f"{name_or_path!r} is neither a file nor one of {names}")
    return load_model(find_checkpoint(name_or_path), device)
