"""Step 7: loading OpenAI's GPT-2 weights."""

import pytest
import torch
from safetensors.torch import save_file

from gpt2.checkpoint import save_checkpoint
from gpt2.config import SIZES, GPTConfig
from gpt2.generate import generate_text
from gpt2.model import GPTModel
from gpt2.pretrained import MODELS_DIR, WEIGHTS, load_any, load_gpt2, load_weights_file
from gpt2.tokenizers import get_tokenizer

CFG = GPTConfig(vocab_size=31, context_length=8, emb_dim=12, n_heads=3, n_layers=2,
                qkv_bias=True, tie_weights=True).no_dropout()


def openai_style_tensors(cfg=CFG):
    """Random tensors with the names and shapes found in the real files."""
    e = cfg.emb_dim
    shapes = {"wte.weight": (cfg.vocab_size, e), "wpe.weight": (cfg.context_length, e),
              "ln_f.weight": (e,), "ln_f.bias": (e,)}
    for i in range(cfg.n_layers):
        shapes |= {
            f"h.{i}.attn.c_attn.weight": (e, 3 * e), f"h.{i}.attn.c_attn.bias": (3 * e,),
            f"h.{i}.attn.c_proj.weight": (e, e), f"h.{i}.attn.c_proj.bias": (e,),
            f"h.{i}.mlp.c_fc.weight": (e, 4 * e), f"h.{i}.mlp.c_fc.bias": (4 * e,),
            f"h.{i}.mlp.c_proj.weight": (4 * e, e), f"h.{i}.mlp.c_proj.bias": (e,),
            f"h.{i}.ln_1.weight": (e,), f"h.{i}.ln_1.bias": (e,),
            f"h.{i}.ln_2.weight": (e,), f"h.{i}.ln_2.bias": (e,),
            f"h.{i}.attn.bias": (1, 1, 8, 8),  # a mask, not a weight: must be ignored
        }
    torch.manual_seed(0)
    return {name: torch.randn(shape) for name, shape in shapes.items()}


def test_every_weight_lands_in_the_right_place(tmp_path):
    theirs = openai_style_tensors()
    save_file(theirs, tmp_path / "w.safetensors")
    model = load_weights_file(tmp_path / "w.safetensors", CFG)
    x = torch.randn(5, 12)
    block = model.trf_blocks[1]
    query, key, value = (x @ theirs["h.1.attn.c_attn.weight"] + theirs["h.1.attn.c_attn.bias"]).chunk(3, -1)
    torch.testing.assert_close(block.att.W_query(x), query)
    torch.testing.assert_close(block.att.W_key(x), key)
    torch.testing.assert_close(block.att.W_value(x), value)
    for ours, name in ((block.att.out_proj, "attn.c_proj"), (block.ff.layers[0], "mlp.c_fc")):
        torch.testing.assert_close(ours(x), x @ theirs[f"h.1.{name}.weight"] + theirs[f"h.1.{name}.bias"])
    assert torch.equal(block.norm1.scale, theirs["h.1.ln_1.weight"])
    assert torch.equal(block.norm2.shift, theirs["h.1.ln_2.bias"])


def test_loaded_model_can_be_trained_with_tied_weights(tmp_path):
    save_file(openai_style_tensors(), tmp_path / "w.safetensors")
    model = load_weights_file(tmp_path / "w.safetensors", CFG)
    assert model.out_head.weight is model.tok_emb.weight
    model(torch.randint(0, 31, (1, 8))).sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_wrong_files_are_rejected(tmp_path):
    tensors = openai_style_tensors()
    tensors["h.0.ln_1.weight"] = torch.ones(5)
    save_file(tensors, tmp_path / "shape.safetensors")
    with pytest.raises(RuntimeError, match="size mismatch"):
        load_weights_file(tmp_path / "shape.safetensors", CFG)
    with pytest.raises(FileNotFoundError, match="neither a file"):
        load_any("gpt2-smal")


def test_own_models_are_found_by_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="gpt2.finetune_instruct"):
        load_any("assistant")  # says how to create it
    saved = GPTModel(CFG)
    save_checkpoint("runs/assistant/model.pt", saved)
    loaded = load_any("assistant")
    assert torch.equal(loaded.tok_emb.weight, saved.tok_emb.weight)
    assert loaded.out_head.weight is loaded.tok_emb.weight  # still shared after loading


def test_every_openai_size_has_weights():
    assert set(WEIGHTS) == set(SIZES) - {"tiny"}


@pytest.mark.skipif(not (MODELS_DIR / "gpt2-small.safetensors").exists(),
                    reason="needs the 0.5 GB GPT-2 download")
def test_real_weights_write_the_sentence_from_the_book():
    text = generate_text(load_gpt2("gpt2-small"), get_tokenizer(), "Every effort moves you", 15)
    assert text == " forward.\n\nThe first step is to understand the importance of your work"
