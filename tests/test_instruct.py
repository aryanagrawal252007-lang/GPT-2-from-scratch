"""Step 9: LoRA and instruction fine-tuning."""

import json

import pytest
import torch

from gpt2 import finetune_instruct as ft
from gpt2 import instruct, memory
from gpt2.config import GPTConfig
from gpt2.lora import LoRALinear, add_lora, merge_lora
from gpt2.model import GPTModel, count_parameters
from gpt2.tokenizers import END_OF_TEXT_ID, get_tokenizer
from gpt2.training import TrainConfig, next_token_loss, train

ENTRY = {"instruction": "Name a colour.", "input": "", "output": "Blue."}


def tiny_gpt(*_):
    torch.manual_seed(0)
    cfg = GPTConfig(context_length=96, emb_dim=32, n_heads=4, n_layers=2, qkv_bias=True, tie_weights=True)
    return GPTModel(cfg.no_dropout())


def random_batch():
    ids = torch.randint(0, 999, (4, 13))
    return ids[:, :-1], ids[:, 1:]


def test_lora_changes_nothing_at_first():
    model = tiny_gpt()
    x, _ = random_batch()
    before = model(x)
    torch.testing.assert_close(add_lora(model, rank=4)(x), before)


def test_only_lora_is_trained_and_merging_keeps_the_result():
    model = add_lora(tiny_gpt(), rank=4, alpha=8)
    frozen = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
    assert {n.split(".")[-1] for n, p in model.named_parameters() if p.requires_grad} == {"A", "B"}
    loader = [random_batch()]
    train(model, loader, loader, TrainConfig(epochs=5, peak_lr=1e-2), log=lambda *_: None)
    assert all(torch.equal(p, frozen[n]) for n, p in model.named_parameters() if n in frozen)

    x, _ = random_batch()
    trained = model(x)
    assert not torch.allclose(trained, tiny_gpt()(x), atol=1e-3)
    merge_lora(model)
    assert not any(isinstance(m, LoRALinear) for m in model.modules())
    assert model.state_dict().keys() == tiny_gpt().state_dict().keys()
    torch.testing.assert_close(model(x), trained, atol=1e-4, rtol=1e-4)


def test_lora_is_small():
    with torch.device("meta"):
        model = GPTModel(GPTConfig(tie_weights=True, qkv_bias=True))
        add_lora(model, rank=16)
    assert count_parameters(model, trainable_only=True) < 0.03 * count_parameters(model)


def test_prompt_format():
    prompt = instruct.format_prompt("Fix it.", "teh")
    assert prompt.endswith("### Instruction:\nFix it.\n\n### Input:\nteh\n\n### Response:\n")
    assert "### Input" not in instruct.format_prompt("Fix it.")


def test_targets_contain_only_the_answer():
    tok = get_tokenizer()
    inputs, targets = ft.encode_entry(ENTRY, tok, 1024)
    assert len(inputs) == len(targets)
    prompt = tok.encode(instruct.format_prompt(ENTRY["instruction"]))
    assert inputs[: len(prompt)] == prompt  # exactly what the model sees when answering
    learned = [(i, t) for i, t in enumerate(targets) if t != ft.IGNORE]
    assert [t for _, t in learned] == tok.encode("Blue.") + [END_OF_TEXT_ID]
    assert learned[0][0] == len(prompt) - 1  # the end of the prompt predicts the first word


def test_padding_does_not_change_the_loss():
    model, tok = tiny_gpt().eval(), get_tokenizer()
    short = ft.encode_entry(ENTRY, tok, 96)
    x, y = ft.collate([short, ([1] * 90, [ft.IGNORE] * 90)])
    torch.testing.assert_close(next_token_loss(model, x, y), next_token_loss(model, *ft.collate([short])))


def test_data_is_deduplicated_and_split_without_overlap(tmp_path):
    entries = [{"instruction": f"q{i}", "input": "", "output": f"a{i}"} for i in range(100)]
    (tmp_path / "d.json").write_text(json.dumps(entries + entries[:30]))
    data = ft.split_entries(ft.read_instructions(tmp_path / "d.json"))
    questions = [e["instruction"] for part in data.values() for e in part]
    assert len(questions) == len(set(questions)) == 100
    assert [len(p) for p in data.values()] == [85, 5, 10]


def test_finetune_and_ask_commands(tmp_path, monkeypatch, capsys):
    """Train, merge, save, load, ask: with a tiny model that learns one fixed answer."""

    def confident_gpt(*_):
        # LoRA cannot change the output layer. With tiny random weights there, no answer
        # could ever get a high probability, so scale them up.
        model = tiny_gpt()
        model.tok_emb.weight.data *= 50
        return model

    monkeypatch.setattr(ft, "load_gpt2", confident_gpt)
    entries = [{"instruction": f"Say it {i}.", "input": "", "output": "Yes indeed."} for i in range(60)]
    (tmp_path / "d.json").write_text(json.dumps(entries))
    out = tmp_path / "run"
    args = ["--data", str(tmp_path / "d.json"), "--out", str(out), "--lr", "3e-2", "--epochs", "15", "--ignore-memory"]
    ft.main(args)
    responses = json.loads((out / "test-responses.json").read_text())
    assert {r["model_response"] for r in responses} == {"Yes indeed."}
    with pytest.raises(SystemExit, match="already exists"):
        ft.main(args)
    capsys.readouterr()
    instruct.main([str(out / "model.pt"), "Say it 3."])
    assert capsys.readouterr().out.strip() == "Yes indeed."


def test_refuses_to_start_without_enough_memory(tmp_path, monkeypatch):
    (tmp_path / "meminfo").write_text("MemTotal: 16000000 kB\nMemAvailable: 3000000 kB\n")
    assert memory.available_gb(tmp_path / "meminfo") == 3.0
    assert memory.available_gb(tmp_path / "missing") is None
    monkeypatch.setattr(memory, "available_gb", lambda: 3.0)
    memory.require_memory(2.0)
    with pytest.raises(SystemExit, match="Not enough free memory"):
        memory.require_memory(2.6)
    if not torch.cuda.is_available() and not torch.backends.mps.is_available():
        with pytest.raises(SystemExit, match="Not enough free memory"):
            ft.main(["--out", str(tmp_path / "never")])
