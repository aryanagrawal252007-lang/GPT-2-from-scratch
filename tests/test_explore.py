import pytest
import torch

from gpt2.bpe import BPETokenizer
from gpt2.checkpoint import save_checkpoint
from gpt2.config import GPTConfig
from gpt2.explore import PARTS, Explorer, attention_weights, main, trace
from gpt2.model import GPTModel, count_parameters

TEXT = "The weather in Paris is"


def make_model(**changes):
    torch.manual_seed(0)
    cfg = GPTConfig(**{**dict(context_length=96, emb_dim=24, n_heads=3, n_layers=2), **changes})
    return GPTModel(cfg.no_dropout()).eval()


@pytest.fixture(autouse=True)
def small_bpe(monkeypatch):
    """No download: a tokenizer that learned a few merges from one line."""
    bpe = BPETokenizer.train("the weather in Paris, the weather in Rome " * 3, 290)
    monkeypatch.setattr(BPETokenizer, "gpt2", classmethod(lambda cls: bpe))


@pytest.fixture
def checkpoint(tmp_path):
    def save(**changes):
        save_checkpoint(tmp_path / "model.pt", make_model(**changes))
        return str(tmp_path / "model.pt")

    return save


def test_shown_attention_is_what_the_model_really_uses(small_model):
    att, x = small_model.trf_blocks[0].att, torch.randn(1, 7, 24)
    weights = attention_weights(att, x)
    by_hand = (weights @ att._split_heads(att.W_value(x))).transpose(1, 2).reshape(1, 7, 24)
    torch.testing.assert_close(att.out_proj(by_hand), att(x), atol=1e-5, rtol=1e-5)


def test_trace_matches_the_model_and_leaves_no_hooks(small_model):
    ids = [5, 6, 7, 8]
    recorded = trace(small_model, ids)
    expected = small_model(torch.tensor([ids]))[0]
    torch.testing.assert_close(recorded.logits, expected)
    # reading out after the last block must give the real answer
    torch.testing.assert_close(small_model.out_head(small_model.final_norm(recorded.hidden[-1])), expected)
    assert recorded.attention.shape == (2, 3, 4, 4) and recorded.hidden.shape == (2, 4, 24)
    assert not any(b._forward_hooks or b.att._forward_pre_hooks for b in small_model.trf_blocks)


def test_merge_steps_lead_to_the_encoding():
    bpe = BPETokenizer.gpt2()
    steps = list(bpe.merge_steps(" weather"))
    assert len(steps[0]) == 8 and steps[-1] == bpe.encode(" weather")
    assert all(len(a) > len(b) and bpe.decode(b) == " weather" for a, b in zip(steps, steps[1:]))


def test_every_part_is_shown(checkpoint, capsys):
    main([TEXT, "--model", checkpoint()])
    out = capsys.readouterr().out
    assert all(title in out for title in PARTS.values())
    assert f"{count_parameters(make_model()):,}" in out


@pytest.mark.parametrize("tied", [True, False])
def test_listed_parameters_add_up(tied, capsys):
    Explorer(make_model(tie_weights=tied), TEXT).layers()
    rows = [line for line in capsys.readouterr().out.splitlines() if line.startswith("  ")]
    numbers = {row[2:56].rstrip(): int(row[56:68].replace(",", "")) for row in rows[1:11]}
    total = numbers.pop("total")
    inside = {name: n for name, n in numbers.items() if name.startswith(" ")}
    assert sum(numbers.values()) - sum(inside.values()) == total
    (block,) = (n for name, n in numbers.items() if "transformer block" in name)
    layer_norm = 2 * 2 * 24  # the second one has the same name, so the dict kept only one
    assert sum(inside.values()) + layer_norm == block


def test_only_the_requested_part(checkpoint, capsys):
    main([TEXT, "--model", checkpoint(), "--part", "attention", "--layer", "2", "--head", "3"])
    out = capsys.readouterr().out
    assert "Block 2, head 3." in out and PARTS["tokens"] not in out


@pytest.mark.parametrize("text", ["Hi", "नमस्ते 🙂", "word " * 30, "antidisestablishmentarianism", " ", "\n"])
def test_unusual_texts(checkpoint, capsys, text):
    main([text, "--model", checkpoint(n_layers=1)])
    assert PARTS["answer"] in capsys.readouterr().out


def test_classifier_has_no_next_token(checkpoint, capsys):
    main([TEXT, "--model", checkpoint(num_classes=2)])
    out = capsys.readouterr().out
    assert PARTS["layers"] in out and PARTS["answer"] not in out


def test_works_offline(checkpoint, capsys, monkeypatch):
    def fail(cls):
        raise OSError("no connection")

    monkeypatch.setattr(BPETokenizer, "gpt2", classmethod(fail))
    main([TEXT, "--model", checkpoint(), "--part", "tokens"])
    assert "became 5 tokens" in capsys.readouterr().out


@pytest.mark.parametrize("options", [[""], ["word " * 80], [TEXT, "--layer", "3"], [TEXT, "--head", "0"]])
def test_bad_input_is_explained(checkpoint, options):
    with pytest.raises(SystemExit, match="tokens|between"):
        main([*options, "--model", checkpoint()])


def test_unknown_model():
    with pytest.raises(SystemExit, match="neither a file"):
        main([TEXT, "--model", "no/such/model.pt"])
