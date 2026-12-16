"""Step 8: classification fine-tuning."""

import zipfile

import pytest
import torch

from gpt2 import classifier as clf
from gpt2 import finetune_spam as spam
from gpt2.config import GPTConfig
from gpt2.model import GPTModel
from gpt2.training import TrainConfig, train

TINY = GPTConfig(context_length=64, emb_dim=24, n_heads=3, n_layers=3, tie_weights=True).no_dropout()


def tiny_gpt(*_):
    torch.manual_seed(0)
    return GPTModel(TINY)


def write_dataset(path, n=60):
    lines = [f"ham\tsee you at {i} for lunch" for i in range(n * 3)]
    lines += [f"spam\tWIN a FREE prize now, call {i}!" for i in range(n)]
    lines += lines[:20]  # duplicates
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("SMSSpamCollection", "\n".join(lines) + "\n")
    return path


def test_only_the_top_of_the_network_is_trained():
    model = clf.to_classifier(tiny_gpt(), 2)
    before = {n: p.clone() for n, p in model.named_parameters()}
    loader = [(torch.randint(0, 999, (4, 9)), torch.tensor([0, 1, 0, 1]))]
    train(model, loader, loader, TrainConfig(epochs=2), loss_fn=clf.classification_loss, log=lambda *_: None)
    changed = {n.split(".")[0] + ("." + n.split(".")[1] if "blocks" in n else "")
               for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert changed == {"trf_blocks.2", "final_norm", "out_head"}


def test_padding_never_changes_the_answer():
    c = clf.TextClassifier(clf.to_classifier(tiny_gpt(), 2), spam.LABELS)
    texts = ["hi", "a much longer message that forces the others to be padded " * 2, "", "ok then"]
    together = c(texts)
    for text, (label, prob) in zip(texts, together):
        alone_label, alone_prob = c([text])[0]
        assert label == alone_label and prob == pytest.approx(alone_prob, abs=1e-5)


def test_very_long_texts_are_cut_to_the_context():
    c = clf.TextClassifier(clf.to_classifier(tiny_gpt(), 2), spam.LABELS)
    assert c(["word " * 5000])[0][0] in spam.LABELS


def test_dataset_is_deduplicated_balanced_and_without_overlap(tmp_path):
    messages = spam.read_messages(write_dataset(tmp_path / "d.zip"))
    assert len(messages) == 240
    data = spam.split_messages(messages)
    for name in ("train", "val", "test"):
        assert sum(y for _, y in data[name]) * 2 == len(data[name]) > 0
    texts = [t for part in data.values() for t, _ in part]
    assert len(texts) == len(set(texts)) == 240


def test_finetune_and_classify_commands(tmp_path, monkeypatch, capsys):
    """The whole path on a tiny model: train, save, load again, classify."""
    monkeypatch.setattr(spam, "load_gpt2", tiny_gpt)
    monkeypatch.setattr(spam, "download", lambda *_: write_dataset(tmp_path / "d.zip"))
    args = ["--out", str(tmp_path / "run"), "--lr", "3e-3", "--epochs", "3"]
    spam.main(args)
    assert "test accuracy 100.0%" in capsys.readouterr().out.replace("  ", " ")
    with pytest.raises(SystemExit, match="already exists"):
        spam.main(args)
    clf.main([str(tmp_path / "run/model.pt"), "WIN a FREE prize now, call 5!", "see you at 900 for lunch"])
    first, second = capsys.readouterr().out.splitlines()
    assert first.split()[0] == "spam" and second.split()[0] == "not"
