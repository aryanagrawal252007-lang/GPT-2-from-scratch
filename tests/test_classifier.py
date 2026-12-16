"""Step 8: classification fine-tuning."""

import zipfile

import pytest
import torch

from gpt2 import classifier as clf
from gpt2 import finetune_spam as spam
from gpt2 import spam_data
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


def test_threshold_decides_the_label():
    c = clf.TextClassifier(clf.to_classifier(tiny_gpt(), 2), spam.LABELS, threshold=0.8)
    c.scores = lambda texts: [0.1, 0.79, 0.8]
    assert [label for label, _ in c(["a", "b", "c"])] == ["not spam", "not spam", "spam"]


def test_dataset_is_deduplicated_balanced_and_without_overlap(tmp_path):
    messages = spam_data.read_messages(write_dataset(tmp_path / "d.zip"))
    assert len(messages) == 240
    data = spam_data.split_messages(messages)
    for name in ("train", "val", "test"):
        assert sum(y for _, y in data[name]) * 2 == len(data[name]) > 0
    texts = [t for part in data.values() for t, _ in part]
    assert len(texts) == len(set(texts)) == 240


def test_finetune_and_classify_commands(tmp_path, monkeypatch, capsys):
    """The whole path on a tiny model: train, save, load again, classify."""
    monkeypatch.setattr(spam, "load_gpt2", tiny_gpt)
    old = spam_data.split_messages(spam_data.read_messages(write_dataset(tmp_path / "d.zip")))
    monkeypatch.setattr(spam, "load_spam_data", lambda: old)
    args = ["--out", str(tmp_path / "run"), "--lr", "3e-3", "--epochs", "6", "--ignore-memory"]
    spam.main(args)
    assert "test: 100.0% right   missed spam 0 of 12   false alarms 0 of 12" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="already exists"):
        spam.main(args)
    clf.main([str(tmp_path / "run/model.pt"), "WIN a FREE prize now, call 5!", "see you at 900 for lunch"])
    first, second = capsys.readouterr().out.splitlines()
    assert first.split()[0] == "spam" and second.split()[0] == "not"


def test_similar_messages_are_grouped_and_never_split():
    """Template messages that differ only in names and numbers count as one."""
    def family(text, label, n=30):
        return [(text.format(i, i * 7), label) for i in range(n)]

    messages = []
    for i, topic in enumerate(["parcel waiting customs", "electricity meter disconnect", "lottery winner claim",
                               "police case arrest", "loan approved processing", "card blocked verify",
                               "recharge free months", "job abroad visa", "crypto profit guaranteed", "refund pending tax"]):
        messages += family(f"{topic} alpha{'x' * i} number {{}} code {{}}", 1)
        messages += family(f"thanks {topic[::-1]} omega{'y' * i} on {{}} ref {{}}", 0)
    assert len(spam_data.group_similar(messages)) == 20
    parts = spam_data.split_groups(messages, per_group=5)
    assert [len(p) for p in parts.values()] == [70, 10, 20]
    topics = [{text.split(" number ")[0].split(" on ")[0] for text, _ in p} for p in parts.values()]
    assert not (topics[0] & topics[1] or topics[0] & topics[2] or topics[1] & topics[2])


def test_hand_written_messages_are_valid_and_separate():
    train_set = spam_data.read_tsv(spam_data.MESSAGES / "extra-train.tsv")
    test_set = spam_data.read_tsv(spam_data.MESSAGES / "modern-test.tsv")
    words = lambda text: set(text.lower().replace(",", " ").replace(".", " ").split())
    for test_text, _ in test_set:  # no test message may have a near copy in training
        for train_text, _ in train_set:
            a, b = words(test_text), words(train_text)
            assert len(a & b) <= 0.5 * len(a | b), (test_text, train_text)
    assert {y for _, y in train_set} == {y for _, y in test_set} == {0, 1}


def test_bad_message_files_give_a_clear_error(tmp_path):
    (tmp_path / "m.tsv").write_text("spam\tfine\nhello without a label\n")
    with pytest.raises(ValueError, match="line 2"):
        spam_data.read_tsv(tmp_path / "m.tsv")
