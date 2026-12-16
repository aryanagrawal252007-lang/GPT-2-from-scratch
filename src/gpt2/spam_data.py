"""Training and test messages for the spam filter.

The SMS Spam Collection is real but old: it contains no OTP, KYC, UPI or lottery messages at
all. A filter trained only on it misses current scams and flags genuine bank messages. So we
add two sources:

- a public set of modern Indian messages. They were generated from templates, so many are
  near copies of each other. Similar messages are grouped, and only a few per group are used.
- short hand-written messages in messages/extra-train.tsv. Add your own there.

messages/modern-test.tsv is never used for training. It shows how the filter does on messages
that come from neither dataset.
"""

import csv
import random
import re
import zipfile
from pathlib import Path

from .data import DATA_DIR, SMS_SPAM_URL, download

LABELS = ["not spam", "spam"]
Example = tuple[str, int]  # message, index into LABELS

# Pinned to one version. No licence is stated, so it is downloaded and never redistributed:
# ask the author before building a commercial product on it.
MODERN_URL = (
    "https://huggingface.co/datasets/Shade63/scam-classification-multiclass/resolve/"
    "048a5e00093e37c5935575a171f2a23bc0e9377c/sentinel_dataset_multiclass.csv"
)
MESSAGES = Path(__file__).parent / "messages"
# The hand-written messages are few but varied, so each is shown several times per epoch
EXTRA_COPIES = 4


def read_messages(zip_path: Path) -> list[Example]:
    """Each line is "ham<TAB>message" or "spam<TAB>message". Repeated messages are dropped:
    a copy in both the training and the test set would let the model pass by memory."""
    with zipfile.ZipFile(zip_path) as z:
        lines = z.read("SMSSpamCollection").decode("utf-8").split("\n")
    messages = {}
    for line in lines:
        if line:
            kind, text = line.split("\t", 1)
            messages[text.strip()] = int(kind == "spam")
    return list(messages.items())


def split_messages(messages: list[Example], seed: int = 123) -> dict[str, list[Example]]:
    """70% train, 10% validation, 20% test, each half spam and half normal.

    There are seven times as many normal messages. Trained on all of them, a model could
    reach 88% by always answering "not spam". The surplus goes into "unused_normal", which
    gives a large extra test for false alarms.
    """
    messages = list(messages)
    random.Random(seed).shuffle(messages)
    spam = [m for m in messages if m[1] == 1]
    normal = [m for m in messages if m[1] == 0]
    a, b = int(len(spam) * 0.7), int(len(spam) * 0.8)
    return {
        "train": spam[:a] + normal[:a],
        "val": spam[a:b] + normal[a:b],
        "test": spam[b:] + normal[b : len(spam)],
        "unused_normal": normal[len(spam) :],
    }


def read_csv(path: Path) -> list[Example]:
    with open(path, encoding="utf-8", newline="") as f:
        return [(row["text"].strip(), int(row["label"])) for row in csv.DictReader(f)]


def read_tsv(path: Path) -> list[Example]:
    """Our own files: "spam<TAB>message" or "normal<TAB>message" on every line."""
    examples = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            kind, _, text = line.partition("\t")
            if kind not in ("spam", "normal") or not text.strip():
                raise ValueError(f"{path}, line {number}: expected spam or normal, a tab, then a message")
            examples.append((text.strip(), int(kind == "spam")))
    return examples


def group_similar(messages: list[Example], threshold: float = 0.4) -> list[list[Example]]:
    """Put messages that share many words into one group. Numbers, dates and links are
    ignored, since they are what a template fills in differently each time."""
    groups: list[tuple[frozenset, list[Example]]] = []
    by_words: dict[frozenset, list[Example]] = {}
    for text, label in messages:
        words = frozenset(re.findall(r"[a-z']+", re.sub(r"\S*[\d/@]\S*|\S+\.\w\S*", " ", text.lower())))
        if words not in by_words:
            for other, members in groups:
                if len(words & other) >= threshold * len(words | other):
                    by_words[words] = members
                    break
            else:
                by_words[words] = []
                groups.append((words, by_words[words]))
        by_words[words].append((text, label))
    return [members for _, members in groups]


def split_groups(messages: list[Example], per_group: int = 8, seed: int = 123) -> dict[str, list[Example]]:
    """Split like split_messages, but by whole groups, so the test holds no message that is
    a variation of a training message. At most `per_group` messages are kept of each."""
    rng = random.Random(seed)
    messages = list(messages)
    rng.shuffle(messages)
    groups = group_similar(messages)
    parts: dict[str, list[Example]] = {"train": [], "val": [], "test": []}
    for label in (0, 1):
        # A group is filed under the label of its first message, but every message keeps its own
        chosen = [g[:per_group] for g in groups if g[0][1] == label]
        a, b = int(len(chosen) * 0.7), int(len(chosen) * 0.8)
        for name, part in zip(parts, (chosen[:a], chosen[a:b], chosen[b:])):
            parts[name] += [m for g in part for m in g]
    return parts


def load_spam_data() -> dict[str, list[Example]]:
    old = split_messages(read_messages(download(SMS_SPAM_URL, DATA_DIR / "sms-spam.zip")))
    modern = split_groups(read_csv(download(MODERN_URL, DATA_DIR / "modern-scams.csv")))
    return {
        "train": old["train"] + modern["train"] + EXTRA_COPIES * read_tsv(MESSAGES / "extra-train.tsv"),
        "val": old["val"] + modern["val"],
        "old SMS test": old["test"],
        "modern test": modern["test"],
        "hand-written test": read_tsv(MESSAGES / "modern-test.tsv"),
        "other old normal": old["unused_normal"],
    }
