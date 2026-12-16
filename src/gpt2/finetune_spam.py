"""Fine-tune GPT-2 to tell spam text messages from normal ones.

    python -m gpt2.finetune_spam
"""

import argparse
import random
import time
import zipfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .checkpoint import pick_device, save_checkpoint
from .classifier import TextClassifier, classification_loss, pad_batch, to_classifier
from .data import DATA_DIR, SMS_SPAM_URL, download
from .model import count_parameters
from .plotting import plot_losses
from .pretrained import WEIGHTS, load_gpt2
from .tokenizers import get_tokenizer
from .training import TrainConfig, train

LABELS = ["not spam", "spam"]
Example = tuple[str, int]  # message, index into LABELS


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


def make_loader(examples: list[Example], max_length: int, batch_size: int, shuffle=False):
    tokenizer = get_tokenizer()
    encoded = [(tokenizer.encode(text), label) for text, label in examples]

    def collate(batch):
        ids, labels = zip(*batch)
        return pad_batch(list(ids), max_length), torch.tensor(labels)

    return DataLoader(encoded, batch_size, shuffle=shuffle, drop_last=shuffle, collate_fn=collate)


def accuracy(classifier: TextClassifier, examples: list[Example]) -> float:
    predictions = classifier([text for text, _ in examples])
    return sum(p == LABELS[y] for (p, _), (_, y) in zip(predictions, examples)) / len(examples)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Fine-tune GPT-2 as a spam filter")
    p.add_argument("--size", choices=WEIGHTS, default="gpt2-small")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--trainable-blocks", type=int, default=1, help="how many of the last blocks to train")
    p.add_argument("--out", type=Path, default=Path("runs/spam"))
    p.add_argument("--overwrite", action="store_true", help="replace the model in --out")
    args = p.parse_args(argv)
    target = args.out / "model.pt"
    if target.exists() and not args.overwrite:
        raise SystemExit(f"{target} already exists: use --overwrite or another --out")

    data = split_messages(read_messages(download(SMS_SPAM_URL, DATA_DIR / "sms-spam.zip")))
    print(", ".join(f"{name}: {len(examples)}" for name, examples in data.items()))

    cfg = TrainConfig(epochs=args.epochs, peak_lr=args.lr, start_lr=args.lr / 10,
                      min_lr=args.lr / 10, eval_every=50, eval_batches=10)
    torch.manual_seed(cfg.seed)
    model = to_classifier(load_gpt2(args.size, pick_device()), len(LABELS), args.trainable_blocks)
    print(f"training {count_parameters(model, trainable_only=True):,} of "
          f"{count_parameters(model):,} parameters on {model.device}")
    classifier = TextClassifier(model, LABELS)
    print(f"accuracy before training: {accuracy(classifier, data['val']):.1%}")

    context, start = model.cfg.context_length, time.perf_counter()
    history = train(
        model,
        make_loader(data["train"], context, args.batch_size, shuffle=True),
        make_loader(data["val"], context, args.batch_size),
        cfg, loss_fn=classification_loss,
        on_epoch_end=lambda _: (model.eval(), print(
            f"    validation accuracy {accuracy(classifier, data['val']):.1%}")),
    )
    print(f"trained in {(time.perf_counter() - start) / 60:.1f} min")

    model.eval()
    for name in ("train", "val", "test"):
        print(f"{name:>5} accuracy {accuracy(classifier, data[name]):.1%}")
    missed = [t for (t, y), (p, _) in zip(data["test"], classifier([t for t, _ in data["test"]]))
              if y == 1 and p != "spam"]
    print(f"spam missed in the test set: {len(missed)} of {sum(y for _, y in data['test'])}")
    if data["unused_normal"]:
        rate = 1 - accuracy(classifier, data["unused_normal"])
        print(f"false alarms on {len(data['unused_normal'])} other normal messages: {rate:.1%}")

    save_checkpoint(target, model, labels=LABELS)
    plot_losses(history, args.out / "loss.png")
    print(f"Saved {target} and {args.out / 'loss.png'}")


if __name__ == "__main__":
    main()
