"""Fine-tune GPT-2 to tell spam text messages from normal ones.

    python -m gpt2.finetune_spam
"""

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .checkpoint import pick_device, save_checkpoint
from .classifier import TextClassifier, classification_loss, pad_batch, to_classifier
from .memory import require_memory
from .model import count_parameters
from .plotting import plot_losses
from .pretrained import WEIGHTS, load_gpt2
from .spam_data import LABELS, Example, load_spam_data
from .tokenizers import get_tokenizer
from .training import TrainConfig, train

# Peak RAM measured with gpt2-small, the others scaled by their number of parameters
MEMORY_GB = {"gpt2-small": 1.6, "gpt2-medium": 4.6, "gpt2-large": 10, "gpt2-xl": 20}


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


def report(classifier: TextClassifier, examples: list[Example]) -> str:
    """Accuracy, split into the two kinds of mistakes: they annoy users in different ways."""
    predictions = [label for label, _ in classifier([text for text, _ in examples])]
    wrong = [y for p, (_, y) in zip(predictions, examples) if p != LABELS[y]]
    spam = sum(y for _, y in examples)
    return (f"{1 - len(wrong) / len(examples):6.1%} right   missed spam {sum(wrong)} of {spam}   "
            f"false alarms {len(wrong) - sum(wrong)} of {len(examples) - spam}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Fine-tune GPT-2 as a spam filter")
    p.add_argument("--size", choices=WEIGHTS, default="gpt2-small")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--trainable-blocks", type=int, default=1, help="how many of the last blocks to train")
    p.add_argument("--out", type=Path, default=Path("runs/spam"))
    p.add_argument("--overwrite", action="store_true", help="replace the model in --out")
    p.add_argument("--ignore-memory", action="store_true", help="start even if RAM looks too small")
    args = p.parse_args(argv)
    target = args.out / "model.pt"
    if target.exists() and not args.overwrite:
        raise SystemExit(f"{target} already exists: use --overwrite or another --out")

    device = pick_device()
    if device.type == "cpu" and not args.ignore_memory:
        require_memory(MEMORY_GB[args.size])

    data = load_spam_data()
    print(", ".join(f"{name}: {len(examples)}" for name, examples in data.items()))

    cfg = TrainConfig(epochs=args.epochs, peak_lr=args.lr, start_lr=args.lr / 10,
                      min_lr=args.lr / 10, eval_every=50, eval_batches=10)
    torch.manual_seed(cfg.seed)
    model = to_classifier(load_gpt2(args.size, device), len(LABELS), args.trainable_blocks)
    print(f"training {count_parameters(model, trainable_only=True):,} of "
          f"{count_parameters(model):,} parameters on {model.device}")
    classifier = TextClassifier(model, LABELS)
    print(f"accuracy before training: {accuracy(classifier, data['val']):.1%}")

    context, start = model.cfg.context_length, time.perf_counter()
    history = train(
        model,
        make_loader(data["train"], context, args.batch_size, shuffle=True),
        make_loader(data["val"], context, args.batch_size),
        cfg, loss_fn=classification_loss, log=lambda line: print(line, flush=True),
        on_epoch_end=lambda _: (model.eval(), print(
            f"    validation accuracy {accuracy(classifier, data['val']):.1%}")),
    )
    print(f"trained in {(time.perf_counter() - start) / 60:.1f} min")

    model.eval()
    for name, examples in data.items():
        if name != "train":
            print(f"{name:>18}: {report(classifier, examples)}", flush=True)

    save_checkpoint(target, model, labels=LABELS)
    plot_losses(history, args.out / "loss.png")
    print(f"Saved {target} and {args.out / 'loss.png'}")


if __name__ == "__main__":
    main()
