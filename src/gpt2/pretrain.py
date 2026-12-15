"""Pretrain a GPT from random weights.

    python -m gpt2.pretrain                          # tiny model on the book's short story
    python -m gpt2.pretrain --text book1.txt book2.txt --epochs 3
    python -m gpt2.pretrain --size gpt2-small --epochs 10   # as in the book, needs ~4 GB of RAM
    python -m gpt2.pretrain --resume --epochs 30     # continue an earlier run
"""

import argparse
import time
from pathlib import Path

import torch

from .checkpoint import pick_device
from .config import SIZES, config_for
from .data import DATA_DIR, VERDICT_URL, create_dataloader, download
from .generate import generate_text
from .model import GPTModel, count_parameters
from .plotting import plot_losses
from .tokenizers import END_OF_TEXT, get_tokenizer
from .training import TrainConfig, train


# Small models tolerate larger updates. With the book's rate, "tiny" barely learns.
TINY_LR = 2e-3


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Pretrain a GPT from random weights")
    p.add_argument("--size", choices=SIZES, default="tiny")
    p.add_argument("--text", nargs="+", type=Path, help="text files (default: The Verdict)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--context-length", type=int, default=256)
    p.add_argument("--lr", type=float,
                   help=f"peak learning rate (default: {TINY_LR} for tiny, else {TrainConfig.peak_lr})")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--prompt", default="Every effort moves you")
    p.add_argument("--out", type=Path, default=Path("runs/pretrain"))
    p.add_argument("--resume", action="store_true", help="continue the run in --out")
    p.add_argument("--overwrite", action="store_true", help="replace the run in --out")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    checkpoint = args.out / "checkpoint.pt"
    if checkpoint.exists() and not (args.resume or args.overwrite):
        raise SystemExit(f"{checkpoint} already exists: use --resume, --overwrite or another --out")
    if args.resume and not checkpoint.exists():
        raise SystemExit(f"nothing to resume: {checkpoint} does not exist")

    tokenizer = get_tokenizer()
    files = args.text or [download(VERDICT_URL, DATA_DIR / "the-verdict.txt")]
    text = END_OF_TEXT.join(f.read_text(encoding="utf-8") for f in files)

    # Hold back the end of the text. The model never learns from it, so the loss on it
    # shows whether the model understands language or merely memorizes its training text.
    split = int(len(text) * (1 - args.val_fraction))
    loader_options = dict(
        batch_size=args.batch_size, max_length=args.context_length, stride=args.context_length
    )
    train_loader = create_dataloader(text[:split], tokenizer, **loader_options)
    val_loader = create_dataloader(
        text[split:], tokenizer, shuffle=False, drop_last=False, **loader_options
    )

    lr = args.lr or (TINY_LR if args.size == "tiny" else TrainConfig.peak_lr)
    cfg = TrainConfig(epochs=args.epochs, peak_lr=lr)
    torch.manual_seed(cfg.seed)
    model = GPTModel(config_for(args.size, context_length=args.context_length)).to(pick_device())
    print(f"{args.size}: {count_parameters(model):,} parameters on {model.device}, "
          f"{len(train_loader)} batches per epoch")

    def show_sample(_epoch):
        print(f"    > {args.prompt}{generate_text(model, tokenizer, args.prompt, 40)}"
              .replace("\n", " "))

    start = time.perf_counter()
    history = train(model, train_loader, val_loader, cfg, checkpoint=checkpoint,
                    resume=args.resume, on_epoch_end=show_sample)
    plot_losses(history, args.out / "loss.png")
    print(f"Done in {(time.perf_counter() - start) / 60:.1f} min. "
          f"Saved {checkpoint} and {args.out / 'loss.png'}")


if __name__ == "__main__":
    main()
