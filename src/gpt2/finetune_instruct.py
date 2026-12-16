"""Teach GPT-2 to follow instructions, using LoRA.

    python -m gpt2.finetune_instruct                  # needs about 2.6 GB of free RAM
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .checkpoint import pick_device, save_checkpoint
from .data import DATA_DIR, INSTRUCTIONS_URL, download
from .instruct import answer, format_prompt
from .lora import add_lora, merge_lora
from .memory import require_memory
from .model import count_parameters
from .plotting import plot_losses
from .pretrained import WEIGHTS, load_gpt2
from .tokenizers import END_OF_TEXT_ID, get_tokenizer
from .training import TrainConfig, train

# Peak RAM measured with gpt2-small, the others scaled by their number of parameters
MEMORY_GB = {"gpt2-small": 2.6, "gpt2-medium": 7.4, "gpt2-large": 16, "gpt2-xl": 33}

IGNORE = -100  # cross entropy skips targets with this value


def read_instructions(path: Path) -> list[dict]:
    """A JSON list of {"instruction", "input", "output"}. Repeated questions are dropped,
    so that none of them ends up in both the training and the test set."""
    unique = {}
    for e in json.loads(Path(path).read_text(encoding="utf-8")):
        unique.setdefault((e["instruction"].strip(), e.get("input", "").strip()), e)
    return [{"instruction": q, "input": i, "output": e["output"].strip()} for (q, i), e in unique.items()]


def split_entries(entries: list[dict], seed: int = 123) -> dict[str, list[dict]]:
    """85% train, 5% validation, 10% test."""
    entries = list(entries)
    random.Random(seed).shuffle(entries)
    a, b = int(len(entries) * 0.85), int(len(entries) * 0.90)
    return {"train": entries[:a], "val": entries[a:b], "test": entries[b:]}


def encode_entry(entry: dict, tokenizer, max_length: int) -> tuple[list[int], list[int]]:
    """Inputs, and targets shifted by one token. Targets inside the question are ignored:
    the model should learn to write answers, not questions."""
    prompt = tokenizer.encode(format_prompt(entry["instruction"], entry["input"]))
    # The closing <|endoftext|> teaches the model to stop when the answer is complete
    ids = prompt + tokenizer.encode(entry["output"]) + [END_OF_TEXT_ID]
    targets = [IGNORE] * (len(prompt) - 1) + ids[len(prompt) :]
    return ids[:-1][:max_length], targets[:max_length]


def collate(batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad to the longest entry of this batch. Padding is never a target."""
    longest = max(len(inputs) for inputs, _ in batch)
    return (
        torch.tensor([x + [END_OF_TEXT_ID] * (longest - len(x)) for x, _ in batch]),
        torch.tensor([y + [IGNORE] * (longest - len(y)) for _, y in batch]),
    )


def make_loader(entries, max_length: int, batch_size: int, shuffle=False) -> DataLoader:
    tokenizer = get_tokenizer()
    encoded = [encode_entry(e, tokenizer, max_length) for e in entries]
    return DataLoader(encoded, batch_size, shuffle=shuffle, drop_last=shuffle, collate_fn=collate)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Teach GPT-2 to follow instructions")
    p.add_argument("--size", choices=WEIGHTS, default="gpt2-small")
    p.add_argument("--data", type=Path, help="JSON file (default: the dataset of the book)")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--rank", type=int, default=16, help="size of the LoRA matrices")
    p.add_argument("--out", type=Path, default=Path("runs/assistant"))
    p.add_argument("--overwrite", action="store_true", help="replace the model in --out")
    p.add_argument("--ignore-memory", action="store_true", help="start even if RAM looks too small")
    args = p.parse_args(argv)
    target = args.out / "model.pt"
    if target.exists() and not args.overwrite:
        raise SystemExit(f"{target} already exists: use --overwrite or another --out")

    device = pick_device()
    if device.type == "cpu" and not args.ignore_memory:
        require_memory(MEMORY_GB[args.size])

    path = args.data or download(INSTRUCTIONS_URL, DATA_DIR / "instruction-data.json")
    data = split_entries(read_instructions(path))
    print(", ".join(f"{name}: {len(entries)}" for name, entries in data.items()))

    cfg = TrainConfig(epochs=args.epochs, peak_lr=args.lr, start_lr=args.lr / 10,
                      min_lr=args.lr / 100, eval_every=25, eval_batches=7)
    torch.manual_seed(cfg.seed)
    tokenizer = get_tokenizer()
    model = add_lora(load_gpt2(args.size, device), args.rank, alpha=args.rank)
    print(f"training {count_parameters(model, trainable_only=True):,} LoRA parameters on top of "
          f"{count_parameters(model) - count_parameters(model, trainable_only=True):,} frozen ones")

    def show_sample(_epoch):
        e = data["val"][0]
        print(f"    Q: {e['instruction']} {e['input']}\n    A: "
              f"{answer(model, tokenizer, e['instruction'], e['input'], max_new_tokens=50)}", flush=True)

    show_sample(0)
    context, start = model.cfg.context_length, time.perf_counter()
    history = train(
        model,
        make_loader(data["train"], context, args.batch_size, shuffle=True),
        make_loader(data["val"], context, args.batch_size),
        cfg, on_epoch_end=show_sample, log=lambda line: print(line, flush=True),
    )
    print(f"trained in {(time.perf_counter() - start) / 60:.1f} min")

    merge_lora(model)
    save_checkpoint(target, model)
    plot_losses(history, args.out / "loss.png")
    print(f"Saved {target}. Answering {len(data['test'])} test questions ...", flush=True)
    for e in data["test"]:
        e["model_response"] = answer(model, tokenizer, e["instruction"], e["input"])
    responses = args.out / "test-responses.json"
    responses.write_text(json.dumps(data["test"], indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {responses}")


if __name__ == "__main__":
    main()
