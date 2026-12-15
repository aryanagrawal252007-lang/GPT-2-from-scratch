"""The training loop .

Every step does the same four things:
    1. forward pass   predict the next token at every position of a batch
    2. loss           one number that says how wrong the predictions were
    3. backward pass  for each weight, find the direction that lowers the loss
    4. update         move every weight a little in that direction
"""

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .checkpoint import read_checkpoint, save_checkpoint


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 10  # one epoch = the whole training set once
    peak_lr: float = 4e-4  # learning rate: how far each update moves the weights
    start_lr: float = 1e-5
    min_lr: float = 1e-5
    warmup_fraction: float = 0.1
    weight_decay: float = 0.1  # gently pulls weights toward 0, against overfitting
    max_grad_norm: float = 1.0
    eval_every: int = 5  # steps between loss measurements
    eval_batches: int = 5
    seed: int = 123


def next_token_loss(model, inputs, targets) -> torch.Tensor:
    """Cross entropy: minus the log of the probability given to the correct token.

    0 means certain and right every time. Guessing evenly among 50,257 tokens gives
    ln(50257) = 10.8, so an untrained model starts near there. Targets of -100 are skipped.
    """
    logits = model(inputs)
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


@torch.no_grad()
def mean_loss(model, loader, loss_fn=next_token_loss, max_batches: int | None = None) -> float:
    """Average loss over a data loader, with dropout off and nothing learned from it."""
    was_training = model.training
    model.eval()
    losses = []
    for i, (inputs, targets) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        losses.append(loss_fn(model, inputs.to(model.device), targets.to(model.device)).item())
    model.train(was_training)
    return sum(losses) / len(losses) if losses else float("nan")


def learning_rate(step: int, total_steps: int, cfg: TrainConfig) -> float:
    """Warm up in a straight line, then glide down along a cosine curve.

    Early gradients are erratic, so starting small avoids wrecking the weights. Small
    steps at the end let the model settle instead of bouncing around a good solution.
    """
    warmup = int(total_steps * cfg.warmup_fraction)
    if step < warmup:
        return cfg.start_lr + (cfg.peak_lr - cfg.start_lr) * step / warmup
    progress = (step - warmup) / max(1, total_steps - 1 - warmup)
    return cfg.min_lr + (cfg.peak_lr - cfg.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


def train(
    model, train_loader, val_loader, cfg: TrainConfig,
    loss_fn=next_token_loss, checkpoint: str | Path | None = None, resume: bool = False,
    on_epoch_end=None, log=print,
) -> list[dict]:
    """Train `model` in place and return the measured losses.

    With `checkpoint`, progress is saved after every epoch. `resume` continues from that
    file and gives the same result as a run that was never interrupted.
    """
    if not len(train_loader) or not len(val_loader):
        raise ValueError("not enough text for one training and one validation batch: "
                         "use more text, a shorter context or a smaller batch size")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.start_lr, weight_decay=cfg.weight_decay,
    )
    history: list[dict] = []
    step = first_epoch = tokens_seen = 0
    if resume:
        saved = read_checkpoint(checkpoint, model.device)
        model.load_state_dict(saved["model"])
        # AdamW keeps running averages per weight. Without them it would stumble.
        optimizer.load_state_dict(saved["optimizer"])
        first_epoch, step = saved["epoch"], saved["step"]
        history, tokens_seen = saved["history"], saved["tokens_seen"]
        log(f"Resuming after epoch {first_epoch}")

    total_steps = cfg.epochs * len(train_loader)
    for epoch in range(first_epoch, cfg.epochs):
        # Seeding per epoch makes shuffling and dropout repeatable, also after a resume
        torch.manual_seed(cfg.seed + epoch)
        model.train()
        for inputs, targets in train_loader:
            lr = learning_rate(step, total_steps, cfg)
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad()  # PyTorch adds gradients up unless they are reset
            loss = loss_fn(model, inputs.to(model.device), targets.to(model.device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss became {loss.item()} at step {step}: "
                                         "try a lower learning rate")
            loss.backward()
            # One odd batch can cause a huge gradient. Cap its length, keep its direction.
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            tokens_seen += inputs.numel()
            if step % cfg.eval_every == 0 or step == total_steps - 1:
                entry = {
                    "step": step, "epoch": (step + 1) / len(train_loader), "lr": lr,
                    "tokens_seen": tokens_seen,
                    "train_loss": mean_loss(model, train_loader, loss_fn, cfg.eval_batches),
                    "val_loss": mean_loss(model, val_loader, loss_fn, cfg.eval_batches),
                }
                history.append(entry)
                log(f"epoch {epoch + 1:>2}  step {step:>5}  "
                    f"train loss {entry['train_loss']:.3f}  val loss {entry['val_loss']:.3f}")
            step += 1

        if checkpoint:
            save_checkpoint(checkpoint, model, optimizer=optimizer.state_dict(),
                            epoch=epoch + 1, step=step, tokens_seen=tokens_seen, history=history)
        if on_epoch_end:
            on_epoch_end(epoch + 1)
    return history
