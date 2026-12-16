"""LoRA: fine-tune a large model by training only small add-on matrices.

A layer computes x @ W. Fine-tuning would change W to W + dW, where dW is as large as W.
LoRA writes dW as the product of two thin matrices, A (in, rank) and B (rank, out):

    x @ W + scale * (x @ A @ B)

For a 768 x 768 layer and rank 16 that is 24,576 numbers to train instead of 589,824.
W stays frozen, so it needs no gradients and no optimizer memory. After training, the
product is added into W once, and the result is an ordinary model at full speed.
"""

import math

import torch
from torch import nn

from .model import GPTModel


class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.linear = linear
        self.scale = alpha / rank
        device = linear.weight.device
        self.A = nn.Parameter(torch.empty(linear.in_features, rank, device=device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        # B starts at zero, so at first the layer behaves exactly like the original
        self.B = nn.Parameter(torch.zeros(rank, linear.out_features, device=device))

    def forward(self, x):
        return self.linear(x) + self.scale * (x @ self.A @ self.B)

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        self.linear.weight += self.scale * (self.A @ self.B).T  # nn.Linear stores (out, in)
        return self.linear


def _replace(module: nn.Module, kind: type, make) -> None:
    for name, child in module.named_children():
        if isinstance(child, kind):
            setattr(module, name, make(child))
        else:
            _replace(child, kind, make)


def add_lora(model: GPTModel, rank: int = 16, alpha: float = 16) -> GPTModel:
    """Freeze the model and add trainable A and B to every linear layer in its blocks.

    The output layer is left alone, because it is also the token embedding.
    """
    for p in model.parameters():
        p.requires_grad = False
    _replace(model.trf_blocks, nn.Linear, lambda linear: LoRALinear(linear, rank, alpha))
    return model


def merge_lora(model: GPTModel) -> GPTModel:
    """Fold the add-ons into the original weights and remove them."""
    _replace(model.trf_blocks, LoRALinear, LoRALinear.merged)
    return model
