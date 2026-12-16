"""The GPT architecture """

import math

import torch
from torch import nn

from .attention import MultiHeadAttention
from .config import GPTConfig


class LayerNorm(nn.Module):
    """Rescale each token's vector to mean 0 and variance 1, then let the model learn
    its preferred scale and shift. Keeps numbers in a healthy range through many layers."""

    def __init__(self, emb_dim: int):
        super().__init__()
        self.eps = 1e-5  # avoids division by zero
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)  # as GPT-2 was trained
        return self.scale * (x - mean) / torch.sqrt(var + self.eps) + self.shift


class GELU(nn.Module):
    """A smooth ReLU. This is the tanh approximation GPT-2 was trained with, so we must
    use the same one: nn.functional.gelu(x, approximate="tanh") gives equal results."""

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


class FeedForward(nn.Module):
    """Processes each token on its own: expand 4x, apply GELU, shrink back."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg.emb_dim, 4 * cfg.emb_dim),
            GELU(),
            nn.Linear(4 * cfg.emb_dim, cfg.emb_dim),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    """Attention lets tokens exchange information, feed-forward then digests it.

    Both are wrapped in a shortcut (x + f(x)), which gives gradients a direct path to
    the early layers. Without it, they fade away in deep networks.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.att = MultiHeadAttention(
            cfg.emb_dim, cfg.emb_dim, cfg.n_heads, cfg.drop_attn, cfg.qkv_bias
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg.emb_dim)
        self.norm2 = LayerNorm(cfg.emb_dim)
        self.drop_shortcut = nn.Dropout(cfg.drop_shortcut)

    def forward(self, x, cache=None, layer: int = 0):
        x = x + self.drop_shortcut(self.att(self.norm1(x), cache, layer))
        x = x + self.drop_shortcut(self.ff(self.norm2(x)))
        return x


class GPTModel(nn.Module):
    """Token IDs (batch, tokens) -> logits (batch, tokens, vocab_size).

    The logits at position i are the scores for what token i + 1 should be. With
    `cfg.num_classes` set, they are scores for the labels instead: (batch, tokens, classes).
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.emb_dim)
        self.pos_emb = nn.Embedding(cfg.context_length, cfg.emb_dim)
        self.drop_emb = nn.Dropout(cfg.drop_emb)
        self.trf_blocks = nn.ModuleList(TransformerBlock(cfg) for _ in range(cfg.n_layers))
        self.final_norm = LayerNorm(cfg.emb_dim)
        if cfg.num_classes is not None:
            self.out_head = nn.Linear(cfg.emb_dim, cfg.num_classes)
        else:
            self.out_head = nn.Linear(cfg.emb_dim, cfg.vocab_size, bias=False)
            if cfg.tie_weights:
                # nn.Embedding starts with std 1, far too large for an output layer
                nn.init.normal_(self.tok_emb.weight, std=0.02)
                self.out_head.weight = self.tok_emb.weight

    @property
    def device(self) -> torch.device:
        return self.tok_emb.weight.device

    def forward(self, idx, cache=None, last_token_only: bool = False):
        if cache is None:
            positions = torch.arange(idx.shape[1], device=idx.device)
        else:
            positions = cache.positions
        x = self.drop_emb(self.tok_emb(idx) + self.pos_emb(positions))
        for layer, block in enumerate(self.trf_blocks):
            x = block(x, cache, layer)
        if cache is not None:
            cache.commit()
        if last_token_only:
            x = x[:, -1:]  # skip 50,257 scores for positions we would throw away
        return self.out_head(self.final_norm(x))


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
