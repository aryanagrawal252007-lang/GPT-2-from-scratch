
import torch.nn.functional as F
from torch import nn


class MultiHeadAttention(nn.Module):
    """x: (batch, tokens, d_in) -> (batch, tokens, d_out)"""

    def __init__(self, d_in, d_out, num_heads, dropout=0.0, qkv_bias=False):
        super().__init__()
        if d_out % num_heads:
            raise ValueError("d_out must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.dropout = dropout
        # One large projection serves all heads: a single matrix multiply, split afterwards
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # mixes the results of the heads

    def _split_heads(self, t):
        b, n, _ = t.shape
        return t.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)  # (b, heads, n, dim)

    def forward(self, x, cache=None, layer: int = 0):
        """`cache` is a kv_cache.CacheView with the keys and values of earlier tokens."""
        b, n, _ = x.shape
        queries = self._split_heads(self.W_query(x))
        keys = self._split_heads(self.W_key(x))
        values = self._split_heads(self.W_value(x))

        # PyTorch's optimized version of the formula above. Dividing by sqrt(head_dim)
        # happens inside: without it, large scores make softmax nearly one-hot, its
        # gradients vanish and learning stalls.
        if cache is None:
            out = F.scaled_dot_product_attention(
                queries, keys, values,
                is_causal=True,  # hide the future
                dropout_p=self.dropout if self.training else 0.0,
            )
        else:
            keys, values = cache.append(layer, keys, values)
            out = F.scaled_dot_product_attention(queries, keys, values, attn_mask=cache.mask)

        out = out.transpose(1, 2).reshape(b, n, self.num_heads * self.head_dim)  # join heads
        return self.out_proj(out)
