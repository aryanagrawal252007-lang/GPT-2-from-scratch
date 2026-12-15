"""Key/value cache: remember attention inputs instead of recomputing them.

To generate token 101 the model needs the keys and values of tokens 1..100. They never
change, so we store them. Each step then processes one token instead of 101.

The cache has one row per conversation, and rows may have different lengths. That lets
the server advance many users' conversations together in a single model call.
"""

import numpy as np
import torch


class KVCache:
    def __init__(self, cfg, rows: int = 1, max_length: int | None = None, device="cpu"):
        self.max_length = min(max_length or cfg.context_length, cfg.context_length)
        self.rows = rows
        self.lengths = torch.zeros(rows, dtype=torch.long, device=device)
        shape = (cfg.n_layers, rows, cfg.n_heads, self.max_length, cfg.emb_dim // cfg.n_heads)
        self.keys = self._zeros(shape, device)
        self.values = self._zeros(shape, device)

    @staticmethod
    def _zeros(shape, device):
        if torch.device(device).type == "cpu":
            # np.zeros only takes physical RAM once a page is written, so a large cache
            # costs nothing until conversations really use it.
            return torch.from_numpy(np.zeros(shape, dtype=np.float32))
        return torch.zeros(shape, device=device)

    def view(self, n_tokens: int, start: int = 0, n_rows: int | None = None) -> "CacheView":
        """Prepare to add `n_tokens` to rows start .. start + n_rows."""
        return CacheView(self, n_tokens, start, self.rows - start if n_rows is None else n_rows)

    def move_row(self, src: int, dst: int) -> None:
        """Copy a conversation to another row (the server keeps active rows packed)."""
        n = int(self.lengths[src])
        self.keys[:, dst, :, :n] = self.keys[:, src, :, :n]
        self.values[:, dst, :, :n] = self.values[:, src, :, :n]
        self.lengths[dst] = n

    def reset_row(self, row: int) -> None:
        self.lengths[row] = 0  # old values stay behind but the mask hides them


class CacheView:
    """The rows and positions that one forward pass reads and writes."""

    def __init__(self, cache: KVCache, n_tokens: int, start: int, n_rows: int):
        self._cache = cache
        self._rows = slice(start, start + n_rows)
        device = cache.lengths.device
        before = cache.lengths[self._rows]
        self._new_lengths = before + n_tokens
        self._end = int(self._new_lengths.max())
        if self._end > cache.max_length:
            raise ValueError(f"{self._end} tokens do not fit in a cache of {cache.max_length}")

        # Position of every new token within its own conversation: (rows, n_tokens)
        self.positions = before[:, None] + torch.arange(n_tokens, device=device)
        self._row_index = torch.arange(n_rows, device=device)[:, None]
        # True = may attend: only positions at or before the token itself. This is the
        # causal mask, and it also hides the unused tail of shorter rows.
        self.mask = (
            torch.arange(self._end, device=device) <= self.positions[:, :, None]
        )[:, None]

    def append(self, layer: int, keys, values):
        """Store the new keys/values, return everything stored so far."""
        k = self._cache.keys[layer, self._rows]
        v = self._cache.values[layer, self._rows]
        k[self._row_index, :, self.positions] = keys.transpose(1, 2)
        v[self._row_index, :, self.positions] = values.transpose(1, 2)
        return k[:, :, : self._end], v[:, :, : self._end]

    def commit(self) -> None:
        self._cache.lengths[self._rows] = self._new_lengths
