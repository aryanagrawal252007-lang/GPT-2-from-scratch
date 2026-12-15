"""Step 4: the KV cache and text generation."""

import pytest
import torch

from gpt2.generate import generate_ids, sample_next
from gpt2.kv_cache import KVCache


def test_cache_matches_full_recompute(small_model):
    model, ids = small_model, torch.randint(0, 97, (1, 12))
    cache = KVCache(model.cfg)
    parts = [model(chunk, cache.view(chunk.shape[1])) for chunk in ids.split([5, 1, 1, 3, 2], dim=1)]
    torch.testing.assert_close(torch.cat(parts, dim=1), model(ids), atol=1e-5, rtol=1e-5)


def test_cache_rows_of_different_length_do_not_mix(small_model):
    """What the server relies on: batched users get the same scores as they would alone."""
    model = small_model
    prompts = [torch.randint(0, 97, (1, n)) for n in (3, 9, 6)]
    cache = KVCache(model.cfg, rows=3)
    for row, p in enumerate(prompts):
        model(p, cache.view(p.shape[1], start=row, n_rows=1))
    nxt = torch.tensor([[7], [8], [9]])
    batched = model(nxt, cache.view(1))
    for row, p in enumerate(prompts):
        alone = model(torch.cat([p, nxt[row : row + 1]], dim=1))[:, -1:]
        torch.testing.assert_close(batched[row : row + 1], alone, atol=1e-5, rtol=1e-5)


def test_cache_refuses_to_overflow(small_model):
    with pytest.raises(ValueError):
        KVCache(small_model.cfg, max_length=8).view(9)


def test_generation_with_and_without_cache_agree_past_the_context_limit(small_model):
    model = small_model
    runs = [list(generate_ids(model, [1, 2, 3], 30, use_cache=c)) for c in (True, False)]
    assert runs[0] == runs[1] and len(runs[0]) == 30


def test_sampling_rules():
    logits = torch.tensor([4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79])
    assert sample_next(logits) == 3  # greedy
    torch.manual_seed(1)
    assert {sample_next(logits, temperature=5, top_k=3) for _ in range(200)} == {0, 3, 7}


def test_generation_stops_at_eos(small_model):
    model = small_model
    first = next(generate_ids(model, [1, 2, 3], 1))
    assert list(generate_ids(model, [1, 2, 3], 5, eos_id=first)) == []
