"""Masked multi-head attention."""

import pytest
import torch

from gpt2.attention import MultiHeadAttention

# The six 3-D "word" vectors used throughout chapter 3
INPUTS = torch.tensor([[
    [0.43, 0.15, 0.89], [0.55, 0.87, 0.66], [0.57, 0.85, 0.64],
    [0.22, 0.58, 0.33], [0.77, 0.25, 0.10], [0.05, 0.80, 0.55],
]])


def test_matches_the_numbers_in_the_book():
    torch.manual_seed(123)
    out = MultiHeadAttention(d_in=3, d_out=2, num_heads=2)(INPUTS)
    expected = torch.tensor([[
        [0.3190, 0.4858], [0.2943, 0.3897], [0.2856, 0.3593],
        [0.2693, 0.3873], [0.2639, 0.3928], [0.2575, 0.4028],
    ]])
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=0)


def test_matches_the_formula_written_out_by_hand():
    torch.manual_seed(0)
    x, heads, dim = torch.randn(2, 7, 12), 3, 4
    att = MultiHeadAttention(12, 12, num_heads=heads, qkv_bias=True)
    future = torch.ones(7, 7, dtype=torch.bool).triu(1)
    results = []
    for h in range(heads):
        part = slice(h * dim, (h + 1) * dim)  # this head's share of the projections
        q, k, v = (proj(x)[..., part] for proj in (att.W_query, att.W_key, att.W_value))
        scores = (q @ k.transpose(1, 2) / dim**0.5).masked_fill(future, -torch.inf)
        results.append(torch.softmax(scores, dim=-1) @ v)
    torch.testing.assert_close(att(x), att.out_proj(torch.cat(results, dim=-1)))


def test_cannot_see_the_future():
    att = MultiHeadAttention(3, 4, num_heads=2)
    changed = INPUTS.clone()
    changed[:, 4:] = 9.0
    before, after = att(INPUTS), att(changed)
    torch.testing.assert_close(before[:, :4], after[:, :4])
    assert not torch.allclose(before[:, 4:], after[:, 4:])


def test_dropout_is_only_active_during_training():
    att = MultiHeadAttention(3, 4, num_heads=2, dropout=0.5)
    assert not torch.equal(att.train()(INPUTS), att(INPUTS))
    att.eval()
    assert torch.equal(att(INPUTS), att(INPUTS))


def test_rejects_sizes_that_do_not_split_evenly():
    with pytest.raises(ValueError):
        MultiHeadAttention(3, 5, num_heads=2)
