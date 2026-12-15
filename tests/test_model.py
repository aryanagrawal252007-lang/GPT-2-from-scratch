"""Step 3: the GPT model."""

import torch

from gpt2.config import config_for
from gpt2.model import GELU, GPTModel, LayerNorm, count_parameters


def test_layers_match_pytorch():
    x = torch.randn(2, 5, 24)
    torch.testing.assert_close(LayerNorm(24)(x), torch.nn.LayerNorm(24)(x))
    torch.testing.assert_close(GELU()(x), torch.nn.functional.gelu(x, approximate="tanh"))


def test_parameter_counts_match_book():
    with torch.device("meta"):  # shapes only, no memory
        assert count_parameters(GPTModel(config_for("gpt2-small"))) == 163_009_536
        assert count_parameters(GPTModel(config_for("gpt2-small", tie_weights=True))) == 124_412_160


def test_model_is_causal(small_model):
    model, ids = small_model, torch.randint(0, 97, (1, 10))
    changed = ids.clone()
    changed[0, 6:] = 1
    torch.testing.assert_close(model(ids)[:, :6], model(changed)[:, :6])
