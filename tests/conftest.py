import pytest
import torch

from gpt2.config import GPTConfig
from gpt2.model import GPTModel


@pytest.fixture
def small_model():
    """A model small enough to run in milliseconds, with the same weights every time."""
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=97, context_length=16, emb_dim=24, n_heads=3, n_layers=2)
    return GPTModel(cfg.no_dropout()).eval()
