
from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 50257
    context_length: int = 1024  # most tokens the model can look at once
    emb_dim: int = 768  # length of the vector that represents one token
    n_heads: int = 12
    n_layers: int = 12
    qkv_bias: bool = False  # OpenAI's weights need True; modern LLMs use False
    tie_weights: bool = False  # reuse the token embedding as the output layer
    num_classes: int | None = None  # set for a classifier: score labels, not next tokens
    # Separate dropout rates for the three places it is used (exercise 4.3)
    drop_emb: float = 0.1
    drop_attn: float = 0.1
    drop_shortcut: float = 0.1

    def __post_init__(self):
        if self.emb_dim % self.n_heads:
            raise ValueError("emb_dim must be divisible by n_heads")

    def with_(self, **changes) -> "GPTConfig":
        return replace(self, **changes)

    def no_dropout(self) -> "GPTConfig":
        return self.with_(drop_emb=0.0, drop_attn=0.0, drop_shortcut=0.0)

    def to_dict(self) -> dict:
        return asdict(self)


# "tiny" is not an OpenAI size: it is small enough to pretrain on a laptop CPU.
SIZES = {
    "tiny": dict(emb_dim=256, n_layers=4, n_heads=8),
    "gpt2-small": dict(emb_dim=768, n_layers=12, n_heads=12),
    "gpt2-medium": dict(emb_dim=1024, n_layers=24, n_heads=16),
    "gpt2-large": dict(emb_dim=1280, n_layers=36, n_heads=20),
    "gpt2-xl": dict(emb_dim=1600, n_layers=48, n_heads=25),
}


def config_for(size: str, **overrides) -> GPTConfig:
    return GPTConfig(**{**SIZES[size], **overrides})
