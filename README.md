# GPT-2 from scratch

A GPT-2 style language model built step by step in PyTorch, following Sebastian Raschka's
*Build a Large Language Model (From Scratch)* ([book code](https://github.com/rasbt/LLMs-from-scratch)).

## Setup

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-extras   # CPU build of PyTorch
uv run pytest          # run the tests
```

On a machine with an NVIDIA GPU, use `pip install -e ".[train,serve]"` in a virtual
environment instead. That installs the CUDA build of PyTorch.
