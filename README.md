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

## Pretrain a small model

```bash
uv run python -m gpt2.pretrain                       # 20 epochs on a short story
uv run python -m gpt2.sample runs/pretrain/checkpoint.pt "Every effort moves you"
```

The first command trains a 29-million-parameter model from random weights, which takes about
3 minutes on a laptop CPU. It saves the model and a loss chart in `runs/pretrain/`. Train on
your own text with `--text file.txt`, and continue an earlier run with `--resume`.

A single short story is enough to see learning happen, but far too little to learn English:
the model ends up reciting the story. A useful model needs pretrained weights or much more text.
