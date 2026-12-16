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

## Use OpenAI's GPT-2 weights

```bash
uv run python -m gpt2.sample gpt2-small "The weather in Paris is"
```

The first run downloads the weights (0.5 GB) to `models/`. `gpt2-medium` (1.5 GB), `gpt2-large`
(3.2 GB) and `gpt2-xl` (6.4 GB) work the same way. These models continue a text; they do not
answer questions or follow instructions yet, and what they write is often untrue.

## Fine-tune a spam filter

```bash
uv run python -m gpt2.finetune_spam
uv run python -m gpt2.classifier runs/spam/model.pt "You won a free prize, call now!"
```

This replaces the output layer of GPT-2 small with two labels and trains the last of its 12
blocks on 898 text messages. On 258 messages it has never seen it is right 97.3% of the time,
and it wrongly flags 1.5% of normal messages. Repeated messages are removed from the dataset
first, so the test set contains no copies of training messages.

## Fine-tune an assistant

```bash
uv run python -m gpt2.finetune_instruct
uv run python -m gpt2.instruct runs/assistant/model.pt "What is the opposite of 'early'?"
```

This teaches GPT-2 small to answer requests, using 913 example questions and answers. LoRA
keeps the 124 million original weights frozen and trains 2.7 million added ones, which are
merged into the model at the end. It takes about 8 minutes on a laptop CPU and needs about
2.6 GB of RAM. The command refuses to start if too little is free.

The model learns the form of an answer, not new knowledge: many of its answers are wrong.
Larger models (`--size gpt2-medium`) do better but need a GPU or much more memory.
