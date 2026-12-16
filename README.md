# GPT-2 from scratch

A GPT-2 style language model built step by step in PyTorch.

## Features

| Feature | Command | Time |
|---|---|---|
| [Look inside the model](#look-inside-the-model) | `gpt2.explore` | 5 seconds |
| [Continue a text](#continue-a-text) | `gpt2.sample` | 5 seconds |
| [Train a small model from zero](#1-a-small-model-from-zero) | `gpt2.pretrain` | 3 minutes |
| [Create an assistant](#2-an-assistant) | `gpt2.finetune_instruct` | 8 minutes |
| [Create a spam filter](#3-a-spam-filter) | `gpt2.finetune_spam` | 13 minutes |

Run each one with `uv run python -m`, as shown below. Times are for a laptop without a GPU
(Core i7-1360P), after the downloads.

## Quick start

**You need** [uv](https://docs.astral.sh/uv/), [git](https://git-scm.com) and about 2 GB of free RAM.

```bash
git clone https://github.com/aryanagrawal252007-lang/GPT-2-from-scratch.git
cd GPT-2-from-scratch
uv run python -m gpt2.explore "The sky is blue and the grass is"
```

The first run installs everything and downloads OpenAI's GPT-2 weights (0.5 GB), which run in the
model built here.

**With an NVIDIA GPU**, use `pip install -e .` in a virtual environment and leave out `uv run`.

## Look inside the model

`gpt2.explore` follows a sentence through the model and explains every part:

| Part | Shows |
|---|---|
| `tokens` | how the text is cut into tokens, and how byte pair encoding builds a word |
| `embeddings` | the numbers behind a token, and the tokens with the most similar ones |
| `layers` | every part of the model with its size and number of parameters |
| `attention` | which tokens look at which, for every block and head |
| `thinking` | how the guess for the next token develops from block to block |
| `surprise` | how well the model predicts each token of your text |
| `answer` | the final chances, the effect of temperature, and a continuation |

**Example: thinking.** The model first wants to repeat "blue", then decides on "green":

```
  after block  7   ' not'           38%    ' still'         12%    ' white'          5%
  after block  8   ' blue'          40%    ' green'         24%    ' white'         11%
  after block  9   ' blue'          41%    ' green'         35%    ' white'          7%
  after block 10   ' green'         82%    ' blue'           4%    ' grass'          3%
```

**Example: attention.** One head lets "it" look 51% at "cat" and 27% at "mouse":

```bash
uv run python -m gpt2.explore "The cat that chased the mouse was hungry because it" --part attention
```

**Options:** `--part attention thinking` shows only these parts, `--layer 5 --head 12` chooses a
head, and `--model assistant` looks inside a model you trained.

## Continue a text

```bash
uv run python -m gpt2.sample gpt2-small "The weather in Paris is"
```

Larger models write better: `gpt2-medium` (1.5 GB), `gpt2-large` (3.2 GB) and `gpt2-xl` (6.4 GB).
They continue a text but do not answer questions, and what they write is often untrue.

## Train your own models

| Model | What is trained | Data | RAM | Saved in |
|---|---|---|---|---|
| Small model | all 29 million parameters | a short story | 1.2 GB | `runs/pretrain/` |
| Assistant | 2.7 million added with LoRA | 913 questions and answers | 2.6 GB | `runs/assistant/` |
| Spam filter | the last of 12 blocks, new output layer | old and modern messages | 1.5 GB | `runs/spam/` |

### 1. A small model from zero

```bash
uv run python -m gpt2.pretrain
uv run python -m gpt2.sample runs/pretrain/checkpoint.pt "Every effort moves you"
```

- **Options:** `--text file.txt` trains on your own text, `--resume` continues an earlier run.
- **Limits:** one story is far too little to learn English, so the model ends up reciting it.

### 2. An assistant

```bash
uv run python -m gpt2.finetune_instruct
uv run python -m gpt2.instruct assistant "What is the opposite of 'early'?"
```

- **Effect:** "What is the capital of France?" is one of the example questions. After training, the
  chance of "Paris" following "The capital of France is" rises from 3% to 74%.
- **Options:** `--size gpt2-medium` gives better answers but needs a GPU or about 7.4 GB of RAM.
- **Limits:** it learns the form of an answer, not new knowledge, so many answers are wrong.

### 3. A spam filter

```bash
uv run python -m gpt2.finetune_spam
uv run python -m gpt2.classifier spam "You won a free prize, call now!"
```

| Test, none of it used for training | Right | Spam missed | False alarms |
|---|---|---|---|
| 48 hand-written modern messages | 93.8% | 0 of 24 | 3 of 24 |
| 172 generated messages of unseen kinds | 86.6% | 1 of 59 | 22 of 113 |
| 258 old SMS messages | 96.1% | 7 of 129 | 3 of 129 |

- **Improve it:** add real messages (without names, numbers or codes) to
  `src/gpt2/messages/extra-train.tsv` and train again with `--overwrite`.
- **Limits:** it flags some genuine notifications, so use it to warn, not to delete.
- **Licence:** the [modern messages](https://huggingface.co/datasets/Shade63/scam-classification-multiclass)
  state no licence, so ask their author before using the filter commercially.

## Project structure

| Topic | Files in `src/gpt2/` |
|---|---|
| Text to tokens | `bpe.py`, `tokenizers.py`, `data.py` |
| The model | `attention.py`, `model.py`, `config.py` |
| Writing text | `generate.py`, `kv_cache.py`, `sample.py` |
| Training | `training.py`, `pretrain.py`, `plotting.py`, `memory.py` |
| Saved weights | `checkpoint.py`, `pretrained.py` |
| Assistant | `lora.py`, `finetune_instruct.py`, `instruct.py` |
| Spam filter | `spam_data.py`, `finetune_spam.py`, `classifier.py` |
| Looking inside | `explore.py` |

Run all tests with `uv run pytest`.
