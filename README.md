# GPT-2 from scratch

A GPT-2 style language model built step by step in PyTorch, following Sebastian Raschka's
*Build a Large Language Model (From Scratch)* ([book code](https://github.com/rasbt/LLMs-from-scratch)).

## Try it

You need [uv](https://docs.astral.sh/uv/), [git](https://git-scm.com) and about 1.5 GB of free
RAM. A GPU is not needed.

```bash
git clone https://github.com/aryanagrawal252007-lang/GPT-2-from-scratch.git
cd GPT-2-from-scratch
uv run python -m gpt2.instruct assistant "What is the opposite of 'early'?"
uv run python -m gpt2.instruct assistant "Rewrite the sentence in passive voice." --input "The chef cooks the meal."
```

The first command installs what is needed and downloads the trained assistant (250 MB). It is a
small model that has learned the form of an answer, so expect many wrong facts.

### Look inside

```bash
uv run python -m gpt2.explore "The capital of France is"
```

This follows your sentence through the model and explains every stage:

| Part | Shows |
|---|---|
| `tokens` | how the text is cut into tokens, and how byte pair encoding builds a word |
| `embeddings` | the numbers behind a token, and the tokens with the most similar ones |
| `layers` | every part of the model with its size and number of parameters |
| `attention` | which tokens look at which, for every block and head |
| `thinking` | how the guess for the next token develops from block to block |
| `surprise` | how well the model predicts each token of your text |
| `answer` | the final chances, the effect of temperature, and a continuation |

In this example, the blocks change their mind from "now" to "Paris":

```
  after block  8   ' now'           65%    ' also'           5%    ' still'          4%
  after block  9   ' now'           37%    ' Paris'          7%    ' located'        6%
  after block 10   ' Paris'         77%    ' France'        19%    ' Rome'           1%
```

Attention connects words that belong together. In this sentence, one head lets "it" look 56% at
"cat" and 25% at "mouse":

```bash
uv run python -m gpt2.explore "The cat that chased the mouse was hungry because it" --part attention
```

Show several parts with `--part attention thinking`, choose a head with `--layer 5 --head 12`, and
compare with the model before fine-tuning with `--model gpt2-small`.

### Models

The spam filter is not part of the download: [train it](#fine-tune-a-spam-filter) to use it. If
you train your own models, they are used instead of the downloaded one.

## Set up for training

```bash
uv sync --all-extras   # CPU build of PyTorch
uv run pytest          # run the tests
```

On a machine with an NVIDIA GPU, use `pip install -e ".[train]"` in a virtual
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
uv run python -m gpt2.classifier spam "You won a free prize, call now!"
```

This replaces the output layer of GPT-2 small with two labels and trains the last of its 12
blocks. The messages come from the SMS Spam Collection (real but old), a generated set of modern
Indian scams and bank messages, and hand-written examples. It needs about 1.5 GB of RAM.

| Test, none of it used for training | Right | Spam missed | False alarms |
|---|---|---|---|
| 48 hand-written modern messages | 93.8% | 0 of 24 | 3 of 24 |
| 172 generated messages of unseen kinds | 86.6% | 1 of 59 | 22 of 113 |
| 258 old SMS messages | 96.1% | 7 of 129 | 3 of 129 |

Its weak point is flagging genuine notifications of a kind it has not seen, so use it to warn,
not to delete. To improve it, add real messages (without names, numbers or codes) to
`src/gpt2/messages/extra-train.tsv` and train again with `--overwrite`.

The generated set is downloaded from
[Hugging Face](https://huggingface.co/datasets/Shade63/scam-classification-multiclass). It states
no licence, so ask its author before using a model trained on it commercially.

## Fine-tune an assistant

```bash
uv run python -m gpt2.finetune_instruct
uv run python -m gpt2.instruct assistant "What is the opposite of 'early'?"
```

This teaches GPT-2 small to answer requests, using 913 example questions and answers. LoRA
keeps the 124 million original weights frozen and trains 2.7 million added ones, which are
merged into the model at the end. It takes about 8 minutes on a laptop CPU and needs about
2.6 GB of RAM. The command refuses to start if too little is free.

The model learns the form of an answer, not new knowledge: many of its answers are wrong.
Larger models (`--size gpt2-medium`) do better but need a GPU or much more memory.

## Publish your own models

```bash
uv run python -m gpt2.publish assistant --release models-v2
```

This writes a half-size copy to `dist/` and its fingerprint to `src/gpt2/published.json`. Create a
GitHub release with the same name, attach the file, then commit `published.json`. In a fork, also
change `REPO` in `src/gpt2/published.py`.
