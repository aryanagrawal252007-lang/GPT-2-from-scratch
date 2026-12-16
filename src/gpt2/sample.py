"""Let a saved model continue a text.
"""

import argparse

import torch

from .checkpoint import pick_device
from .generate import generate_ids
from .pretrained import load_any
from .tokenizers import END_OF_TEXT_ID, StreamDecoder, get_tokenizer


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Let a model continue a text")
    p.add_argument("model", help="gpt2-small, -medium, -large, -xl, or a checkpoint file")
    p.add_argument("prompt")
    p.add_argument("--max-new-tokens", type=int, default=60)
    p.add_argument("--temperature", type=float, default=0.8, help="0 = always the likeliest token")
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--seed", type=int, help="set for repeatable output")
    args = p.parse_args(argv)

    if args.seed is not None:
        torch.manual_seed(args.seed)
    tokenizer = get_tokenizer()
    try:
        model = load_any(args.model, pick_device())
    except OSError as error:  # no such file, or no connection for the download
        raise SystemExit(f"Could not load {args.model}: {error}")
    stream = StreamDecoder(tokenizer)
    print(args.prompt, end="", flush=True)
    for token in generate_ids(model, tokenizer.encode(args.prompt), args.max_new_tokens,
                              args.temperature, args.top_k, eos_id=END_OF_TEXT_ID):
        print(stream.push(token), end="", flush=True)
    print(stream.flush())


if __name__ == "__main__":
    main()
