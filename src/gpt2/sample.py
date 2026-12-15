"""Let a saved model continue a text.
"""

import argparse

import torch

from .checkpoint import load_model, pick_device
from .generate import generate_ids
from .tokenizers import END_OF_TEXT_ID, StreamDecoder, get_tokenizer


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Let a saved model continue a text")
    p.add_argument("checkpoint")
    p.add_argument("prompt")
    p.add_argument("--max-new-tokens", type=int, default=60)
    p.add_argument("--temperature", type=float, default=0.8, help="0 = always the likeliest token")
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--seed", type=int, help="set for repeatable output")
    args = p.parse_args(argv)

    if args.seed is not None:
        torch.manual_seed(args.seed)
    tokenizer = get_tokenizer()
    model = load_model(args.checkpoint, pick_device())
    stream = StreamDecoder(tokenizer)
    print(args.prompt, end="", flush=True)
    for token in generate_ids(model, tokenizer.encode(args.prompt), args.max_new_tokens,
                              args.temperature, args.top_k, eos_id=END_OF_TEXT_ID):
        print(stream.push(token), end="", flush=True)
    print(stream.flush())


if __name__ == "__main__":
    main()
