"""Ask an instruction-tuned model something.

    python -m gpt2.instruct assistant "Rewrite the sentence in passive voice." \
        --input "The chef cooks the meal."
"""

import argparse

import torch

from .checkpoint import load_model, pick_device
from .generate import generate_ids
from .published import ModelNotFound, find_model
from .tokenizers import END_OF_TEXT_ID, StreamDecoder, get_tokenizer


def format_prompt(instruction: str, input: str = "") -> str:
    """The Alpaca prompt style. The model only answers well in the exact format it was
    trained on, so training and answering both build their prompts here."""
    extra = f"\n\n### Input:\n{input}" if input else ""
    return (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{instruction}{extra}\n\n### Response:\n"
    )


def answer_ids(model, tokenizer, instruction, input="", max_new_tokens=128, temperature=0.0, top_k=None):
    """Yield the tokens of the answer. The model ends it by itself with <|endoftext|>."""
    prompt = tokenizer.encode(format_prompt(instruction, input))
    return generate_ids(model, prompt, max_new_tokens, temperature, top_k, eos_id=END_OF_TEXT_ID)


def answer(model, tokenizer, instruction: str, input: str = "", **options) -> str:
    return tokenizer.decode(list(answer_ids(model, tokenizer, instruction, input, **options))).strip()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Ask an instruction-tuned model something")
    p.add_argument("model", help='"assistant", or a file written by gpt2.finetune_instruct')
    p.add_argument("instruction")
    p.add_argument("--input", default="", help="the text the instruction is about")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-k", type=int, default=40)
    args = p.parse_args(argv)
    tokenizer = get_tokenizer()
    try:
        model = load_model(find_model(args.model), pick_device())
    except ModelNotFound as error:
        raise SystemExit(str(error))
    stream = StreamDecoder(tokenizer)
    for token in answer_ids(model, tokenizer, args.instruction, args.input,
                            args.max_new_tokens, args.temperature, args.top_k):
        print(stream.push(token), end="", flush=True)
    print(stream.flush())


if __name__ == "__main__":
    main()
