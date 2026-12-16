"""Look inside the model while it reads a sentence, from text to the next word.

    python -m gpt2.explore "The capital of France is"
    python -m gpt2.explore "The capital of France is" --part attention --layer 5 --head 12
    python -m gpt2.explore "The capital of France is" --model gpt2-small
"""

import argparse
import sys
import textwrap
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .bpe import CHUNK, BPETokenizer
from .checkpoint import load_model, pick_device
from .generate import generate_ids
from .model import GPTModel, count_parameters
from .pretrained import WEIGHTS, load_gpt2
from .published import ModelNotFound, find_model
from .tokenizers import END_OF_TEXT_ID, get_tokenizer

MAX_TOKENS = 60  # longer texts work, but their tables are unreadable
MAX_COLUMNS = 12  # tokens shown in the attention table
MAX_STEPS = 12  # merges shown for one word
WIDTH = 88


@dataclass
class Trace:
    """Everything one forward pass computed on the way to its answer."""

    attention: torch.Tensor  # (layers, heads, tokens, tokens): who looks at whom, rows sum to 1
    hidden: torch.Tensor  # (layers, tokens, emb_dim): the vectors after every block
    logits: torch.Tensor  # (tokens, vocab_size)


def attention_weights(att, x: torch.Tensor) -> torch.Tensor:
    """The attention pattern of one layer: softmax(Q @ K^T / sqrt(head_dim)).

    The model itself uses PyTorch's fused version, which never shows this table.
    """
    queries, keys = att._split_heads(att.W_query(x)), att._split_heads(att.W_key(x))
    scores = queries @ keys.transpose(-1, -2) / att.head_dim**0.5
    n = x.shape[1]
    future = torch.ones(n, n, dtype=torch.bool, device=x.device).triu(1)
    return torch.softmax(scores.masked_fill(future, -torch.inf), dim=-1)


@torch.inference_mode()
def trace(model: GPTModel, ids: list[int]) -> Trace:
    """Run the model once and record what passes through every block."""
    attention, hidden = [], []
    hooks = []
    for block in model.trf_blocks:
        hooks.append(block.att.register_forward_pre_hook(
            lambda att, args: attention.append(attention_weights(att, args[0])[0])))
        hooks.append(block.register_forward_hook(lambda _block, _args, out: hidden.append(out[0])))
    try:
        logits = model(torch.tensor([ids], device=model.device))[0]
    finally:
        for hook in hooks:
            hook.remove()
    return Trace(torch.stack(attention), torch.stack(hidden), logits)


# ---- printing helpers ----


def title(number: int, text: str) -> None:
    print(f"\n{'=' * WIDTH}\n{number}. {text}\n{'=' * WIDTH}")


def explain(text: str, last: bool = False) -> None:
    print("\n" + textwrap.fill(" ".join(text.split()), WIDTH) + ("" if last else "\n"))


def bar(share: float, width: int = 30) -> str:
    return "█" * round(share * width) or ("▏" if share > 0 else "")


def show(token_id: int) -> str:
    """A token in quotes, because most words include the space before them."""
    return repr(get_tokenizer().decode([token_id]))


def top_tokens(logits: torch.Tensor, k: int) -> list[tuple[int, float]]:
    best = torch.softmax(logits.float(), dim=-1).topk(k)
    return list(zip(best.indices.tolist(), best.values.tolist()))


# ---- the parts, in the order in which data flows through the model ----


class Explorer:
    def __init__(self, model: GPTModel, text: str, layer: int | None = None, head: int | None = None):
        self.model = model.eval()
        self.text = text
        self.tokenizer = get_tokenizer()
        self.ids = self.tokenizer.encode(text)
        self.words = [show(i) for i in self.ids]
        self.layer, self.head = layer, head  # counted from 1, None = choose
        self.trace = trace(model, self.ids)

    def tokens(self) -> None:
        explain("""The model cannot read letters. The text is cut into tokens, common pieces of text
            that each have a number. Most tokens include the space in front of the word.""")
        for start in range(0, len(self.ids), 6):
            row = range(start, min(start + 6, len(self.ids)))
            width = [max(len(self.words[i]), 5) for i in row]
            print("  " + "  ".join(self.words[i].ljust(w) for i, w in zip(row, width)))
            print("  " + "  ".join(str(self.ids[i]).ljust(w) for i, w in zip(row, width)) + "\n")
        print(f"  {len(self.text)} characters became {len(self.ids)} token{'s' * (len(self.ids) > 1)}, "
              f"out of {self.model.cfg.vocab_size:,} possible ones.")
        if any("�" in word for word in self.words):
            print("  � is part of a character. Many outside the English alphabet take several tokens.")

        try:
            bpe = BPETokenizer.gpt2()
        except OSError:
            return  # offline: the list of merges could not be downloaded
        steps, chunk = max(((list(bpe.merge_steps(c)), c) for c in set(CHUNK.findall(self.text))),
                           key=lambda pair: (len(pair[0]), pair[1]))
        if len(steps) == 1:
            return
        explain(f"""How {chunk!r} was put together. Byte pair encoding starts with single characters
            and keeps joining the pair that it learned to join first, until none is left:""")
        for number, ids in enumerate(steps):
            if len(steps) > MAX_STEPS and number == 3:
                print(f"  ... {len(steps) - MAX_STEPS} more steps ...")
            if len(steps) <= MAX_STEPS or number < 3 or number >= len(steps) - MAX_STEPS + 3:
                line = " | ".join(bpe.decode([i]).replace(" ", "_") for i in ids)
                print("  " + (line if len(line) <= WIDTH else line[: WIDTH - 4] + " ..."))

    def embeddings(self) -> None:
        cfg, table = self.model.cfg, self.model.tok_emb.weight.detach()
        explain(f"""Every token number is replaced by a list of {cfg.emb_dim} learned numbers, its
            embedding. A second list, which depends on the place in the sentence, is added, because
            otherwise the model could not tell "dog bites man" from "man bites dog".""")

        def numbers(v):
            return " ".join(f"{x:6.2f}" for x in v[:6].tolist()) + "  ..."

        i = len(self.ids) - 1
        token, place = table[self.ids[i]], self.model.pos_emb.weight[i].detach()
        print(f"  the token {self.words[i]:<14} {numbers(token)}")
        print(f"  {'+ place number ' + str(i + 1):<24} {numbers(place)}")
        print(f"  {'= what block 1 receives':<24} {numbers(token + place)}")

        explain("""Nobody told the model what words mean. During training, tokens that are used alike
            ended up with similar numbers. The closest ones to tokens of your text:""")
        normalized = F.normalize(table, dim=-1)
        # Whole words (they start with a space) before fragments. High numbers are rarer
        # tokens, which are more interesting than "the"
        words = sorted({i for i in self.ids if self.tokenizer.decode([i])[1:].isalpha()},
                       key=lambda i: (self.tokenizer.decode([i])[0] == " ", i), reverse=True)
        for token_id in words[:4] or self.ids[:1]:
            own = self.tokenizer.decode([token_id]).strip().lower()
            similar = []
            for other in (normalized @ normalized[token_id]).topk(40).indices.tolist():
                word = self.tokenizer.decode([other]).strip()
                if word.isalpha() and word.lower() != own and word.lower() not in [s.lower() for s in similar]:
                    similar.append(word)  # skips "France" and " FRANCE" next to " France"
            print(f"  {show(token_id):<16} {', '.join(similar[:6])}")

    def layers(self) -> None:
        model, cfg = self.model, self.model.cfg
        n, d, total = len(self.ids), cfg.emb_dim, count_parameters(model)
        outputs = cfg.num_classes or cfg.vocab_size
        explain(f"""The whole model: {cfg.n_layers} identical blocks between an input and an output
            table. Attention lets tokens exchange information, and feed-forward digests what each
            token received. Parameters are the numbers that were learned during training.""")
        block = model.trf_blocks[0]
        rows = [
            ("Token embedding", f"{cfg.vocab_size:,} tokens x {d}", count_parameters(model.tok_emb)),
            ("Position embedding", f"{cfg.context_length:,} places x {d}", count_parameters(model.pos_emb)),
            (f"{cfg.n_layers} x transformer block", "", cfg.n_layers * count_parameters(block)),
            ("    layer norm", "", cfg.n_layers * count_parameters(block.norm1)),
            ("    attention", f"{cfg.n_heads} heads x {d // cfg.n_heads}", cfg.n_layers * count_parameters(block.att)),
            ("    layer norm", "", cfg.n_layers * count_parameters(block.norm2)),
            ("    feed-forward", f"{d} -> {4 * d} -> {d}", cfg.n_layers * count_parameters(block.ff)),
            ("Final layer norm", "", count_parameters(model.final_norm)),
            ("Output layer", "reuses the token embedding" if cfg.tie_weights else f"{d} -> {outputs:,}",
             0 if cfg.tie_weights else count_parameters(model.out_head)),
        ]
        print(f"  {'part':<26}{'size':<28}{'parameters':>12}")
        for name, size, count in rows:
            inside = name.startswith(" ")  # already counted in the line of the block
            print(f"  {name:<26}{size:<28}{count:>12,}  {'' if inside else bar(count / total, 15)}")
        print(f"  {'total':<54}{total:>12,}  = {total * 4 / 1e6:,.0f} MB of memory")

        explain("The shape of your text on its way through:")
        print(f"  {n} tokens  ->  {n} x {d} numbers  ->  {cfg.n_layers} blocks, still {n} x {d}"
              f"  ->  {n} x {outputs:,} scores")

    def attention(self) -> None:
        explain("""In every block, each token collects information from itself and the tokens before it. A head is one
            way of looking, and each head divides 100% of its attention. Tokens never see what comes
            after them, so the upper right of the table below stays empty.""")
        weights, n = self.trace.attention, len(self.ids)
        n_layers, n_heads = weights.shape[:2]
        if n == 1:
            print("  A single token can only look at itself. Try a longer text.")
            return

        print(f"  Which head of the last token, {self.words[-1]}, looks most at each other token?\n")
        strongest = [(*divmod(int(weights[:, :, -1, j].argmax()), n_heads),
                      float(weights[:, :, -1, j].max())) for j in range(n - 1)]
        for j in sorted(sorted(range(n - 1), key=lambda j: -strongest[j][2])[:MAX_COLUMNS]):
            layer, head, share = strongest[j]
            print(f"  {self.words[j]:<16} block {layer + 1:>2}, head {head + 1:>2}  {share:>4.0%}  {bar(share)}")

        layer, head = self.choose_head()
        shown = [0, *range(max(1, n - MAX_COLUMNS + 1), n)]  # the first token and the newest ones
        print(f"\n  Block {layer + 1}, head {head + 1}. Each row shows where that token looks, in percent:\n")
        print(" " * 22 + "".join(f"{j + 1:>5}" for j in shown))
        for i in shown:
            cells = []
            for j in shown:
                share = round(100 * float(weights[layer, head, i, j]))
                cells.append("     " if j > i else f"{share or '.':>5}")
            print(f"  {i + 1:>3} {self.words[i][:15]:<15} " + "".join(cells))
        to_first = float(weights[:, :, 1:, 0].mean())
        explain(f"""On average, {to_first:.0%} of all attention goes to the first token. That is common
            in GPT models: heads look there when they find nothing that matters to them. Choose another
            head with --layer 1 to {n_layers} and --head 1 to {n_heads}.""", last=True)

    def choose_head(self) -> tuple[int, int]:
        """The head asked for, or the one that picks out tokens further back most clearly.

        The first token, the token itself and its neighbour attract many heads all the time,
        so looking hard at any other one is a sign that the head found something in this text.
        """
        weights = self.trace.attention
        n_heads = weights.shape[1]
        further_back = weights.tril(-2)[..., 1:].amax(dim=-1).mean(dim=-1)
        if self.layer:
            further_back[[i for i in range(len(weights)) if i != self.layer - 1]] = -1
        if self.head:
            further_back[:, [i for i in range(n_heads) if i != self.head - 1]] = -1
        return divmod(int(further_back.argmax()), n_heads)

    def thinking(self) -> None:
        explain(f"""Each block improves the model's idea of what comes next. Here we stop after every
            block and read out the three best guesses for the token after {self.words[-1]}:""")
        with torch.inference_mode():
            for number, vectors in enumerate(self.trace.hidden, start=1):
                scores = self.model.out_head(self.model.final_norm(vectors[-1]))
                guesses = "".join(f"{show(i):<16}{p:>4.0%}    " for i, p in top_tokens(scores, 3))
                print(f"  after block {number:>2}   {guesses}".rstrip())
        explain("""Early blocks often guess words that merely fit the grammar, and the meaning
            arrives in later ones. The last block makes the final decision.""", last=True)

    def surprise(self) -> None:
        explain("""The model predicts the next token at every place, not only at the end. This is also
            how it was trained: the smaller the chance it gave to the real token, the larger the
            correction. How well did it guess your text?""")
        if len(self.ids) == 1:
            print("  There is nothing to guess in a single token. Try a longer text.")
            return
        print(f"  {'real token':<18}{'its chance':>10}   {'rank':>6}   the model's favourite")
        chances = torch.softmax(self.trace.logits[:-1].float(), dim=-1)
        losses = []
        for before, real in zip(chances, self.ids[1:]):
            rank = int((before > before[real]).sum()) + 1
            favourite = int(before.argmax())
            losses.append(-float(before[real].log()))
            print(f"  {show(real):<18}{float(before[real]):>10.2%}   {rank:>6,}   "
                  f"{show(favourite)} {float(before.max()):.0%}")
        loss = sum(losses) / len(losses)
        print(f"\n  Average loss {loss:.2f}: like choosing between {torch.tensor(loss).exp():,.0f} equally "
              f"likely tokens each time.\n  Without any training it would be {self.model.cfg.vocab_size:,}.")

    def answer(self) -> None:
        logits = self.trace.logits[-1]
        explain(f"The final scores, turned into chances. What comes after {self.words[-1]}?")
        best = top_tokens(logits, 8)
        for token_id, p in best:
            print(f"  {show(token_id):<18}{p:>6.1%}  {bar(p, 40)}")

        explain("""Temperature decides how daring the choice is. Low: nearly always the favourite.
            High: unlikely tokens get a real chance.""")
        print(f"  {'temperature':<14}" + "".join(f"{show(i):<14}" for i, _ in best[:4]))
        for temperature in (0.5, 1.0, 1.5):
            p = torch.softmax(logits.float() / temperature, dim=-1)
            print(f"  {temperature:<14}" + "".join(f"{float(p[i]):<14.1%}" for i, _ in best[:4]))

        explain("""To write, the model chooses a token, adds it to the text and starts again. It
            writes what sounds likely, which is not always true.""")
        for label, options in (("always the favourite", {}),
                               ("temperature 0.8", {"temperature": 0.8, "top_k": 40})):
            new = list(generate_ids(self.model, self.ids, 20, eos_id=END_OF_TEXT_ID, **options))
            line = f"{label + ':':<22} {self.text}[{self.tokenizer.decode(new)}]"
            print(textwrap.fill(" ".join(line.split()), WIDTH, initial_indent="  ", subsequent_indent="      "))


PARTS = {
    "tokens": "From text to tokens",
    "embeddings": "From tokens to numbers",
    "layers": "What the model is made of",
    "attention": "Which tokens look at which",
    "thinking": "How the guess develops, block by block",
    "surprise": "How well the model predicts your text",
    "answer": "Choosing the next token",
}
NEEDS_LANGUAGE_MODEL = ("thinking", "surprise", "answer")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(
        description="Look inside the model while it reads a sentence",
        epilog="parts: " + "; ".join(f"{name} = {text}" for name, text in PARTS.items()))
    p.add_argument("text", nargs="?", default="The capital of France is",
                   help="best without the last word, so that the model has something to guess")
    p.add_argument("--model", default="assistant", help='"assistant", "gpt2-small" or a model file')
    p.add_argument("--part", nargs="+", choices=PARTS, metavar="PART", help="show only these parts")
    p.add_argument("--layer", type=int, help="block for the attention table, from 1")
    p.add_argument("--head", type=int, help="head for the attention table, from 1")
    p.add_argument("--seed", type=int, default=2, help="changes the text written at temperature 0.8")
    args = p.parse_args(argv)

    n_tokens = len(get_tokenizer().encode(args.text))
    if not 1 <= n_tokens <= MAX_TOKENS:
        raise SystemExit(f"The text has {n_tokens} tokens, please use 1 to {MAX_TOKENS}")
    try:
        if args.model in WEIGHTS:
            model = load_gpt2(args.model, pick_device())
        else:
            model = load_model(find_model(args.model), pick_device())
    except ModelNotFound as error:
        raise SystemExit(f"{error}\nThe original by OpenAI works too (0.5 GB): --model gpt2-small")
    for name, value, largest in (("--layer", args.layer, model.cfg.n_layers),
                                 ("--head", args.head, model.cfg.n_heads)):
        if value is not None and not 1 <= value <= largest:
            raise SystemExit(f"{name} must be between 1 and {largest}")

    parts = args.part or list(PARTS)
    if model.cfg.num_classes is not None:
        parts = [part for part in parts if part not in NEEDS_LANGUAGE_MODEL]
        print("This model sorts texts instead of writing them, so the parts about guessing the next "
              "token are left out.")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # old Windows consoles lack some characters
    torch.manual_seed(args.seed)
    explorer = Explorer(model, args.text, args.layer, args.head)
    print(f"\nModel: {args.model}    Text: {args.text}")
    for number, (part, text) in enumerate(PARTS.items(), start=1):
        if part in parts:
            title(number, text)
            getattr(explorer, part)()


if __name__ == "__main__":
    main()
