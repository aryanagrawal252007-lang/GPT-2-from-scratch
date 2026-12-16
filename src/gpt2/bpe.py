
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

import regex  # like the built-in `re`, plus \p{L} for "a letter in any language"

from .data import DATA_DIR, download
from .tokenizers import END_OF_TEXT

GPT2_MERGES_URL = "https://huggingface.co/openai-community/gpt2/resolve/main/merges.txt"

# GPT-2 first cuts text into chunks, and merges never cross a chunk border. Otherwise it
# would learn tokens such as "dog." and "dog!" separately. The alternatives are, in order:
# contractions | letters | digits | other symbols (each with an optional leading space)
# | trailing whitespace | any whitespace
CHUNK = regex.compile(
    r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)

Pair = tuple[int, int]


def _printable_bytes() -> dict[int, str]:
    """Give each of the 256 bytes a visible character, in GPT-2's order.

    Merge files are plain text, so a space or newline byte needs a stand-in: a space is
    written as "Ġ". The order matters too, because byte number i in it gets token ID i.
    """
    visible = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1),
               *range(ord("®"), ord("ÿ") + 1)]
    table = {b: chr(b) for b in visible}
    hidden = (b for b in range(256) if b not in table)
    table.update({b: chr(256 + i) for i, b in enumerate(hidden)})
    return table


BYTE_TO_CHAR = _printable_bytes()
BYTE_TO_ID = {b: i for i, b in enumerate(BYTE_TO_CHAR)}


def merge(ids: list[int], pair: Pair, new_id: int) -> list[int]:
    """Replace every occurrence of `pair`: merge([1, 2, 3, 1, 2], (1, 2), 9) = [9, 3, 9]"""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, merges: list[Pair]):
        """`merges` in the order they were learned. Merge number i creates token 256 + i."""
        self.merges = {pair: 256 + i for i, pair in enumerate(merges)}
        self.token_bytes = [bytes([b]) for b in BYTE_TO_ID]
        for left, right in merges:
            self.token_bytes.append(self.token_bytes[left] + self.token_bytes[right])
        self.end_of_text_id = len(self.token_bytes)
        self.token_bytes.append(END_OF_TEXT.encode())
        self._chunk_cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.token_bytes)

    # --- learning ---------------------------------------------------------------------

    @classmethod
    def train(cls, text: str, vocab_size: int) -> "BPETokenizer":
        """Learn merges from `text`. May stop early if no pair occurs twice any more."""
        n_merges = vocab_size - 256 - 1  # minus the single bytes and <|endoftext|>
        if n_merges < 0:
            raise ValueError("vocab_size must be at least 257")

        # Count each distinct chunk once: " the" may occur thousands of times, but its
        # pairs only have to be found once and multiplied by that count.
        counts = Counter()
        for document in text.split(END_OF_TEXT):
            counts.update(CHUNK.findall(document))
        chunks = [[BYTE_TO_ID[b] for b in chunk.encode("utf-8", "replace")] for chunk in counts]
        frequency = list(counts.values())

        pair_counts: Counter[Pair] = Counter()
        chunks_with: dict[Pair, set[int]] = defaultdict(set)
        for c, ids in enumerate(chunks):
            for pair in zip(ids, ids[1:]):
                pair_counts[pair] += frequency[c]
                chunks_with[pair].add(c)

        merges: list[Pair] = []
        while len(merges) < n_merges and pair_counts:
            # Most frequent pair; ties go to the lowest IDs so results are repeatable
            best = max(pair_counts, key=lambda p: (pair_counts[p], -p[0], -p[1]))
            if pair_counts[best] < 2:
                break
            new_id = 256 + len(merges)
            merges.append(best)
            # Only chunks containing this pair change, so only their counts are updated
            for c in list(chunks_with[best]):
                old, new = chunks[c], merge(chunks[c], best, new_id)
                for pair in zip(old, old[1:]):
                    pair_counts[pair] -= frequency[c]
                    chunks_with[pair].discard(c)
                for pair in zip(new, new[1:]):
                    pair_counts[pair] += frequency[c]
                    chunks_with[pair].add(c)
                chunks[c] = new
            del pair_counts[best], chunks_with[best]
        return cls(merges)

    # --- using ------------------------------------------------------------------------

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        """Text to IDs. See GPT2Tokenizer.encode for what `allow_special` protects."""
        if not allow_special:
            return self._encode_ordinary(text)
        ids: list[int] = []
        for i, document in enumerate(text.split(END_OF_TEXT)):
            if i > 0:
                ids.append(self.end_of_text_id)
            ids += self._encode_ordinary(document)
        return ids

    def _encode_ordinary(self, text: str) -> list[int]:
        # Repair broken characters (lone surrogates), which can arrive in JSON input
        text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
        ids: list[int] = []
        for chunk in CHUNK.findall(text):
            ids += self._encode_chunk(chunk)
        return ids

    def merge_steps(self, chunk: str) -> Iterator[list[int]]:
        """Yield the IDs of one chunk: first its single bytes, then after every merge."""
        ids = [BYTE_TO_ID[b] for b in chunk.encode("utf-8")]
        yield ids
        while len(ids) > 1:
            # Replay the merges in the order they were learned: lowest new ID first
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break  # nothing left to merge
            ids = merge(ids, pair, self.merges[pair])
            yield ids

    def _encode_chunk(self, chunk: str) -> list[int]:
        if chunk in self._chunk_cache:
            return self._chunk_cache[chunk]
        *_, ids = self.merge_steps(chunk)
        if len(self._chunk_cache) < 50_000:  # bounded, so odd input cannot fill memory
            self._chunk_cache[chunk] = ids
        return ids

    def decode(self, ids: list[int]) -> str:
        # Join the bytes before decoding: one character may be spread over several tokens
        return b"".join(self.token_bytes[i] for i in ids).decode("utf-8", "replace")

    # --- files: the same plain-text format GPT-2 uses, one "left right" merge per line ---

    def save(self, path: str | Path) -> None:
        def show(token_id):
            return "".join(BYTE_TO_CHAR[b] for b in self.token_bytes[token_id])

        lines = ["#version: 0.2"] + [f"{show(a)} {show(b)}" for a, b in self.merges]
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        # Split on "\n" only: splitlines() also splits on characters that occur in tokens
        lines = Path(path).read_text(encoding="utf-8").split("\n")
        ids = {char: i for i, char in enumerate(BYTE_TO_CHAR.values())}
        merges = []
        for line in lines[1:]:  # the first line is a version comment
            if line:
                left, right = line.split(" ")
                merges.append((ids[left], ids[right]))
                ids[left + right] = 256 + len(merges) - 1
        return cls(merges)

    @classmethod
    def gpt2(cls) -> "BPETokenizer":
        """The 50,000 merges OpenAI learned for GPT-2 (a 456 KB download, kept on disk)."""
        return cls.load(download(GPT2_MERGES_URL, DATA_DIR / "gpt2-merges.txt"))
