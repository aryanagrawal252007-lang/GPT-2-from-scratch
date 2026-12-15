"""Text <-> token IDs (ch. 2.2 to 2.5)."""

import re
from functools import lru_cache

import tiktoken
import torch

END_OF_TEXT = "<|endoftext|>"
END_OF_TEXT_ID = 50256
UNKNOWN = "<|unk|>"

_SPLIT = re.compile(r'([,.:;?_!"()\']|--|\s)')


def split_words(text: str) -> list[str]:
    return [t.strip() for t in _SPLIT.split(text) if t.strip()]


class SimpleTokenizerV1:
    """One ID per distinct word. Raises KeyError on a word it has never seen."""

    def __init__(self, vocab: dict[str, int]):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    @classmethod
    def from_text(cls, text: str):
        return cls({tok: i for i, tok in enumerate(sorted(set(split_words(text))))})

    def encode(self, text: str) -> list[int]:
        return [self.str_to_int[t] for t in split_words(text)]

    def decode(self, ids: list[int]) -> str:
        text = " ".join(self.int_to_str[i] for i in ids)
        return re.sub(r'\s+([,.:;?!"()\'])', r"\1", text)


class SimpleTokenizerV2(SimpleTokenizerV1):
    """Adds <|unk|> for unseen words and <|endoftext|> to separate documents."""

    @classmethod
    def from_text(cls, text: str):
        tokens = sorted(set(split_words(text))) + [END_OF_TEXT, UNKNOWN]
        return cls({tok: i for i, tok in enumerate(tokens)})

    def encode(self, text: str) -> list[int]:
        unknown = self.str_to_int[UNKNOWN]
        return [self.str_to_int.get(t, unknown) for t in split_words(text)]


class GPT2Tokenizer:
    """GPT-2's byte pair encoding: unseen words become smaller known pieces."""

    def __init__(self):
        self._enc = tiktoken.get_encoding("gpt2")

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        """Text to IDs.

        With `allow_special=False` a literal "<|endoftext|>" is treated as ordinary
        characters. That is what we want for text typed by users: otherwise anyone
        could inject the token that tells the model "the document ends here".
        """
        if allow_special:
            return self._enc.encode(text, allowed_special={END_OF_TEXT})
        return self._enc.encode_ordinary(text)

    def decode(self, ids: list[int]) -> str:
        return self._enc.decode(ids)


@lru_cache(maxsize=1)
def get_tokenizer() -> GPT2Tokenizer:
    return GPT2Tokenizer()


def text_to_token_ids(text: str, tokenizer) -> torch.Tensor:
    return torch.tensor(tokenizer.encode(text)).unsqueeze(0)  # adds the batch dimension


def token_ids_to_text(ids: torch.Tensor, tokenizer) -> str:
    return tokenizer.decode(ids.flatten().tolist())


class StreamDecoder:
    """Turns IDs into text one token at a time.

    One character (an emoji, say) can span several tokens. Decoding each token alone
    would print broken characters, so incomplete ones are held back until they finish.
    """

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self._pending: list[int] = []

    def push(self, token_id: int) -> str:
        self._pending.append(token_id)
        text = self._tokenizer.decode(self._pending)
        # A character is at most 4 bytes, so 4+ pending tokens can never complete.
        if text.endswith("�") and len(self._pending) < 4:
            return ""
        self._pending.clear()
        return text

    def flush(self) -> str:
        text = self._tokenizer.decode(self._pending) if self._pending else ""
        self._pending.clear()
        return text
