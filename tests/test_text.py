"""Step 1: tokenizers and the sliding-window dataset."""

import pytest

from gpt2.data import GPTDataset
from gpt2.tokenizers import SimpleTokenizerV1, SimpleTokenizerV2, StreamDecoder, get_tokenizer


def test_simple_tokenizers():
    text = "Hello, world. Is this-- a test?"
    v1 = SimpleTokenizerV1.from_text(text)
    assert v1.decode(v1.encode("Hello, world.")) == "Hello, world."
    with pytest.raises(KeyError):
        v1.encode("palace")
    v2 = SimpleTokenizerV2.from_text(text)
    assert v2.decode(v2.encode("Hello palace")) == "Hello <|unk|>"


def test_bpe_matches_book():
    tok = get_tokenizer()
    text = "Hello, do you like tea? <|endoftext|> In the sunlit terraces"
    ids = tok.encode(text, allow_special=True)
    assert ids[:9] == [15496, 11, 466, 345, 588, 8887, 30, 220, 50256]
    assert tok.decode(tok.encode("Akwirw ier")) == "Akwirw ier"


def test_user_text_cannot_inject_end_of_text():
    ids = get_tokenizer().encode("hi <|endoftext|>")
    assert 50256 not in ids


def test_stream_decoder_never_splits_characters():
    tok, text = get_tokenizer(), "naïve 🤖🎉 日本語 done"
    stream = StreamDecoder(tok)
    pieces = [stream.push(i) for i in tok.encode(text)] + [stream.flush()]
    assert "".join(pieces) == text
    assert not any("�" in p for p in pieces)


def test_dataset_targets_are_shifted_inputs():
    ds = GPTDataset(list(range(20)), max_length=4, stride=4)
    x, y = ds[1]
    assert x.tolist() == [4, 5, 6, 7] and y.tolist() == [5, 6, 7, 8]
    assert all(len(y) == 4 for _, y in (ds[i] for i in range(len(ds))))
