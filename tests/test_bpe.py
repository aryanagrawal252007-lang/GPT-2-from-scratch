"""Step 5: byte pair encoding from scratch, checked against OpenAI's implementation."""

import random

import pytest

from gpt2.bpe import BPETokenizer, merge
from gpt2.tokenizers import StreamDecoder, get_tokenizer

SAMPLES = [
    "", " ", "Hello, do you like tea? In the sunlit terraces", "Akwirw ier",
    "I'll say it's theirs, they've DON'T we're I'd", "x = [1, 22, 333]\n\tif x:\n        pass\n\n\n",
    "  leading, trailing  ", "naïve café 日本語 Привет हिन्दी العربية", "🤖🎉👨‍👩‍👧 e\u0301 \u00a0\u2028\u0085|",
    "<|endoftext|>", "broken \ud83d surrogate", "a" * 300,
]


@pytest.fixture(scope="module")
def gpt2():
    return BPETokenizer.gpt2()


def test_merge():
    assert merge([1, 2, 3, 1, 2], (1, 2), 9) == [9, 3, 9]
    assert merge([1, 1, 1], (1, 1), 9) == [9, 1]


def test_training_learns_the_textbook_example():
    """The classic worked example: aaabdaaabac -> Z=aa, Y=ab, X=ZY -> XdXac"""
    tok = BPETokenizer.train("aaabdaaabac", vocab_size=256 + 3 + 1)
    pieces = [tok.token_bytes[i] for i in tok.encode("aaabdaaabac")]
    assert pieces == [b"aaab", b"d", b"aaab", b"a", b"c"]


def test_training_prefers_frequent_words_and_handles_unseen_text():
    text = "the cat and the dog and the bird. " * 20 + "zebra"
    tok = BPETokenizer.train(text, vocab_size=300)
    assert len(tok.encode(" the")) == 1
    assert len(tok.encode("zebra")) > 1
    unseen = "Entirely new: 日本語 🤖"
    assert tok.decode(tok.encode(unseen)) == unseen


def test_training_counts_stay_exact():
    """The incremental bookkeeping must agree with recounting everything after each merge."""
    from collections import Counter

    from gpt2.bpe import BYTE_TO_ID, CHUNK

    rng = random.Random(0)
    text = " ".join("".join(rng.choices("abc", k=rng.randint(1, 9))) for _ in range(300))
    chunks = [[BYTE_TO_ID[b] for b in c.encode()] for c in CHUNK.findall(text)]
    expected = []
    for new_id in range(256, 256 + 40):
        counts = Counter(p for ids in chunks for p in zip(ids, ids[1:]))
        best = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))
        expected.append(best)
        chunks = [merge(ids, best, new_id) for ids in chunks]
    assert list(BPETokenizer.train(text, 256 + 40 + 1).merges) == expected


def test_save_and_load(tmp_path):
    tok = BPETokenizer.train("low lower lowest \n\n new newer é " * 10, vocab_size=290)
    tok.save(tmp_path / "merges.txt")
    loaded = BPETokenizer.load(tmp_path / "merges.txt")
    assert loaded.merges == tok.merges and loaded.token_bytes == tok.token_bytes


def test_gpt2_vocabulary_is_identical_to_tiktoken(gpt2):
    reference = get_tokenizer()._enc
    assert gpt2.vocab_size == reference.n_vocab == 50257
    assert gpt2.end_of_text_id == reference.eot_token == 50256
    assert all(gpt2.token_bytes[i] == reference.decode_single_token_bytes(i) for i in range(50257))


@pytest.mark.parametrize("text", SAMPLES)
def test_gpt2_ids_are_identical_to_tiktoken(gpt2, text):
    reference = get_tokenizer()
    for special in (False, True):
        ids = gpt2.encode(text, allow_special=special)
        assert ids == reference.encode(text, allow_special=special)
        assert gpt2.decode(ids) == reference.decode(ids)


def test_gpt2_ids_are_identical_on_random_unicode(gpt2):
    reference, rng = get_tokenizer(), random.Random(1)
    blocks = [(32, 126), (9, 13), (0xA0, 0x24F), (0x400, 0x4FF), (0x900, 0x97F),
              (0x2000, 0x206F), (0x4E00, 0x4FFF), (0x1F300, 0x1F6FF)]
    for _ in range(500):
        text = "".join(chr(rng.randint(*rng.choice(blocks))) for _ in range(rng.randint(1, 60)))
        ids = gpt2.encode(text)
        assert ids == reference.encode(text)
        assert gpt2.decode(ids) == text


def test_works_with_stream_decoder(gpt2):
    stream, text = StreamDecoder(gpt2), "ok 🤖 日本"
    assert "".join(stream.push(i) for i in gpt2.encode(text)) + stream.flush() == text
