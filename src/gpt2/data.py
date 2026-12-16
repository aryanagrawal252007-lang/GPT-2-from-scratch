"""Downloads, and the sliding-window dataset for pretraining (ch. 2.6)."""

import hashlib
import os
import urllib.request
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

DATA_DIR = Path(os.environ.get("GPT2_DATA_DIR", "data"))
_BOOK_REPO = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main"

VERDICT_URL = f"{_BOOK_REPO}/ch02/01_main-chapter-code/the-verdict.txt"
INSTRUCTIONS_URL = f"{_BOOK_REPO}/ch07/01_main-chapter-code/instruction-data.json"
SMS_SPAM_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"


def download(url: str, dest: Path, sha256: str | None = None) -> Path:
    """Fetch a file once. A partial download never ends up at `dest`, and neither does a
    file that differs from the one whose `sha256` fingerprint we know."""
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as out:
        expected = int(response.headers.get("Content-Length") or 0)
        done, fingerprint = 0, hashlib.sha256()
        while chunk := response.read(1 << 20):
            out.write(chunk)
            fingerprint.update(chunk)
            done += len(chunk)
            if expected > 50e6:
                print(f"\r{dest.name}: {done / 1e6:.0f}/{expected / 1e6:.0f} MB", end="", flush=True)
    if expected > 50e6:
        print()
    if expected and done != expected:
        partial.unlink()
        raise OSError(f"{url}: got {done} of {expected} bytes")
    if sha256 and fingerprint.hexdigest() != sha256:
        partial.unlink()
        raise OSError(f"{url}: the file is damaged or was replaced, so it was deleted")
    partial.rename(dest)
    return dest


class GPTDataset(Dataset):
    """Windows of `max_length` tokens. Each target is its input shifted by one token,
    so a single window teaches `max_length` next-token predictions at once."""

    def __init__(self, token_ids: list[int], max_length: int, stride: int):
        self.ids = torch.tensor(token_ids, dtype=torch.long)
        self.max_length = max_length
        self.starts = range(0, len(token_ids) - max_length, stride)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, i: int):
        s = self.starts[i]
        return self.ids[s : s + self.max_length], self.ids[s + 1 : s + self.max_length + 1]


def create_dataloader(
    text: str, tokenizer, batch_size=4, max_length=256, stride=128, shuffle=True, drop_last=True
) -> DataLoader:
    dataset = GPTDataset(tokenizer.encode(text, allow_special=True), max_length, stride)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
