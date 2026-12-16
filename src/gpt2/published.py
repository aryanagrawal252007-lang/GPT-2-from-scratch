"""Find our trained models, downloading them if this computer does not have them yet.

    find_model("assistant")     what you trained yourself, else the published model
    find_model("runs/x/model.pt")     exactly this file

The published models are attached to a release on GitHub, because git itself cannot hold
files that large. published.json, written by gpt2.publish, lists them with fingerprints,
so a damaged or replaced file is refused.
"""

import json
import os
from pathlib import Path

from .data import download
from .pretrained import MODELS_DIR

REPO = os.environ.get("GPT2_REPO", "https://github.com/aryanagrawal252007-lang/GPT-2-from-scratch")
LIST = Path(__file__).with_name("published.json")

TRAINED = {"assistant": Path("runs/assistant/model.pt"), "spam": Path("runs/spam/model.pt")}
TRAIN_COMMANDS = {"assistant": "gpt2.finetune_instruct", "spam": "gpt2.finetune_spam"}


class ModelNotFound(Exception):
    pass


def find_model(name_or_path: str) -> Path:
    """The file of a model given by name ("assistant", "spam") or path."""
    if name_or_path not in TRAINED:
        if Path(name_or_path).is_file():
            return Path(name_or_path)
        raise ModelNotFound(f"{name_or_path!r} is neither a file nor one of {', '.join(TRAINED)}")
    if TRAINED[name_or_path].is_file():
        return TRAINED[name_or_path]

    advice = f"train it yourself with: python -m {TRAIN_COMMANDS[name_or_path]}"
    published = json.loads(LIST.read_text()) if LIST.exists() else {"files": {}}
    if name_or_path not in published["files"]:
        raise ModelNotFound(f"The {name_or_path} model is not published. You can {advice}")
    release = published["release"]
    file = published["files"][name_or_path]
    url = f"{REPO}/releases/download/{release}/{file['name']}"
    try:
        # A folder per release, so that an old download is never mistaken for a newer model
        return download(url, MODELS_DIR / release / file["name"], file["sha256"])
    except OSError as error:
        raise ModelNotFound(f"Could not download {url} ({error}). "
                            f"Check your connection, or {advice}") from error
