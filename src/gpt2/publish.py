"""Prepare trained models for a release on GitHub, so that others can download them.

    python -m gpt2.publish assistant --release models-v1

This writes the files to upload, and their fingerprints to published.json. It uploads
nothing. Use a new release name for every new set of models: people who already have
the old files keep a matching pair of code and models.
"""

import argparse
import hashlib
import json
from pathlib import Path

from .checkpoint import export_model
from .published import LIST, REPO, TRAINED


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Prepare trained models for a GitHub release")
    p.add_argument("models", nargs="+", choices=TRAINED, metavar="model", help=" or ".join(TRAINED))
    p.add_argument("--release", default="models-v1", help="name (tag) of the GitHub release")
    p.add_argument("--out", type=Path, default=Path("dist"))
    args = p.parse_args(argv)
    for name in args.models:
        if not TRAINED[name].is_file():
            raise SystemExit(f"{TRAINED[name]} does not exist: train this model first")

    files = {}
    for name in args.models:
        path = args.out / args.release / f"{name}.safetensors"
        export_model(TRAINED[name], path)
        files[name] = {"name": path.name, "sha256": sha256(path)}
        print(f"{path}  {path.stat().st_size / 1e6:.0f} MB")
    LIST.write_text(json.dumps({"release": args.release, "files": files}, indent=2) + "\n")
    print(f"\nWrote {LIST}\nNow create the release and attach the files above:\n"
          f"  {REPO}/releases/new?tag={args.release}\nThen commit published.json.")


if __name__ == "__main__":
    main()
