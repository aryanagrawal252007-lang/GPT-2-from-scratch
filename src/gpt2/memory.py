"""Refuse to start a job that would fill the computer's memory.

When Linux runs out of RAM it kills programs to recover, and not always the one at fault.
"""

from pathlib import Path


def available_gb(meminfo: Path = Path("/proc/meminfo")) -> float | None:
    """RAM that programs can still use, or None where this file does not exist."""
    if not meminfo.exists():
        return None
    for line in meminfo.read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1e6  # the file counts in kB
    return None


def require_memory(needed_gb: float, reserve_gb: float = 0.8) -> None:
    """Stop with a clear message unless `needed_gb` fits and some is left for the system."""
    free = available_gb()
    if free is not None and free < needed_gb + reserve_gb:
        raise SystemExit(
            f"Not enough free memory: this needs about {needed_gb:.1f} GB plus {reserve_gb} GB of "
            f"headroom, but only {free:.1f} GB is free. Close some programs (browsers use a "
            "lot) and try again, or add --ignore-memory to start anyway.")
