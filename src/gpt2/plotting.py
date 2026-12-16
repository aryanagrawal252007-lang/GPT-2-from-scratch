"""Loss curves. Needs matplotlib, from the `train` extra."""

from pathlib import Path

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
TRAIN, VALIDATION = "#257de0", "#f47230"


def plot_losses(history: list[dict], path: str | Path) -> None:
    import matplotlib

    matplotlib.use("Agg")  # draw to a file, no window needed
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ends = []
    for key, label, color in (
        ("train_loss", "Training", TRAIN), ("val_loss", "Validation", VALIDATION)
    ):
        values = [h[key] for h in history]
        ax.plot(epochs, values, color=color, linewidth=2, solid_capstyle="round", label=label)
        ends.append((values[-1], label))
    ax.set_title("Loss during training", loc="left", color=INK, fontsize=11)
    ax.set_xlabel("Epoch", color=MUTED)
    ax.set_ylabel("Cross entropy loss", color=MUTED)
    ax.set_ylim(bottom=0)
    ax.margins(x=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9)

    # Name each line at its end, pushing the two names apart if the lines finish close
    (low, _), (high, _) = sorted(ends)
    gap = (ax.transData.transform((0, high)) - ax.transData.transform((0, low)))[1] * 72 / fig.dpi
    push = max(0, 13 - gap) / 2
    for (value, label), offset in zip(sorted(ends), (-push, push)):
        ax.annotate(f"{label} {value:.2f}", (epochs[-1], value), xytext=(8, offset),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
