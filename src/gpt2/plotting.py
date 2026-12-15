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
    for key, label, color in (
        ("train_loss", "Training", TRAIN), ("val_loss", "Validation", VALIDATION)
    ):
        values = [h[key] for h in history]
        ax.plot(epochs, values, color=color, linewidth=2, solid_capstyle="round", label=label)
        ax.annotate(f"{label} {values[-1]:.2f}", (epochs[-1], values[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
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
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
