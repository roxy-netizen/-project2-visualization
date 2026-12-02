"""Task #4 extension: replay the 301 saved classifier states without retraining.

The saved states in ``data/learning_states.npz`` are the softmax weights of a
three-class classifier on the petal plane, recorded once per epoch together
with the accuracy history in ``data/learning_history.csv``.  Replaying them
answers a question the six required figures cannot: *how* the decision regions
in Task #1 came into being, and when the model starts to overfit.

Outputs (written next to the six core figures)
---------------------------------------------
``outputs/learning_replay.png``    six snapshots of the same classifier,
                                   epoch 0 -> 300, on one fixed grid
``outputs/learning_accuracy.png``  train/validation accuracy per epoch with
                                   the snapshot epochs marked
``outputs/learning_replay.gif``    the full replay as an animation

Run with::

    python extension.py
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from PIL import Image

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import draw_frame, SPECIES, SPECIES_RGB

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
DATA = ROOT / "data"

SNAPSHOTS = (0, 10, 30, 60, 130, 300)      # epochs shown in the still figure


def load_everything():
    """Rebuild the supplied split and load the saved states + history."""
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target            # petal length, petal width

    train, val = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=42
    )
    # The states were trained on standardised petal measurements, so the same
    # scaler as in main.py must be reused - refitting on other rows would move
    # the coordinate system the saved weights live in.
    scaler = StandardScaler().fit(X[train])

    states = np.load(DATA / "learning_states.npz")
    history = np.genfromtxt(DATA / "learning_history.csv",
                            delimiter=",", names=True)
    return iris, X, y, train, val, scaler, states, history


def build_grid(scaler, n=220):
    """Fixed probe plane in standardised units (same limits as main.py)."""
    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, n), np.linspace(-0.1, 2.8, n))
    raw = np.c_[xx.ravel(), yy.ravel()]               # centimetres
    grid = scaler.transform(raw)                      # standard deviations
    return grid, xx.shape


def figure_snapshots(Xs, y, grid, shape, states, history):
    """2 x 3 grid of frames: the same classifier at six moments in training."""
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), layout="constrained")

    for ax, epoch in zip(axes.ravel(), SNAPSHOTS):
        state = {"W": states["weights"][epoch], "b": states["biases"][epoch]}
        tr = history["train_accuracy"][epoch]
        va = history["val_accuracy"][epoch]
        draw_frame(
            ax, state, grid, shape, Xs, y,
            title=f"epoch {epoch}   train {tr:.3f} / val {va:.3f}",
            show_legend=(epoch == SNAPSHOTS[0]),
        )
        ax.set_xlim(grid[:, 0].min(), grid[:, 0].max())
        ax.set_ylim(grid[:, 1].min(), grid[:, 1].max())

    fig.suptitle(
        "Task #4 extension - replay of the 301 saved states on the petal plane\n"
        "same fixed probe grid and colour key in every frame; "
        "axes in standard deviations of the training split",
        fontsize=12,
    )
    path = OUT / "learning_replay.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def figure_history(history):
    """Accuracy per epoch, with the snapshot epochs marked."""
    epoch = history["epoch"]
    fig, ax = plt.subplots(figsize=(7.4, 4.2), layout="constrained")

    ax.plot(epoch, history["train_accuracy"], color="#2a6f97", lw=2,
            label="training accuracy (105 flowers)")
    ax.plot(epoch, history["val_accuracy"], color="#d1495b", lw=2,
            label="validation accuracy (45 flowers)")

    for e in SNAPSHOTS[1:]:
        ax.axvline(e, color="0.75", lw=0.8, ls=":")

    best = int(np.argmax(history["val_accuracy"]))
    ax.scatter([epoch[best]], [history["val_accuracy"][best]], s=45,
               color="#d1495b", zorder=5,
               label=f"best validation {history['val_accuracy'][best]:.3f} "
                     f"(epoch {int(epoch[best])})")
    ax.annotate(f"final: train {history['train_accuracy'][-1]:.3f}, "
                f"val {history['val_accuracy'][-1]:.3f}",
                xy=(epoch[-1], history["val_accuracy"][-1]),
                xytext=(-140, 18), textcoords="offset points",
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7"))

    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0.2, 1.02)
    ax.set_xlim(0, epoch[-1] * 1.02)
    ax.grid(alpha=0.3, ls=":")
    ax.legend(fontsize=8, loc="lower right", framealpha=0.95)
    ax.set_title("Training progress of the replayed classifier "
                 "(dotted lines = snapshot epochs)", fontsize=11)

    path = OUT / "learning_accuracy.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def animation(Xs, y, grid, shape, states, history, every=5):
    """Same frames as the still figure, but over the whole run."""
    frames = list(range(0, states["weights"].shape[0], every))
    if frames[-1] != states["weights"].shape[0] - 1:
        frames.append(states["weights"].shape[0] - 1)

    fig, ax = plt.subplots(figsize=(6.2, 4.7), layout="constrained")
    ax.set_xlim(grid[:, 0].min(), grid[:, 0].max())
    ax.set_ylim(grid[:, 1].min(), grid[:, 1].max())

    def update(epoch):
        ax.clear()
        state = {"W": states["weights"][epoch], "b": states["biases"][epoch]}
        draw_frame(
            ax, state, grid, shape, Xs, y,
            title=f"epoch {epoch}   train {history['train_accuracy'][epoch]:.3f}"
                  f" / val {history['val_accuracy'][epoch]:.3f}",
            show_legend=(epoch == frames[0]),
        )
        ax.set_xlim(grid[:, 0].min(), grid[:, 0].max())
        ax.set_ylim(grid[:, 1].min(), grid[:, 1].max())
        return ax.collections + ax.artists + [ax.title]

    anim = FuncAnimation(fig, update, frames=frames, interval=120, blit=False)
    path = OUT / "learning_replay.gif"
    anim.save(path, writer=PillowWriter(fps=8), dpi=95)
    plt.close(fig)
    return path


def main():
    OUT.mkdir(exist_ok=True)
    iris, X, y, train, val, scaler, states, history = load_everything()

    Xs = scaler.transform(X)                  # measured flowers, standardised
    grid, shape = build_grid(scaler)

    # An independent check of the replay: score the last saved state on the
    # same 45 held-out flowers the report quotes for Task #1.
    W, b = states["weights"][-1], states["biases"][-1]
    pred = np.argmax(Xs[val] @ W + b, axis=1)
    val_acc = float((pred == y[val]).mean())
    print(f"replay check: last state validation accuracy = {val_acc:.4f} "
          f"({int((pred == y[val]).sum())}/{len(val)})")
    print(f"history      : final validation accuracy     = "
          f"{history['val_accuracy'][-1]:.4f}")

    p1 = figure_snapshots(Xs, y, grid, shape, states, history)
    p2 = figure_history(history)
    p3 = animation(Xs, y, grid, shape, states, history)

    for path in (p1, p2, p3):
        size = path.stat().st_size / 1024
        print(f"SAVED {path.name}  ({size:.0f} kB)")


if __name__ == "__main__":
    main()
