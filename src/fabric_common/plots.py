"""Matplotlib helpers (saved to file and shown inline)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd


def show(fig, path=None, dpi=130):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    try:
        from IPython.display import display
        display(fig)
    except Exception:
        pass
    plt.close(fig)
    return path


def learning_curves(results_csv, out_png=None, title=None):
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]
    ep = df["epoch"] if "epoch" in df else np.arange(1, len(df) + 1)
    loss_cols = [c for c in df.columns if "loss" in c]
    met_cols = [c for c in df.columns if c.startswith("metrics/")]
    lr_cols = [c for c in df.columns if c.startswith("lr/")]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for c in loss_cols:
        ax[0].plot(ep, df[c], label=c, ls="-" if c.startswith("train") else "--")
    ax[0].set_title("Loss (component names as reported by the architecture)")
    ax[0].legend(fontsize=7)
    for c in met_cols:
        ax[1].plot(ep, df[c], label=c.replace("metrics/", ""))
    ax[1].set_title("Validation metrics")
    ax[1].legend(fontsize=7)
    for c in lr_cols:
        ax[2].plot(ep, df[c], label=c)
    ax[2].set_title("Learning rate")
    ax[2].legend(fontsize=7)
    for a in ax:
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
    if title:
        fig.suptitle(title)
    return show(fig, out_png)


def roc_plot(curves, aucs, out_png=None, title="Image-level ROC per class"):
    fig, ax = plt.subplots(figsize=(5, 5))
    for name, (fpr, tpr) in curves.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC={aucs.get(name):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return show(fig, out_png)


def image_grid(images, titles=None, cols=4, out_png=None, size=4):
    images = [im for im in images if im is not None]
    if not images:
        return None
    rows = int(np.ceil(len(images) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * size, rows * size))
    axes = np.atleast_1d(axes).ravel()
    for a in axes:
        a.axis("off")
    for k, im in enumerate(images):
        axes[k].imshow(im)
        if titles:
            axes[k].set_title(titles[k], fontsize=8)
    fig.tight_layout()
    return show(fig, out_png)


def save_grid(images, titles=None, cols=4, out_png=None, size=4):
    """Like image_grid but only writes the file (for long series of pictures)."""
    images = [im for im in images if im is not None]
    if not images or out_png is None:
        return None
    rows = int(np.ceil(len(images) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * size, rows * size))
    axes = np.atleast_1d(axes).ravel()
    for a in axes:
        a.axis("off")
    for k, im in enumerate(images):
        axes[k].imshow(im)
        if titles:
            axes[k].set_title(titles[k], fontsize=8)
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out_png


def show_png(path, width=900):
    try:
        from IPython.display import Image, display
        if path and Path(path).exists():
            display(Image(filename=str(path), width=width))
    except Exception:
        pass


def bar(df, x, y, out_png=None, title=None, rot=30):
    fig, ax = plt.subplots(figsize=(max(6, len(df) * 0.6), 4))
    ax.bar(df[x].astype(str), df[y])
    ax.set_title(title or y)
    ax.tick_params(axis="x", rotation=rot)
    ax.grid(axis="y", alpha=0.3)
    return show(fig, out_png)
