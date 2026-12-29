"""Rebuild the README graphs.

python make_graphs.py            -> docs/test_images_per_class.png, docs/pipeline.png
python make_graphs.py --results  -> also per-class F1 and a confusion matrix heatmap,
                                    from the confusion_matrix.csv in this folder
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, MUTED, BLUE, PALE = "#1f2933", "#66727f", "#2f6db5", "#e8f0fa"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})


def short(name):
    name = name.replace(" Photos", "").replace(" pictures", ",")
    return name if len(name) <= 70 else name[:68].rstrip() + "..."


def bars(values, title, path, fmt):
    values = values.sort_values()
    fig, ax = plt.subplots(figsize=(9, 7.4), dpi=160)
    ax.barh([short(i) for i in values.index], values.values, color=BLUE, height=0.68)
    for y, v in enumerate(values.values):
        ax.text(v + values.max() * 0.01, y, fmt.format(v), va="center", fontsize=8.5, color=MUTED)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=12)
    ax.tick_params(axis="y", length=0, labelsize=8.8, labelcolor=INK)
    ax.xaxis.set_visible(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.margins(y=0.01)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def pipeline(path):
    steps = [("Skin photo", "resize to 224 x 224\nImageNet normalization"),
             ("Augment", "crop, flip, rotate\ncolor jitter"),
             ("ConvNeXt-Tiny", "ImageNet weights\nfully fine-tuned"),
             ("Classifier head", "768 > 1024 > 512 > 23\ndropout 0.6"),
             ("Prediction", "one of 23 conditions\nFastAPI + web app")]
    fig, ax = plt.subplots(figsize=(11, 2.3), dpi=160)
    for i, (head, sub) in enumerate(steps):
        x = i * 2.2
        ax.add_patch(FancyBboxPatch((x, 0), 1.8, 1, boxstyle="round,pad=0,rounding_size=.08",
                                    fc=PALE, ec=BLUE, lw=1.2))
        ax.text(x + .9, .7, head, ha="center", va="center", fontsize=10, fontweight="bold")
        ax.text(x + .9, .32, sub, ha="center", va="center", fontsize=7.8, color=MUTED)
        if i:
            ax.annotate("", (x - .03, .5), (x - .37, .5), arrowprops=dict(arrowstyle="-|>", color=INK))
    ax.text(3.1, -.2, "training only", ha="center", fontsize=8, color=MUTED, style="italic")
    ax.set_xlim(-.1, 10.7); ax.set_ylim(-.3, 1.1); ax.axis("off")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


if __name__ == "__main__":
    cm = pd.read_csv("confusion_matrix.csv", index_col=0)
    pipeline("docs/pipeline.png")
    counts = cm.sum(axis=1).astype(int)
    bars(counts, f"Test images per condition ({counts.sum():,} images, {len(counts)} conditions)",
         "docs/test_images_per_class.png", "{:,.0f}")
    if "--results" in sys.argv:
        m = cm.values
        f1 = pd.Series(2 * np.diag(m) / (m.sum(0) + m.sum(1)), index=cm.index)
        bars(f1, f"F1 by condition (overall accuracy {np.trace(m) / m.sum():.1%})", "docs/f1_by_class.png", "{:.2f}")
        fig, ax = plt.subplots(figsize=(8, 7), dpi=160)
        im = ax.imshow(m / m.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        ax.set_xlabel("predicted class index"); ax.set_ylabel("true class index")
        fig.colorbar(im, label="share of true class"); fig.tight_layout()
        fig.savefig("docs/confusion_matrix.png")
