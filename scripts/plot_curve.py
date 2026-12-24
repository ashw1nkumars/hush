"""Draw the training curve (train and validation loss against step) from a run's train.jsonl."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BG, FG, MUTED, ACCENT = "#0a0a0b", "#ececee", "#a3a3ac", "#f2a7c3"
SMOOTH = 25


def read(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ts, tl, vs, vl = [], [], [], []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if "loss" in row:
            ts.append(row["step"])
            tl.append(row["loss"])
        if "val_loss" in row:
            vs.append(row["step"])
            vl.append(row["val_loss"])
    return np.array(ts), np.array(tl), np.array(vs), np.array(vl)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("jsonl", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    ts, tl, vs, vl = read(args.jsonl)
    kernel = np.ones(SMOOTH) / SMOOTH
    smooth = np.convolve(tl, kernel, mode="valid")

    plt.rcParams["font.family"] = ["Menlo", "DejaVu Sans Mono", "monospace"]
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=140, facecolor=BG)
    ax.set_facecolor(BG)
    ax.plot(ts, tl, color=MUTED, alpha=0.25, lw=0.8, label="train loss (every 20 steps)")
    label = f"train loss, mean of {SMOOTH} logs"
    ax.plot(ts[SMOOTH - 1 :], smooth, color=MUTED, lw=1.6, label=label)
    ax.plot(vs, vl, color=ACCENT, lw=1.8, marker="o", ms=3.5, label="validation loss")
    ax.annotate(
        f"{vl[-1]:.4f}",
        (vs[-1], vl[-1]),
        textcoords="offset points",
        xytext=(-6, 10),
        ha="right",
        color=ACCENT,
        fontsize=9,
    )
    ax.set_xlabel("step", color=MUTED)
    ax.set_ylabel("loss", color=MUTED)
    ax.set_ylim(0.1, 0.3)
    ax.tick_params(colors=MUTED)
    ax.grid(color="#222226", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#3a3a41")
    leg = ax.legend(frameon=False, loc="upper right")
    for t in leg.get_texts():
        t.set_color(FG)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor=BG)


if __name__ == "__main__":
    main()
