"""Figures: skeleton animation and per-link JcvPCA change against natural variability."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from .skeleton import Skeleton  # noqa: E402

INK = "#1b2a38"
ACCENT = "#1d6fa5"
WARM = "#c2552d"


def animate_skeletons(positions: list[np.ndarray], skeleton: Skeleton, path: str | Path,
                      titles: list[str] | None = None, fs: float = 120.0, step: int = 4,
                      seconds: float = 6.0, colors: list[str] | None = None) -> Path:
    """Side-by-side stick-figure GIF of one or more (n_frames, n_bones, 3) recordings."""
    path = Path(path)
    colors = colors or [ACCENT, WARM]
    n_frames = min(min(len(p) for p in positions), int(seconds * fs))
    frames = range(0, n_frames, step)
    fig, axes = plt.subplots(1, len(positions), figsize=(3.2 * len(positions), 3.6), dpi=90)
    axes = np.atleast_1d(axes)
    lines_per_ax = []
    for k, (ax, pos) in enumerate(zip(axes, positions)):
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-0.05, 1.95)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.axhline(0.03, color="#c9d2db", lw=1)
        if titles:
            ax.set_title(titles[k], color=INK, fontsize=10)
        lines = [ax.plot([], [], color=colors[k % len(colors)], lw=2.6, solid_capstyle="round")[0]
                 for p in skeleton.parents if p >= 0]
        lines_per_ax.append(lines)

    def draw(f):
        for pos, lines in zip(positions, lines_per_ax):
            j = 0
            for i, p in enumerate(skeleton.parents):
                if p < 0:
                    continue
                # view from the front: x horizontal, y vertical
                lines[j].set_data([pos[f, p, 0], pos[f, i, 0]], [pos[f, p, 1], pos[f, i, 1]])
                j += 1
        return [ln for lines in lines_per_ax for ln in lines]

    anim = FuncAnimation(fig, draw, frames=frames, blit=True)
    fig.tight_layout()
    anim.save(path, writer=PillowWriter(fps=int(fs / step)))
    plt.close(fig)
    return path


def plot_comparisons(results: dict[str, pd.DataFrame], link_order: list[str],
                     path: str | Path) -> Path:
    """Signed JcvPCA change per link against natural variability, one panel per person.

    Bars are coloured when the change lies outside mean +/- 2 SD of the split-half
    distribution (orange: link used more, blue: used less); grey otherwise. The grey
    band shows mean +/- 2 SD; the count of links outside mean +/- SE (the paper's rule)
    is given in the title.
    """
    path = Path(path)
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 0.24 * len(link_order) + 1.5), dpi=150,
                             sharey=True)
    axes = np.atleast_1d(axes)
    y = np.arange(len(link_order))[::-1]
    for ax, (title, res) in zip(axes, results.items()):
        r = res.reindex(link_order)
        lo, hi = r["mean"] - 2 * r["sd"], r["mean"] + 2 * r["sd"]
        ax.barh(y, hi - lo, left=lo, height=0.85, color="#e3e9ef", zorder=0)
        colors = [(WARM if v > 0 else ACCENT) if out else "#aab6c2"
                  for v, out in zip(r["change"], r["beyond_2sd"])]
        ax.barh(y, r["change"], color=colors, height=0.5, zorder=2)
        ax.axvline(0, color=INK, lw=0.6, zorder=3)
        ax.set_title(f"{title}\n{int(r['beyond_2sd'].sum())} links beyond ±2 SD · "
                     f"{int(r['beyond_se'].sum())} beyond ±SE", fontsize=8.5, color=INK, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
        ax.set_xlabel("signed JcvPCA change", fontsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(4))
    axes[0].set_yticks(y, link_order)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
