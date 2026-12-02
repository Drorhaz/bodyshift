"""Figures: skeleton animation, link-change body map, divergence vs noise floor."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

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


def plot_link_changes(link_table: pd.DataFrame, path: str | Path, title: str = "") -> Path:
    """Horizontal bars: which links gained (+) or lost (-) weight in the shared patterns."""
    path = Path(path)
    df = link_table.sort_values("change")
    fig, ax = plt.subplots(figsize=(5.2, 0.28 * len(df) + 1.2), dpi=150)
    colors = [WARM if v > 0 else ACCENT for v in df["change"]]
    ax.barh(df["link"], df["change"], color=colors)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("change in share of movement variance (later minus baseline)")
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_divergence(rows: pd.DataFrame, path: str | Path) -> Path:
    """Per-person divergence from baseline at each visit against their own noise floor.

    ``rows`` columns: person, visit, divergence, noise_floor.
    """
    path = Path(path)
    people = list(dict.fromkeys(rows["person"]))
    visits = list(dict.fromkeys(rows["visit"]))
    fig, axes = plt.subplots(1, len(people), figsize=(2.6 * len(people), 3.0), dpi=150, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, person in zip(axes, people):
        d = rows[rows["person"] == person].set_index("visit").loc[visits]
        floor = float(d["noise_floor"].iloc[0])
        ax.axhspan(0, floor, color="#dfe7ee", label="same-day noise floor")
        ax.plot(range(len(visits)), d["divergence"], "-o", color=WARM, lw=2)
        ax.set_xticks(range(len(visits)), visits)
        ax.set_title(person, fontsize=10, color=INK)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("divergence from own baseline\n(1 - VAF)")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
