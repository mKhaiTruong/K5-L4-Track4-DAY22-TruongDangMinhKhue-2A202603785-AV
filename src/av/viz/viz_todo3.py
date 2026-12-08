"""Visualize TODO 3: group object points into clusters (DBSCAN), compared with the grid method.

Run from ``src/av``:  ``python viz/viz_todo3.py [--seed 0] [--setting easy] [--show]``
Output (git-ignored), one idea per picture:
    runs/viz/todo3_1_eps.png     eps too small / right / too large on the same parked cars
    runs/viz/todo3_2_grid.png    grid vs DBSCAN on the whole scene, with run time
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np

AV_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AV_DIR))

from lidarlab.data import synthetic_frames  # noqa: E402
from lidarlab.perception import PIPELINE_DEFAULTS, cluster_grid, dbscan, run_pipeline  # noqa: E402

OUT_DIR = AV_DIR / "runs" / "viz"
CARS    = (-5.0, 5.0, 1.5, 8.5)    # zoom window (x0, x1, y0, y1) around the parked cars beside us
VIEW    = 30.0
EPS_SET = [0.2, 0.5, 1.2]

BG    = "#FBF8F1"
CARD  = "#FFFFFF"
INK   = "#1E2A32"
FAINT = "#D9D2C5"    # noise / not clustered
CORE  = "#2B6E63"
EDGE  = "#E07A1F"
LINE  = "#3E5C53"
# cluster colours: distinct but not neon
PAL = ["#2B6E63", "#1F6FB2", "#E07A1F", "#C8553D", "#7B5EA7", "#4E9A3A", "#B8860B", "#2A9DB5", "#A0522D",
       "#5C7C2E"]


def new_figure(plt, size, title, subtitle):
    """Create a cream figure with a bold title and a one-line subtitle."""
    fig = plt.figure(figsize=size, facecolor=BG)
    fig.text(0.04, 0.95, title, fontsize=22, weight="bold", color=INK, va="top")
    fig.text(0.04, 0.885, subtitle, fontsize=15, color=INK, va="top")
    return fig


def style(ax, xlabel="x (m)", ylabel="y (m)"):
    """Apply the shared light style to one axis."""
    ax.set_facecolor(CARD)
    ax.tick_params(labelsize=12, colors=INK, length=0, pad=6)
    ax.set_xlabel(xlabel, fontsize=14, color=INK, weight="bold")
    ax.set_ylabel(ylabel, fontsize=14, color=INK, weight="bold")
    ax.grid(color="#EDE7DA", lw=1.2)
    ax.set_aspect("equal")
    for sp in ax.spines.values():
        sp.set_color(LINE)
        sp.set_linewidth(2.5)


def tag(ax, x, y, text, ec, ha="left", va="center", transform=None, fs=14):
    """Write a rounded label box on an axis."""
    ax.text(x, y, text, fontsize=fs, weight="bold", color=INK, ha=ha, va=va, zorder=8,
            transform=transform or ax.transData,
            bbox=dict(boxstyle="round,pad=0.5,rounding_size=0.8", fc=CARD, ec=ec, lw=2.5))


def save(fig, name):
    """Save one figure into runs/viz and print its path."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / name
    fig.savefig(out, dpi=100, facecolor=BG)
    print(f"[viz] saved {out}")


def in_window(xyz, win):
    """Return a bool mask of points inside the (x0, x1, y0, y1) window."""
    x0, x1, y0, y1 = win
    return (xyz[:, 0] > x0) & (xyz[:, 0] < x1) & (xyz[:, 1] > y0) & (xyz[:, 1] < y1)


def draw_clusters(ax, xyz, label, sel, size=10):
    """Scatter the selected points, one colour per cluster, noise in faint grey."""
    noise = sel & (label < 0)
    ax.scatter(xyz[noise, 0], xyz[noise, 1], s=size, color=FAINT, linewidths=0, zorder=2)
    for k in np.unique(label[sel & (label >= 0)]):
        m = sel & (label == k)
        ax.scatter(xyz[m, 0], xyz[m, 1], s=size, color=PAL[k % len(PAL)], linewidths=0, zorder=3)


def plot_eps(plt, xyz, obj, opts):
    """Picture 1: the same cars clustered with a small, a default and a large eps."""
    fig = new_figure(plt, (18, 8), "TODO 3 (1/2): bán kính eps chọn bao nhiêu?",
                     "Cùng 2 xe đậu cạnh nhau, mỗi màu là 1 cụm (= 1 vật thể mà máy nghĩ ra). Xám = nhiễu.")
    sel   = obj & in_window(xyz, CARS)
    notes = ["quá nhỏ: 1 xe vỡ thành\nnhiều mảnh", "vừa: mỗi xe 1 cụm", "quá lớn: 2 xe dính\nthành 1 cụm"]
    for k, (eps, note) in enumerate(zip(EPS_SET, notes)):
        ax  = fig.add_axes([0.04 + k * 0.32, 0.08, 0.29, 0.66])
        cl  = dbscan(xyz, obj, **dict(opts["dbscan"], eps=eps))
        lab = cl["label"]
        draw_clusters(ax, xyz, lab, sel, size=9)
        n_here = len(np.unique(lab[sel & (lab >= 0)]))
        ax.set_xlim(CARS[0], CARS[1])
        ax.set_ylim(CARS[2], CARS[3])
        style(ax)
        ax.set_title(f"eps = {eps} m  ({n_here} cụm)", fontsize=17, weight="bold", color=INK, pad=12)
        tag(ax, 0.5, 0.06, note, [EDGE, CORE, "#C8553D"][k], ha="center", va="bottom", transform=ax.transAxes)
    return fig


def plot_grid(plt, xyz, obj, opts):
    """Picture 2: grid vs DBSCAN on the whole scene, with the run time of each."""
    t0 = time.perf_counter()
    gr = cluster_grid(xyz, obj, **opts["grid"])
    t1 = time.perf_counter()
    db = dbscan(xyz, obj, **opts["dbscan"])
    t2 = time.perf_counter()

    fig = new_figure(plt, (17, 9.5), "TODO 3 (2/2): grid hay DBSCAN?",
                     "Grid: chia mặt đất thành ô vuông, ô có điểm nối với ô kề → 1 cụm. "
                     "DBSCAN: loang theo vòng bán kính.")
    sel = obj & (np.abs(xyz[:, 0]) < VIEW) & (np.abs(xyz[:, 1]) < VIEW)
    for k, (cl, name, ms, cfg) in enumerate([
            (gr, "Grid", (t1 - t0) * 1000, f"ô {opts['grid']['cell']} m"),
            (db, "DBSCAN", (t2 - t1) * 1000, f"eps {opts['dbscan']['eps']} m")]):
        ax = fig.add_axes([0.05 + k * 0.49, 0.07, 0.42, 0.72])
        draw_clusters(ax, xyz, cl["label"], sel, size=3)
        ax.set_xlim(-VIEW, VIEW)
        ax.set_ylim(-VIEW, VIEW)
        style(ax)
        ax.set_title(f"{name} ({cfg}): {cl['n']} cụm, {ms:.0f} ms", fontsize=17, weight="bold", color=INK, pad=12)
    return fig


def main():
    """Run the pipeline's ground step, then TODO 3 clustering, and save two pictures."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--setting", default="easy", choices=["easy", "hard"])
    ap.add_argument("--show", action="store_true", help="open the windows instead of only saving PNGs")
    args = ap.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    opts = PIPELINE_DEFAULTS
    xyz  = synthetic_frames(args.seed, args.setting, frames=1)[0]["xyz"]
    obj  = run_pipeline(xyz)["masks"]["object"]   # object points after TODO 2 (input of TODO 3)

    save(plot_eps(plt, xyz, obj, opts), "todo3_1_eps.png")
    save(plot_grid(plt, xyz, obj, opts), "todo3_2_grid.png")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
