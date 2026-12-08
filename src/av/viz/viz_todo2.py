"""Visualize TODO 2: find the road plane with RANSAC, then split points into road / objects.

Run from ``src/av``:  ``python viz/viz_todo2.py [--seed 0] [--setting easy] [--show]``
Output (git-ignored), one idea per picture:
    runs/viz/todo2_1_side.png    side view of a thin slice: road plane and height threshold
    runs/viz/todo2_2_top.png     top view before / after removing the road
    runs/viz/todo2_3_iters.png   how many RANSAC tries are needed
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np

AV_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AV_DIR))

from lidarlab.data import synthetic_frames  # noqa: E402
from lidarlab.ground import plane_z, ransac_ground  # noqa: E402
from lidarlab.perception import PIPELINE_DEFAULTS  # noqa: E402

OUT_DIR = AV_DIR / "runs" / "viz"
SLICE_Y = (5.0, 7.5)   # side view: thin slice y in this range (m), passes through one parked car
VIEW    = 30.0         # half-size of the views (m)
ITERS   = [1, 2, 3, 5, 10, 20, 50, 100, 300]

BG     = "#FBF8F1"
CARD   = "#FFFFFF"
INK    = "#1E2A32"
GROUND = "#B9B09F"   # road points
OBJ    = "#2B6E63"   # object points (kept)
PLANE  = "#1F6FB2"   # road plane
LINE   = "#3E5C53"   # axis frame


def new_figure(plt, size, title, subtitle):
    """Create a cream figure with a bold title and a one-line subtitle."""
    fig = plt.figure(figsize=size, facecolor=BG)
    fig.text(0.04, 0.95, title, fontsize=22, weight="bold", color=INK, va="top")
    fig.text(0.04, 0.88, subtitle, fontsize=15, color=INK, va="top")
    return fig


def style(ax, xlabel, ylabel):
    """Apply the shared light style to one axis (white background, bold frame and labels)."""
    ax.set_facecolor(CARD)
    ax.tick_params(labelsize=13, colors=INK, length=0, pad=6)
    ax.set_xlabel(xlabel, fontsize=15, color=INK, weight="bold")
    ax.set_ylabel(ylabel, fontsize=15, color=INK, weight="bold")
    ax.grid(color="#EDE7DA", lw=1.2)
    for sp in ax.spines.values():
        sp.set_color(LINE)
        sp.set_linewidth(2.5)


def tag(ax, x, y, text, ec, ha="left", va="center", transform=None):
    """Write a rounded label box on an axis."""
    ax.text(x, y, text, fontsize=15, weight="bold", color=INK, ha=ha, va=va, zorder=6,
            transform=transform or ax.transData,
            bbox=dict(boxstyle="round,pad=0.5,rounding_size=0.8", fc=CARD, ec=ec, lw=2.5))


def save(fig, name):
    """Save one figure into runs/viz and print its path."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / name
    fig.savefig(out, dpi=100, facecolor=BG)
    print(f"[viz] saved {out}")


def plot_side(plt, xyz, g, h, opts):
    """Picture 1: side view of a thin slice, with the road plane and the 0.25 m threshold."""
    h_min = opts["h_min"]
    s     = (xyz[:, 1] > SLICE_Y[0]) & (xyz[:, 1] < SLICE_Y[1]) & (np.abs(xyz[:, 0]) < VIEW)
    road  = s & (h < h_min)
    obj   = s & (h >= h_min) & (h <= opts["h_max"])
    y_mid = sum(SLICE_Y) / 2
    z0    = plane_z(g, 0.0, y_mid)

    fig = new_figure(plt, (16, 7.5), "TODO 2 (1/3): mặt đường nằm ở đâu?",
                     f"Nhìn ngang một lát cắt mỏng (y từ {SLICE_Y[0]:g} đến {SLICE_Y[1]:g} m). "
                     f"Mỗi điểm được đo độ cao so với mặt đường.")
    ax = fig.add_axes([0.07, 0.13, 0.9, 0.66])
    xs = np.array([-VIEW, VIEW])
    ax.scatter(xyz[road, 0], xyz[road, 2], s=14, color=GROUND, linewidths=0, zorder=2)
    ax.scatter(xyz[obj, 0], xyz[obj, 2], s=14, color=OBJ, linewidths=0, zorder=3)
    ax.plot(xs, [plane_z(g, x, y_mid) for x in xs], color=PLANE, lw=4, zorder=4, solid_capstyle="round")
    ax.plot(xs, [plane_z(g, x, y_mid) + h_min for x in xs], color=PLANE, lw=2.5, ls=(0, (6, 4)), zorder=4)
    ax.set_xlim(-VIEW, VIEW)
    ax.set_ylim(z0 - 1.3, z0 + 3.6)
    style(ax, "x (m), phía trước →", "z (m)")
    tag(ax, -29, z0 - 0.75, "đường xanh đậm = mặt đường RANSAC tìm được", PLANE)
    tag(ax, -29, z0 + h_min + 0.5, f"vạch đứt = cao {h_min} m: dưới vạch là mặt đường (xám)", PLANE)
    tag(ax, 29, z0 + 3.0, "trên vạch = vật thể (xanh), giữ lại", OBJ, ha="right")
    return fig


def plot_top(plt, xyz, h, opts):
    """Picture 2: top view before / after removing road points."""
    t    = (np.abs(xyz[:, 0]) < VIEW) & (np.abs(xyz[:, 1]) < VIEW)
    keep = (h >= opts["h_min"]) & (h <= opts["h_max"])
    n    = int(keep.sum())

    fig = new_figure(plt, (16, 9.5), "TODO 2 (2/3): bỏ mặt đường, còn lại vật thể",
                     f"Nhìn từ trên. Giữ {n:,} / {len(xyz):,} điểm ({100 * n / len(xyz):.0f}%) "
                     f"để gom cụm ở TODO 3.")
    a1 = fig.add_axes([0.06, 0.07, 0.40, 0.70])
    a2 = fig.add_axes([0.56, 0.07, 0.40, 0.70])
    a1.scatter(xyz[t, 0][::2], xyz[t, 1][::2], s=2, color=INK, linewidths=0)
    a2.scatter(xyz[t & keep, 0], xyz[t & keep, 1], s=3, color=OBJ, linewidths=0)
    for ax, name in ((a1, "Trước: tất cả điểm"), (a2, "Sau: chỉ vật thể")):
        ax.set_xlim(-VIEW, VIEW)
        ax.set_ylim(-VIEW, VIEW)
        ax.set_aspect("equal")
        style(ax, "x (m)", "y (m)")
        ax.set_title(name, fontsize=18, weight="bold", color=INK, pad=12)
    return fig


def plot_iters(plt, xyz, g, opts):
    """Picture 3: best inlier count vs number of RANSAC tries, with the N formula."""
    curve = [ransac_ground(xyz, **dict(opts["ground"], iters=k))["inliers"] for k in ITERS]
    w     = g["inliers"] / max(1, g["candidates"])
    n_req = math.log(1 - 0.99) / math.log(1 - w ** 3) if 0 < w < 1 else float("nan")

    fig = new_figure(plt, (14, 7.5), "TODO 2 (3/3): RANSAC cần thử bao nhiêu lần?",
                     "Mỗi lần: bốc 3 điểm, dựng mặt phẳng, đếm điểm nằm sát nó. Giữ mặt nhiều điểm nhất.")
    ax = fig.add_axes([0.09, 0.13, 0.87, 0.66])
    ax.plot(ITERS, curve, color=PLANE, lw=4, marker="o", ms=12, mfc=CARD, mew=3.5, solid_capstyle="round")
    ax.axvline(opts["ground"]["iters"], color=OBJ, lw=3, ls=(0, (6, 4)))
    ax.set_xscale("log")
    ax.set_xticks(ITERS)
    ax.set_xticklabels([str(k) for k in ITERS])
    ax.set_xlim(0.8, 450)
    ax.set_ylim(0, max(curve) * 1.6)
    style(ax, "số lần thử", "số điểm nằm sát mặt tốt nhất")
    tag(ax, 0.03, 0.93, f"thử ít: hay trúng mặt sai\nthử ~100 lần: tìm ra mặt đường ({max(curve)} điểm)",
        PLANE, va="top", transform=ax.transAxes)
    tag(ax, 0.97, 0.93, f"tỉ lệ điểm mặt đường w = {w:.2f}\n"
                        f"N = log(0.01) / log(1 − w³) ≈ {n_req:.0f}\n"
                        f"pipeline dùng {opts['ground']['iters']} lần (vạch đứt)",
        OBJ, ha="right", va="top", transform=ax.transAxes)
    return fig


def main():
    """Run TODO 2 on one synthetic frame and save three small pictures."""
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
    g    = ransac_ground(xyz, **opts["ground"])   # TODO 2 under test
    h    = g["height"]

    save(plot_side(plt, xyz, g, h, opts), "todo2_1_side.png")
    save(plot_top(plt, xyz, h, opts), "todo2_2_top.png")
    save(plot_iters(plt, xyz, g, opts), "todo2_3_iters.png")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
