"""Visualize TODO 4: fit a rotated box to a cluster (L-shape) vs an axis-aligned box (AABB).

Run from ``src/av``:  ``python viz/viz_todo4.py [--show]``
Output (git-ignored), one idea per picture:
    runs/viz/todo4_1_rotate.png   one real car, rotated on purpose 0° / 25° / 45°: L-shape follows, AABB does not
    runs/viz/todo4_2_results.png  mean IoU from results.json (lab data: cars almost axis-aligned)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np

AV_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AV_DIR))

from lidarlab.data import synthetic_frames  # noqa: E402
from lidarlab.perception import fit_aabb, fit_lshape, iou_bev, points_in_box, run_pipeline  # noqa: E402

OUT_DIR = AV_DIR / "runs" / "viz"
CAR     = dict(seed=0, frames=6, frame=2, label=7)   # a car with ~200 points, both sides visible
ANGLES  = [0, 25, 45]                                # extra rotation applied on purpose (degrees)

BG     = "#FBF8F1"
CARD   = "#FFFFFF"
INK    = "#1E2A32"
PTS    = "#5B6770"
LSHAPE = "#2B6E63"
AABB   = "#E07A1F"
LINE   = "#3E5C53"


def new_figure(plt, size, title, subtitle):
    """Create a cream figure with a bold title and a one-line subtitle."""
    fig = plt.figure(figsize=size, facecolor=BG)
    fig.text(0.04, 0.95, title, fontsize=22, weight="bold", color=INK, va="top")
    fig.text(0.04, 0.885, subtitle, fontsize=15, color=INK, va="top")
    return fig


def style(ax, equal=True):
    """Apply the shared light style to one axis."""
    ax.set_facecolor(CARD)
    ax.tick_params(labelsize=12, colors=INK, length=0, pad=6)
    ax.grid(color="#EDE7DA", lw=1.2)
    if equal:
        ax.set_aspect("equal")
    for sp in ax.spines.values():
        sp.set_color(LINE)
        sp.set_linewidth(2.5)


def outline(b):
    """Return the closed BEV outline (x list, y list) of a box dict."""
    c, s   = math.cos(b["yaw"]), math.sin(b["yaw"])
    hl, hw = b["len"] / 2, b["wid"] / 2
    pts    = [(hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw), (hl, hw)]
    return [b["x"] + c * u - s * v for u, v in pts], [b["y"] + s * u + c * v for u, v in pts]


def rotate_about(xs, ys, cx, cy, a):
    """Rotate points (xs, ys) by angle ``a`` (rad) around (cx, cy)."""
    c, s = math.cos(a), math.sin(a)
    dx, dy = xs - cx, ys - cy
    return cx + c * dx - s * dy, cy + s * dx + c * dy


def save(fig, name):
    """Save one figure into runs/viz and print its path."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / name
    fig.savefig(out, dpi=100, facecolor=BG)
    print(f"[viz] saved {out}")


def plot_rotate(plt):
    """Picture 1: the same car rotated 0 / 25 / 45 degrees, with L-shape and AABB boxes and their IoU."""
    from matplotlib.lines import Line2D

    f   = synthetic_frames(CAR["seed"], "easy", frames=CAR["frames"])[CAR["frame"]]
    gt  = f["labels"][CAR["label"]]
    obj = run_pipeline(f["xyz"])["masks"]["object"]
    m   = points_in_box(f["xyz"], gt, margin=0.3) & obj
    xs0, ys0 = f["xyz"][m, 0].astype(float), f["xyz"][m, 1].astype(float)

    fig = new_figure(plt, (18, 8.2), "TODO 4 (1/2): xe nằm xiên thì hộp nào ôm đúng?",
                     f"Một xe thật ({m.sum()} điểm), cố ý xoay thêm 0° / 25° / 45° để so sánh. "
                     f"Nét đứt = hộp nhãn (đáp án).")
    for k, deg in enumerate(ANGLES):
        a      = math.radians(deg)
        xs, ys = rotate_about(xs0, ys0, gt["x"], gt["y"], a)
        g      = dict(gt, yaw=gt["yaw"] + a)
        ls     = fit_lshape(xs, ys)      # TODO 4 under test
        ab     = fit_aabb(xs, ys)
        iou_l  = iou_bev(ls, g)
        iou_a  = iou_bev(ab, g)

        ax = fig.add_axes([0.04 + k * 0.32, 0.22, 0.29, 0.56])
        ax.scatter(xs, ys, s=10, color=PTS, linewidths=0, zorder=2)
        for b, col, lw, dash in ((g, INK, 2.5, (0, (5, 4))), (ab, AABB, 3.5, None), (ls, LSHAPE, 3.5, None)):
            bx, by = outline(b)
            ax.plot(bx, by, color=col, lw=lw, ls=dash or "-", solid_joinstyle="round", zorder=3)
        ax.set_xlim(gt["x"] - 4.5, gt["x"] + 4.5)
        ax.set_ylim(gt["y"] - 4.5, gt["y"] + 4.5)
        style(ax)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_title(f"xoay thêm {deg}°", fontsize=18, weight="bold", color=INK, pad=12)
        ax.text(0.5, -0.06, f"IoU L-shape {iou_l:.2f}     IoU AABB {iou_a:.2f}", transform=ax.transAxes,
                fontsize=15, weight="bold", color=INK, ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.5,rounding_size=0.8", fc=CARD,
                          ec=LSHAPE if iou_l >= iou_a + 0.02 else LINE, lw=2.5))

    fig.legend(handles=[Line2D([], [], color=LSHAPE, lw=3.5, label="L-shape (TODO 4): hộp xoay"),
                        Line2D([], [], color=AABB, lw=3.5, label="AABB: hộp thẳng trục"),
                        Line2D([], [], color=INK, lw=2.5, ls=(0, (5, 4)), label="nhãn (đáp án)")],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=13, frameon=True,
               fancybox=True, facecolor=CARD, edgecolor=LINE).get_frame().set_linewidth(2)
    return fig


def plot_results(plt):
    """Picture 2: mean IoU of L-shape vs AABB on the lab data (from results.json)."""
    boxes = json.loads((AV_DIR / "results.json").read_text(encoding="utf-8"))["boxes"]

    fig = new_figure(plt, (13, 7.5), "TODO 4 (2/2): trên dữ liệu lab thì sao?",
                     "Xe trong dữ liệu tổng hợp gần như thẳng trục (lệch ≤ 10°), nên AABB cũng vừa. "
                     "Số từ results.json.")
    ax = fig.add_axes([0.08, 0.1, 0.88, 0.64])
    w  = 0.34
    for i, st in enumerate(["easy", "hard"]):
        for j, (name, col) in enumerate((("lshape", LSHAPE), ("aabb", AABB))):
            v = boxes[st][name]["mean_iou"]
            ax.bar(i + (j - 0.5) * w, v, w * 0.9, color=col, zorder=3)
            ax.text(i + (j - 0.5) * w, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=16,
                    weight="bold", color=INK)
    style(ax, equal=False)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["easy", "hard"], fontsize=17, weight="bold", color=INK)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("mean IoU (cao hơn = hộp khớp hơn)", fontsize=14, weight="bold", color=INK)
    ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=LSHAPE, label="L-shape"), Patch(color=AABB, label="AABB")], loc="upper right",
              fontsize=14, frameon=True, fancybox=True, facecolor=CARD, edgecolor=LINE).get_frame().set_linewidth(2)
    return fig


def main():
    """Save the two TODO 4 pictures."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--show", action="store_true", help="open the windows instead of only saving PNGs")
    args = ap.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    save(plot_rotate(plt), "todo4_1_rotate.png")
    save(plot_results(plt), "todo4_2_results.png")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
