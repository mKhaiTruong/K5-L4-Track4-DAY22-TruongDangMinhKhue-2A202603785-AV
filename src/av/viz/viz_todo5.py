"""Visualize TODO 5: IoU of two rotated boxes (bird's-eye view), via polygon clipping.

Run from ``src/av``:  ``python viz/viz_todo5.py [--show]``
Output (git-ignored):
    runs/viz/todo5_iou.png   three label / detection pairs, overlap shaded, rotated IoU vs "straight box" IoU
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

from lidarlab.fusion import iou_2d  # noqa: E402
from lidarlab.perception import _clip, bev_corners, iou_bev  # noqa: E402

OUT_DIR = AV_DIR / "runs" / "viz"
CAR     = dict(len=4.6, wid=1.8)
# (title, label box, detection box): a typical car, with different kinds of error
PAIRS = [
    ("lệch 1 m, cùng hướng xiên 30°",
     dict(CAR, x=0.0, y=0.0, yaw=math.radians(30)), dict(CAR, x=0.87, y=0.5, yaw=math.radians(30))),
    ("đúng tâm, sai góc 25°",
     dict(CAR, x=0.0, y=0.0, yaw=math.radians(10)), dict(CAR, x=0.0, y=0.0, yaw=math.radians(35))),
    ("2 xe đỗ xiên 45°, sát nhau",
     dict(CAR, x=0.71, y=-0.71, yaw=math.radians(45)), dict(CAR, x=-0.71, y=0.71, yaw=math.radians(45))),
]
SHOW_NAIVE = 2   # only the last pair shows the "straight box" shortcut, where it is clearly wrong

BG    = "#FBF8F1"
CARD  = "#FFFFFF"
INK   = "#1E2A32"
GT    = "#1E2A32"
DET   = "#1F6FB2"
INTER = "#2B6E63"
AXIS  = "#E07A1F"
LINE  = "#3E5C53"


def straight_iou(a, b):
    """IoU if each rotated box were replaced by its axis-aligned bounding rectangle (the wrong shortcut)."""
    def bounds(box):
        xs, ys = zip(*bev_corners(box))
        return [min(xs), min(ys), max(xs), max(ys)]
    return iou_2d(bounds(a), bounds(b))


def draw_box(ax, b, color, fill=False, dashed=False, lw=3):
    """Draw a box dict as a closed outline (optionally filled)."""
    from matplotlib.patches import Polygon

    ax.add_patch(Polygon(bev_corners(b), closed=True, fill=fill, fc=color if fill else "none", ec=color,
                         lw=lw, ls=(0, (5, 4)) if dashed else "-", joinstyle="round", alpha=1.0, zorder=3))


def main():
    """Draw the three box pairs with their overlap polygon and IoU values."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--show", action="store_true", help="open a window instead of only saving the PNG")
    args = ap.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Polygon

    fig = plt.figure(figsize=(18, 8.6), facecolor=BG)
    fig.text(0.04, 0.95, "TODO 5: IoU của 2 hộp xoay", fontsize=22, weight="bold", color=INK, va="top")
    fig.text(0.04, 0.885, "IoU = phần giao (tô xanh) / phần hợp. Phần giao tìm bằng cách cắt hộp này "
                          "theo từng cạnh của hộp kia.", fontsize=15, color=INK, va="top")

    for k, (title, gt, det) in enumerate(PAIRS):
        ax    = fig.add_axes([0.04 + k * 0.32, 0.25, 0.29, 0.53])
        poly  = _clip(bev_corners(det), bev_corners(gt))     # TODO 5 under test
        iou   = iou_bev(det, gt)                             # TODO 5 under test
        naive = straight_iou(det, gt)

        if len(poly) >= 3:
            ax.add_patch(Polygon(np.array(poly), closed=True, fc=INTER, ec="none", alpha=0.45, zorder=2))
        draw_box(ax, gt, GT, dashed=True, lw=2.5)
        draw_box(ax, det, DET, lw=3.5)

        ax.set_xlim(-3.9, 3.9)
        ax.set_ylim(-3.3, 3.3)
        ax.set_aspect("equal")
        ax.set_facecolor(CARD)
        ax.grid(color="#EDE7DA", lw=1.2)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_color(LINE)
            sp.set_linewidth(2.5)
        ax.set_title(title, fontsize=17, weight="bold", color=INK, pad=12)

        ax.text(0.5, -0.05, f"IoU đúng (TODO 5): {iou:.2f}", transform=ax.transAxes, fontsize=16, weight="bold",
                color=INK, ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.5,rounding_size=0.8", fc=CARD, ec=INTER, lw=2.5))
        if k == SHOW_NAIVE:
            for b in (gt, det):   # the axis-aligned rectangles the shortcut would use
                xs, ys = zip(*bev_corners(b))
                ax.plot([min(xs), max(xs), max(xs), min(xs), min(xs)], [min(ys), min(ys), max(ys), max(ys), min(ys)],
                        color=AXIS, lw=2, ls=(0, (2, 3)), zorder=2)
            ax.text(0.5, -0.2, f"tính kiểu hộp thẳng (cam): {naive:.2f}, sai",
                    transform=ax.transAxes, fontsize=14, weight="bold", color=INK, ha="center", va="top",
                    bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.8", fc=CARD, ec=AXIS, lw=2.5))

    fig.legend(handles=[Line2D([], [], color=GT, lw=2.5, ls=(0, (5, 4)), label="hộp nhãn (đáp án)"),
                        Line2D([], [], color=DET, lw=3.5, label="hộp dự đoán"),
                        Patch(fc=INTER, alpha=0.45, label="phần giao")],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=14, frameon=True, fancybox=True,
               facecolor=CARD, edgecolor=LINE).get_frame().set_linewidth(2)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "todo5_iou.png"
    fig.savefig(out, dpi=100, facecolor=BG)
    print(f"[viz] saved {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
