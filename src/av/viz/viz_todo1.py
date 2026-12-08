"""Visualize TODO 1: rotate ONCE sensor axes into the vehicle frame (x forward, y left, z up).

Run from ``src/av``:  ``python viz/viz_todo1.py [--seed 0] [--setting easy] [--show]``
Output: ``runs/viz/todo1_axes.png`` (git-ignored).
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
from lidarlab.once import (  # noqa: E402
    AXIS_PRESETS,
    EGO_FOOTPRINT,
    _rotate_points,
    box_to_sensor,
    box_to_vehicle,
    points_to_vehicle,
)

VIEW    = 25.0   # half-size of the BEV window (m)
OUT_DIR = AV_DIR / "runs" / "viz"

# natural light palette
BG     = "#FBF8F1"   # cream page
CARD   = "#FFFFFF"
INK    = "#1E2A32"   # text
GROUND = "#CFC8BA"   # road points
OBJ    = "#2B6E63"   # walls / poles / cars (points above the road)
EGO    = "#1F6FB2"   # our car
OTHER  = "#C8553D"   # labelled cars
FOCUS  = "#E07A1F"   # the tracked car "xe A"


def box_corners(b):
    """Return the closed BEV outline (x list, y list) of a box dict."""
    c, s   = math.cos(b["yaw"]), math.sin(b["yaw"])
    hl, hw = b["len"] / 2, b["wid"] / 2
    pts    = [(hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw), (hl, hw)]
    return [b["x"] + c * u - s * v for u, v in pts], [b["y"] + s * u + c * v for u, v in pts]


def car_shape(x, y, yaw, length, width):
    """Return a car-like polygon (rectangle with a pointed nose) as an (k, 2) array."""
    hl, hw = length / 2, width / 2
    local  = [(hl - 0.9, hw), (hl, 0.0), (hl - 0.9, -hw), (-hl, -hw), (-hl, hw)]
    c, s   = math.cos(yaw), math.sin(yaw)
    return np.array([(x + c * u - s * v, y + s * u + c * v) for u, v in local])


def draw_scene(ax, xyz, boxes, focus, ego_yaw, focus_text, forward_text):
    """Draw one bird's-eye view: road, objects, labelled cars, the tracked car and our car.

    Args:
        ax: Matplotlib axis.
        xyz: (n, 3) points in the frame being drawn.
        boxes: Label box dicts in the same frame.
        focus: Index of the tracked car ("xe A").
        ego_yaw: Direction our car faces in this frame (rad).
        focus_text: Annotation for the tracked car.
        forward_text: Annotation for our car's heading.
    """
    from matplotlib.patches import Polygon

    inside = (np.abs(xyz[:, 0]) < VIEW) & (np.abs(xyz[:, 1]) < VIEW)
    p      = xyz[inside]
    road_z = np.percentile(p[:, 2], 30)
    above  = p[:, 2] > road_z + 0.3

    ax.scatter(p[~above, 0][::2], p[~above, 1][::2], s=2, color=GROUND, linewidths=0, zorder=1)
    ax.scatter(p[above, 0], p[above, 1], s=4, color=OBJ, linewidths=0, zorder=2)

    for i, b in enumerate(boxes):
        if i == focus or max(abs(b["x"]), abs(b["y"])) > VIEW:
            continue
        xs, ys = box_corners(b)
        ax.plot(xs, ys, color=OTHER, lw=2.4, solid_joinstyle="round", zorder=3)

    if focus >= 0:
        b = boxes[focus]
        ax.add_patch(Polygon(car_shape(b["x"], b["y"], b["yaw"], b["len"], b["wid"]), closed=True,
                             fc=FOCUS, ec=INK, lw=2, joinstyle="round", zorder=4))
        r      = math.hypot(b["x"], b["y"]) or 1.0
        lx, ly = b["x"] + 10 * b["x"] / r, b["y"] + 10 * b["y"] / r   # push the label outward from our car
        ax.annotate(focus_text, (b["x"], b["y"]), xytext=(lx, ly), fontsize=15,
                    weight="bold", color=INK, ha="center", va="center", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.55,rounding_size=0.8", fc=CARD, ec=FOCUS, lw=2.5),
                    arrowprops=dict(arrowstyle="-|>", color=FOCUS, lw=2.5, mutation_scale=18))

    ego_len = EGO_FOOTPRINT["front"] + EGO_FOOTPRINT["rear"]
    ax.add_patch(Polygon(car_shape(0, 0, ego_yaw, ego_len, 2 * EGO_FOOTPRINT["half_width"]), closed=True,
                         fc=EGO, ec=INK, lw=2, joinstyle="round", zorder=5))
    ax.annotate("", xy=(11 * math.cos(ego_yaw), 11 * math.sin(ego_yaw)),
                xytext=(3 * math.cos(ego_yaw), 3 * math.sin(ego_yaw)), zorder=5,
                arrowprops=dict(arrowstyle="-|>", color=EGO, lw=4, mutation_scale=28))
    tx, ty = 15 * math.cos(ego_yaw), 15 * math.sin(ego_yaw)
    ax.text(tx, ty, forward_text, fontsize=15, weight="bold", color=INK, ha="center", va="center", zorder=6,
            bbox=dict(boxstyle="round,pad=0.55,rounding_size=0.8", fc=CARD, ec=EGO, lw=2.5))

    ax.set_xlim(-VIEW, VIEW)
    ax.set_ylim(-VIEW, VIEW)
    ax.set_aspect("equal")
    ax.set_facecolor(CARD)
    ax.tick_params(labelsize=12, colors=INK, length=0, pad=6)
    ax.set_xlabel("x (m)", fontsize=14, color=INK, weight="bold")
    ax.set_ylabel("y (m)", fontsize=14, color=INK, weight="bold")
    ax.grid(color="#EDE7DA", lw=1.2)
    for sp in ax.spines.values():
        sp.set_visible(False)


def add_card(fig, ax, pad=0.012):
    """Put a rounded white card with a bold border behind an axis (figure coordinates)."""
    from matplotlib.patches import FancyBboxPatch

    pos = ax.get_position()
    fig.patches.append(FancyBboxPatch((pos.x0 - pad, pos.y0 - 5.5 * pad), pos.width + 2 * pad,
                                      pos.height + 6.5 * pad, boxstyle="round,pad=0,rounding_size=0.025",
                                      transform=fig.transFigure, fc=CARD, ec="#3E5C53", lw=2.5, zorder=-1))


def main():
    """Build sensor-frame data from a synthetic frame, apply TODO 1, and plot ① raw vs ② rotated."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--setting", default="easy", choices=["easy", "hard"])
    ap.add_argument("--show", action="store_true", help="open a window instead of only saving the PNG")
    args = ap.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch, Patch

    axes  = AXIS_PRESETS["once"]
    frame = synthetic_frames(args.seed, args.setting, frames=1)[0]

    # synthetic_frames already returns the vehicle frame -> undo it to get the raw ONCE sensor data
    xyz_sensor   = _rotate_points(frame["xyz"], -axes["yaw"])
    boxes_sensor = [box_to_sensor(b, axes) for b in frame["labels"]]

    # TODO 1 under test
    xyz_vehicle   = points_to_vehicle(xyz_sensor, axes)
    boxes_vehicle = [box_to_vehicle(b, axes) for b in boxes_sensor]
    err           = float(np.abs(xyz_vehicle - frame["xyz"]).max())

    # track a nearby car whose yaw had to be wrapped (sensor yaw + 90° >= 180°)
    near    = [i for i, b in enumerate(boxes_sensor)
               if math.hypot(b["x"], b["y"]) < VIEW - 5 and b["len"] >= 3.0]   # real cars only
    wrapped = [i for i in near if boxes_sensor[i]["yaw"] + axes["yaw"] >= math.pi]
    focus   = (wrapped or near or [-1])[0]
    ys_deg  = math.degrees(boxes_sensor[focus]["yaw"]) if focus >= 0 else 0.0
    yv_deg  = math.degrees(boxes_vehicle[focus]["yaw"]) if focus >= 0 else 0.0

    fig = plt.figure(figsize=(18, 10.5), facecolor=BG)
    a1  = fig.add_axes([0.05, 0.18, 0.36, 0.64])
    a2  = fig.add_axes([0.61, 0.18, 0.36, 0.64])

    draw_scene(a1, xyz_sensor, boxes_sensor, focus, -math.pi / 2,
               f"xe A\nhướng {ys_deg:.0f}°", "đầu xe\nhướng −y")
    draw_scene(a2, xyz_vehicle, boxes_vehicle, focus, 0.0,
               f"xe A\n{ys_deg:.0f}° + 90° = {ys_deg + 90:.0f}°\nwrap → {yv_deg:.0f}°", "đầu xe\nhướng +x")
    add_card(fig, a1)
    add_card(fig, a2)

    a1.set_title("①  Dữ liệu gốc của ONCE", fontsize=19, weight="bold", color=INK, pad=14)
    a2.set_title("②  Sau TODO 1: hệ trục của xe", fontsize=19, weight="bold", color=INK, pad=14)

    # middle: the operation itself
    fig.patches.append(FancyArrowPatch((0.435, 0.56), (0.585, 0.56), transform=fig.transFigure,
                                       connectionstyle="arc3,rad=-0.35", arrowstyle="-|>",
                                       mutation_scale=40, lw=5, color=OBJ))
    fig.text(0.51, 0.68, "xoay cả cảnh\n+90°", fontsize=19, weight="bold", color=INK, ha="center", va="center")
    fig.text(0.51, 0.42, "mỗi điểm\n(x, y) → (−y, x)\n\nmỗi xe\nhướng + 90°\nrồi wrap",
             fontsize=15, color=INK, ha="center", va="center", linespacing=1.4,
             bbox=dict(boxstyle="round,pad=0.8,rounding_size=1.0", fc=CARD, ec=OBJ, lw=2.5))

    fig.text(0.05, 0.94, "TODO 1: xoay dữ liệu LiDAR về hệ trục của xe", fontsize=24, weight="bold", color=INK)
    fig.text(0.05, 0.895, f"Cùng một khung LiDAR (seed {args.seed}, {args.setting}), chỉ đổi cách đặt trục. "
                          f"Không điểm nào bị thêm hay bớt.", fontsize=15, color=INK)

    legend = [
        Patch(fc=EGO, ec=INK, lw=1.5, label="xe mình"),
        Patch(fc=FOCUS, ec=INK, lw=1.5, label="xe A (theo dõi)"),
        Line2D([], [], color=OTHER, lw=3, label="xe khác (nhãn)"),
        Line2D([], [], color=OBJ, marker="o", ls="", ms=8, label="tường, cột, vật thể"),
        Line2D([], [], color=GROUND, marker="o", ls="", ms=8, label="mặt đường"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=5, fontsize=14, frameon=True, fancybox=True,
               facecolor=CARD, edgecolor="#3E5C53", bbox_to_anchor=(0.5, 0.015), borderpad=0.9,
               columnspacing=2.2).get_frame().set_linewidth(2)
    err_txt = "0 m" if err == 0 else f"{err:.1e} m"
    fig.text(0.97, 0.94, f"kiểm tra: khớp loader, sai số {err_txt}", fontsize=13, color=INK, ha="right",
             bbox=dict(boxstyle="round,pad=0.5,rounding_size=0.8", fc="#E3F1EA", ec=OBJ, lw=2))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "todo1_axes.png"
    fig.savefig(out, dpi=110, facecolor=BG)
    print(f"[viz] saved {out}  (max |diff| vs loader = {err:.1e} m)")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
