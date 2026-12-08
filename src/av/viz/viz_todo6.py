"""Visualize TODO 6: match detections to labels (Hungarian) and count TP / FP / FN.

Run from ``src/av``:  ``python viz/viz_todo6.py [--seed 0] [--setting easy] [--show]``
Output (git-ignored), one idea per picture:
    runs/viz/todo6_1_frame.png    one real frame: matched pairs (TP), extra boxes (FP), missed cars (FN)
    runs/viz/todo6_2_greedy.png   toy case: greedy "closest first" loses a pair, Hungarian keeps both
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

AV_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AV_DIR))

from lidarlab.data import synthetic_frames  # noqa: E402
from lidarlab.perception import bev_corners, evaluate_detections, run_pipeline  # noqa: E402

OUT_DIR  = AV_DIR / "runs" / "viz"
VIEW     = 25.0
MAX_DIST = 2.0

BG    = "#FBF8F1"
CARD  = "#FFFFFF"
INK   = "#1E2A32"
PTS   = "#D9D2C5"
TP    = "#2B6E63"
FP    = "#C8553D"
FN    = "#E07A1F"
DET   = "#1F6FB2"
LINE  = "#3E5C53"


def new_figure(plt, size, title, subtitle):
    """Create a cream figure with a bold title and a one-line subtitle."""
    fig = plt.figure(figsize=size, facecolor=BG)
    fig.text(0.04, 0.95, title, fontsize=22, weight="bold", color=INK, va="top")
    fig.text(0.04, 0.89, subtitle, fontsize=15, color=INK, va="top")
    return fig


def style(ax):
    """Apply the shared light style to one axis."""
    ax.set_facecolor(CARD)
    ax.tick_params(labelsize=12, colors=INK, length=0, pad=6)
    ax.grid(color="#EDE7DA", lw=1.2)
    ax.set_aspect("equal")
    for sp in ax.spines.values():
        sp.set_color(LINE)
        sp.set_linewidth(2.5)


def box(ax, b, color, dashed=False, fill=None, lw=2.6):
    """Draw a box dict outline, optionally filled."""
    from matplotlib.patches import Polygon

    ax.add_patch(Polygon(bev_corners(b), closed=True, fc=fill or "none", ec=color, lw=lw,
                         ls=(0, (4, 3)) if dashed else "-", joinstyle="round", zorder=3))


def save(fig, name):
    """Save one figure into runs/viz and print its path."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / name
    fig.savefig(out, dpi=100, facecolor=BG)
    print(f"[viz] saved {out}")


def plot_frame(plt, seed, setting):
    """Picture 1: one frame with TP pairs (green + line), FP boxes (red) and FN labels (orange)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    f    = synthetic_frames(seed, setting, frames=6)[2]
    res  = run_pipeline(f["xyz"])
    dets = res["detections"]
    gts  = f["labels"]
    ev   = evaluate_detections(dets, gts, max_dist=MAX_DIST)   # TODO 6 under test

    tp_det = {m["det"] for m in ev["tp"]}
    obj    = res["masks"]["object"]
    fig = new_figure(plt, (14, 13.5), "TODO 6 (1/2): chấm điểm 1 khung",
                     f"Ghép mỗi hộp dự đoán với tối đa 1 xe thật (tâm cách ≤ {MAX_DIST:g} m). "
                     f"TP {len(ev['tp'])}, FP {len(ev['fp'])}, FN {len(ev['fn'])}: "
                     f"precision {ev['precision']:.2f}, recall {ev['recall']:.2f}.")
    ax = fig.add_axes([0.06, 0.1, 0.9, 0.74])
    ax.scatter(f["xyz"][obj, 0], f["xyz"][obj, 1], s=2, color=PTS, linewidths=0, zorder=1)

    for i in ev["fp"]:
        box(ax, dets[i], FP, fill="#F6DCD5", lw=2)
    for m in ev["tp"]:
        d, g = dets[m["det"]], gts[m["gt"]]
        box(ax, g, INK, dashed=True, lw=2.2)
        box(ax, d, TP, fill="#D3E9E1", lw=3)
        ax.annotate(f"IoU {m['iou']:.2f}", (d["x"], d["y"]), xytext=(d["x"], d["y"] + 3.2), fontsize=12,
                    weight="bold", color=INK, ha="center", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.6", fc=CARD, ec=TP, lw=2),
                    arrowprops=dict(arrowstyle="-", color=TP, lw=1.8))
    for j in ev["fn"]:   # drawn last so a missed car is never hidden under another box
        g = gts[j]
        box(ax, g, FN, dashed=True, fill="#FBE5CF", lw=3.2)
        ax.annotate("FN: xe bị bỏ sót", (g["x"], g["y"]), xytext=(g["x"] * 0.7, g["y"] - 5), fontsize=12,
                    weight="bold", color=INK, ha="center", zorder=6, annotation_clip=False,
                    bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.6", fc=CARD, ec=FN, lw=2),
                    arrowprops=dict(arrowstyle="-|>", color=FN, lw=2))
    assert tp_det.isdisjoint(ev["fp"])

    ax.set_xlim(-VIEW, VIEW)
    ax.set_ylim(-VIEW, VIEW)
    style(ax)
    ax.set_xlabel("x (m)", fontsize=14, weight="bold", color=INK)
    ax.set_ylabel("y (m)", fontsize=14, weight="bold", color=INK)
    fig.legend(handles=[Patch(fc="#D3E9E1", ec=TP, lw=2.5, label="TP: dự đoán trúng 1 xe"),
                        Line2D([], [], color=INK, lw=2.2, ls=(0, (4, 3)), label="xe thật (nhãn)"),
                        Patch(fc="#F6DCD5", ec=FP, lw=2.5, label="FP: hộp thừa (tường, cột...)"),
                        Patch(fc="#FBE5CF", ec=FN, lw=2.5, ls="--", label="FN: xe bị bỏ sót")],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=13, frameon=True, fancybox=True,
               facecolor=CARD, edgecolor=LINE).get_frame().set_linewidth(2)
    return fig


def greedy(dets, gts, max_dist):
    """Match by taking the globally closest (det, label) pair first, then the next closest, ... (the naive way)."""
    pairs = sorted((math.hypot(d["x"] - g["x"], d["y"] - g["y"]), i, j)
                   for i, d in enumerate(dets) for j, g in enumerate(gts))
    used_d, used_g, out = set(), set(), []
    for dist, i, j in pairs:
        if dist <= max_dist and i not in used_d and j not in used_g:
            used_d.add(i)
            used_g.add(j)
            out.append((i, j, dist))
    return out


def plot_greedy(plt):
    """Picture 2: a toy case where greedy matching gets 1 pair and Hungarian gets 2."""
    gts  = [dict(x=0.0, y=0.0, len=2.2, wid=1.6, yaw=math.pi / 2), dict(x=3.0, y=0.0, len=2.2, wid=1.6, yaw=math.pi / 2)]
    dets = [dict(x=1.4, y=0.0, len=1.0, wid=1.0, yaw=0.0), dict(x=-1.5, y=0.0, len=1.0, wid=1.0, yaw=0.0)]
    names_g, names_d = ["xe A", "xe B"], ["dự đoán 1", "dự đoán 2"]

    g_pairs = greedy(dets, gts, MAX_DIST)
    h       = evaluate_detections(dets, gts, max_dist=MAX_DIST)   # TODO 6 (Hungarian)
    h_pairs = [(m["det"], m["gt"], m["dist"]) for m in h["tp"]]

    from matplotlib.patches import FancyBboxPatch

    dist = [[math.hypot(d["x"] - g["x"], d["y"] - g["y"]) for g in gts] for d in dets]

    fig = new_figure(plt, (16, 7.8), "TODO 6 (2/2): vì sao phải dùng Hungarian?",
                     f"Bảng khoảng cách: hàng = hộp dự đoán, cột = xe thật. Chọn ô để ghép, "
                     f"mỗi hàng / cột tối đa 1 ô, ô > {MAX_DIST:g} m bị cấm.")
    for k, (title, pairs, note) in enumerate([
            ("Tham lam: chọn ô nhỏ nhất trước", g_pairs,
             "chọn 1.4 trước → hàng 2 chỉ còn ô bị cấm\n→ 1 cặp (1 TP)"),
            ("Hungarian (TODO 6): xét cả bảng", h_pairs,
             "bỏ 1.4, chọn 1.6 + 1.5\n→ 2 cặp (2 TP)")]):
        ax = fig.add_axes([0.05 + k * 0.49, 0.22, 0.42, 0.56])
        chosen = {(i, j) for i, j, _ in pairs}
        for i in range(2):
            for j in range(2):
                v       = dist[i][j]
                banned  = v > MAX_DIST
                picked  = (i, j) in chosen
                fc      = "#D3E9E1" if picked else ("#EFEAE0" if banned else CARD)
                ax.add_patch(FancyBboxPatch((j + 0.06, 1 - i + 0.06), 0.88, 0.88,
                                            boxstyle="round,pad=0,rounding_size=0.08", fc=fc,
                                            ec=TP if picked else LINE, lw=4 if picked else 2))
                txt = f"{v:.1f} m" + ("\ncấm" if banned else "")
                ax.text(j + 0.5, 1 - i + 0.5, txt, ha="center", va="center", fontsize=20 if not banned else 16,
                        weight="bold", color=INK if not banned else "#7A7264")
        for j, n in enumerate(names_g):
            ax.text(j + 0.5, 2.12, n, ha="center", va="bottom", fontsize=17, weight="bold", color=INK)
        for i, n in enumerate(names_d):
            ax.text(-0.08, 1 - i + 0.5, n, ha="right", va="center", fontsize=16, weight="bold", color=INK)
        ax.set_xlim(-1.0, 2.05)
        ax.set_ylim(-0.05, 2.45)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=18, weight="bold", color=INK, pad=6)
        ax.text(0.55, -0.04, note, transform=ax.transAxes, fontsize=15, weight="bold", color=INK, ha="center",
                va="top", bbox=dict(boxstyle="round,pad=0.55,rounding_size=0.8", fc=CARD,
                                    ec=TP if len(pairs) == 2 else FP, lw=2.5))
    return fig


def main():
    """Save the two TODO 6 pictures."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--setting", default="easy", choices=["easy", "hard"])
    ap.add_argument("--show", action="store_true", help="open the windows instead of only saving PNGs")
    args = ap.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    save(plot_frame(plt, args.seed, args.setting), "todo6_1_frame.png")
    save(plot_greedy(plt), "todo6_2_greedy.png")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
