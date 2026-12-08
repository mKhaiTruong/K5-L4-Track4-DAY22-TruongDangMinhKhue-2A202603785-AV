"""Visualize TODO 7: project LiDAR points (vehicle frame) into the camera image.

Run from ``src/av``:  ``python viz/viz_todo7.py [--show]``
Output (git-ignored), one idea per picture:
    runs/viz/todo7_1_project.png     top view (which points the camera sees) vs the camera image (points by depth)
    runs/viz/todo7_2_extrinsic.png   correct calibration vs a 5° yaw error: points slide off the cars
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

AV_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AV_DIR))

from lidarlab.data import synthetic_frames  # noqa: E402
from lidarlab.faults import extrinsic_delta  # noqa: E402
from lidarlab.fusion import box_2d  # noqa: E402
from lidarlab.perception import run_pipeline  # noqa: E402
from lidarlab.project import default_camera, project_points  # noqa: E402

OUT_DIR = AV_DIR / "runs" / "viz"
FRAME   = dict(seed=0, frames=6, index=2)   # several cars in front of us
YAW_ERR = 5.0                               # degrees, picture 2
VIEW    = 40.0
Z_MAX   = 40.0                              # colour scale of depth (m)

BG    = "#FBF8F1"
CARD  = "#FFFFFF"
IMG   = "#EEF1F3"   # empty image canvas
INK   = "#1E2A32"
FAINT = "#D9D2C5"
BOX   = "#2B6E63"
ERR   = "#C8553D"
LINE  = "#3E5C53"


def depth_cmap():
    """Return a natural near-to-far colour map: orange (near) -> green -> blue (far)."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("depth", ["#E07A1F", "#2B6E63", "#1F6FB2"])


def new_figure(plt, size, title, subtitle):
    """Create a cream figure with a bold title and a one-line subtitle."""
    fig = plt.figure(figsize=size, facecolor=BG)
    fig.text(0.04, 0.95, title, fontsize=22, weight="bold", color=INK, va="top")
    fig.text(0.04, 0.885, subtitle, fontsize=15, color=INK, va="top")
    return fig


def frame_style(ax, face=CARD):
    """Apply the shared light style (bold frame, light grid) to one axis."""
    ax.set_facecolor(face)
    ax.tick_params(labelsize=12, colors=INK, length=0, pad=6)
    ax.grid(color="#E3DED3", lw=1.2)
    for sp in ax.spines.values():
        sp.set_color(LINE)
        sp.set_linewidth(2.5)


def draw_image(ax, cam, xyz, labels, cmap, title):
    """Project points (TODO 7) and label boxes into one camera image axis."""
    from matplotlib.patches import Rectangle

    uv, z, ok = project_points(cam, xyz)   # TODO 7 under test
    order     = np.argsort(-z[ok])         # far first, near points drawn on top
    ax.scatter(uv[ok, 0][order], uv[ok, 1][order], c=z[ok][order], s=3, cmap=cmap, vmin=0, vmax=Z_MAX,
               linewidths=0, zorder=2)
    for b in labels:
        r = box_2d(cam, b)
        if r is not None:
            ax.add_patch(Rectangle((r[0], r[1]), r[2] - r[0], r[3] - r[1], fill=False, ec=BOX, lw=3,
                                   joinstyle="round", zorder=3))
    ax.set_xlim(0, cam["width"])
    ax.set_ylim(cam["height"], 0)          # image v axis points down
    ax.set_aspect("equal")
    frame_style(ax, face=IMG)
    ax.set_xlabel("u (pixel)", fontsize=13, weight="bold", color=INK)
    ax.set_ylabel("v (pixel)", fontsize=13, weight="bold", color=INK)
    ax.set_title(title, fontsize=17, weight="bold", color=INK, pad=12)
    return ok


def save(fig, name):
    """Save one figure into runs/viz and print its path."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / name
    fig.savefig(out, dpi=100, facecolor=BG)
    print(f"[viz] saved {out}")


def load():
    """Return (object points, labels) of the chosen frame; road points are removed (TODO 2) to keep the view clean."""
    f   = synthetic_frames(FRAME["seed"], "easy", frames=FRAME["frames"])[FRAME["index"]]
    obj = run_pipeline(f["xyz"])["masks"]["object"]
    return f["xyz"][obj], f["labels"]


def plot_project(plt, xyz, labels):
    """Picture 1: top view with the points the camera sees, next to the camera image."""
    from matplotlib.lines import Line2D

    cam  = default_camera()
    cmap = depth_cmap()
    fig  = new_figure(plt, (18, 8.4), "TODO 7 (1/2): chiếu điểm LiDAR lên ảnh camera",
                      "Đổi điểm sang hệ camera (extrinsic), chia cho độ sâu Z, áp méo ống kính, nhân K "
                      "→ pixel (u, v). Đã bỏ điểm mặt đường cho dễ nhìn.")

    a1 = fig.add_axes([0.04, 0.12, 0.27, 0.66])
    a2 = fig.add_axes([0.38, 0.12, 0.59, 0.66])
    ok = draw_image(a2, cam, xyz, labels, cmap, "② Nhìn qua camera: màu = độ sâu Z")

    near = (np.abs(xyz[:, 0]) < VIEW) & (np.abs(xyz[:, 1]) < VIEW)
    _, z, _ = project_points(cam, xyz)
    a1.scatter(xyz[near & ~ok, 0], xyz[near & ~ok, 1], s=1.5, color=FAINT, linewidths=0)
    a1.scatter(xyz[near & ok, 0], xyz[near & ok, 1], s=2, c=z[near & ok], cmap=cmap, vmin=0, vmax=Z_MAX,
               linewidths=0)
    a1.scatter([0], [0], marker="s", s=160, color=INK, zorder=4)
    a1.set_xlim(-VIEW / 2, VIEW)
    a1.set_ylim(-VIEW * 0.75, VIEW * 0.75)
    a1.set_aspect("equal")
    frame_style(a1)
    a1.set_xlabel("x (m), phía trước →", fontsize=13, weight="bold", color=INK)
    a1.set_ylabel("y (m)", fontsize=13, weight="bold", color=INK)
    a1.set_title("① Nhìn từ trên: phần camera thấy", fontsize=17, weight="bold", color=INK, pad=12)

    fig.legend(handles=[Line2D([], [], color="#E07A1F", marker="o", ls="", ms=9, label="gần"),
                        Line2D([], [], color="#1F6FB2", marker="o", ls="", ms=9, label=f"xa (~{Z_MAX:.0f} m)"),
                        Line2D([], [], color=FAINT, marker="o", ls="", ms=9, label="ngoài khung hình"),
                        Line2D([], [], color=BOX, lw=3, label="hộp 2D của xe (từ nhãn)")],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=13, frameon=True, fancybox=True,
               facecolor=CARD, edgecolor=LINE).get_frame().set_linewidth(2)
    return fig


def plot_extrinsic(plt, xyz, labels):
    """Picture 2: the same view with correct calibration and with a yaw error."""
    cmap = depth_cmap()
    fig  = new_figure(plt, (18, 6.6), "TODO 7 (2/2): calib lệch thì sao?",
                      f"Camera bị lệch {YAW_ERR:g}° (vd va chạm nhẹ làm lệch giá đỡ). Mọi điểm trượt ngang "
                      f"khoảng f·tan({YAW_ERR:g}°) ≈ {1000 * np.tan(np.radians(YAW_ERR)):.0f} px, xa gần như nhau.")
    good = default_camera()
    bad  = default_camera(extrinsic_delta=extrinsic_delta(0.0, YAW_ERR))
    for k, (cam_pts, title, col) in enumerate([(good, "Calib đúng: điểm nằm trong hộp xe", BOX),
                                              (bad, f"Lệch {YAW_ERR:g}°: điểm trượt khỏi hộp", ERR)]):
        ax = fig.add_axes([0.06 + k * 0.5, 0.08, 0.42, 0.7])
        # boxes always come from the true camera (what the camera detector would see); points use cam_pts
        draw_image(ax, cam_pts, xyz, [], cmap, title)
        from matplotlib.patches import Rectangle
        for b in labels:
            r = box_2d(good, b)
            if r is not None:
                ax.add_patch(Rectangle((r[0], r[1]), r[2] - r[0], r[3] - r[1], fill=False, ec=BOX, lw=3, zorder=3))
        ax.title.set_color(col)
    return fig


def main():
    """Save the two TODO 7 pictures."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--show", action="store_true", help="open the windows instead of only saving PNGs")
    args = ap.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xyz, labels = load()
    save(plot_project(plt, xyz, labels), "todo7_1_project.png")
    save(plot_extrinsic(plt, xyz, labels), "todo7_2_extrinsic.png")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
