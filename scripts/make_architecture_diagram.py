"""Draw the fusion architecture diagram (design figure, contains no results)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec="#333", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)


def arrow(ax, a, b, text=None):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", lw=1.4, color="#333"))
    if text: ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.12, text, fontsize=7, ha="center", color="#555")


def main(out="results/figures/architecture.png"):
    fig, ax = plt.subplots(figsize=(14, 6.2)); ax.set_xlim(0, 14); ax.set_ylim(0, 6.2); ax.axis("off")
    cam, lid, fus, out_c = "#cfe8ff", "#ffe2b8", "#d9f2d0", "#f3d6f5"
    box(ax, 0.2, 4.4, 2.0, 1.1, "RGB image\n(192x640, letterboxed)", cam)
    box(ax, 2.7, 4.4, 2.2, 1.1, "CameraEncoder\nResNet-style + FPN\nstride 8", cam)
    box(ax, 5.4, 4.4, 2.6, 1.1, "CameraToBEV\nproject (x,y,z_k) with\ncalibration; grid_sample", cam)
    box(ax, 0.2, 0.7, 2.0, 1.1, "LiDAR points\n(x,y,z,intensity)", lid)
    box(ax, 2.7, 0.7, 2.2, 1.1, "Pillarisation\n0.32 m pillars\n(range filter)", lid)
    box(ax, 5.4, 0.7, 2.6, 1.1, "LidarEncoder\nPillar PointNet + 2D BEV\nbackbone (stride 2)", lid)
    box(ax, 8.6, 2.5, 2.2, 1.3, "Fusion module\nconcat | gated |\ncross-attention\n(per BEV cell)", fus)
    box(ax, 11.2, 2.5, 1.2, 1.3, "BEV\nconv net", fus)
    box(ax, 12.6, 2.5, 1.3, 1.3, "CenterHead\nheatmap +\nbox regression", out_c)
    ax.text(10.9, 1.1, "3D boxes: class, (x,y,z),\n(l,w,h), yaw, score", ha="center", fontsize=8.5)
    for a, b in [((2.2, 4.95), (2.7, 4.95)), ((4.9, 4.95), (5.4, 4.95)), ((2.2, 1.25), (2.7, 1.25)), ((4.9, 1.25), (5.4, 1.25)),
                 ((10.8, 3.15), (11.2, 3.15)), ((12.4, 3.15), (12.6, 3.15))]:
        arrow(ax, a, b)
    arrow(ax, (8.0, 4.8), (8.9, 3.8), "camera BEV feats\n(K heights + mask)"); arrow(ax, (8.0, 1.3), (8.9, 2.5), "LiDAR BEV feats")
    ax.text(5.4, 3.0, "Calibration: P2, R0_rect, Tr_velo_to_cam\n(+ resize transform) gives lidar2img (3x4)", fontsize=8, ha="center",
            bbox=dict(boxstyle="round", fc="#f6f6f6", ec="#999"))
    arrow(ax, (5.4, 3.35), (6.5, 4.4)); ax.set_title("Camera-LiDAR intermediate fusion for BEV 3D detection (architecture)", fontsize=11)
    Path(out).parent.mkdir(parents=True, exist_ok=True); fig.savefig(out, dpi=170, bbox_inches="tight"); print("saved", out)


if __name__ == "__main__":
    main()
