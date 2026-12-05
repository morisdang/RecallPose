"""Render the project-page video and frames figure from saved RecallPose predictions (no model run).

    pixi run python docs/tools/render_media.py --pred work/e04/seed42/pred.npz --rec E04/S40/A12
    pixi run python docs/tools/render_media.py --root data/XRoom --rec S01/A12 --gif xroom.gif   # data only

Panels: depth image (reference only, MM-Fi) | Wi-Fi CSI amplitude of the first receive antenna | 3D pose
(ground truth and, with --pred, the RecallPose prediction; pelvis-relative). Needs ffmpeg, matplotlib, pillow.
"""

import argparse
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy.io as sio  # noqa: E402
from PIL import Image  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
FPS = 10
BONES = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8), (8, 9), (9, 10),
         (8, 11), (11, 12), (12, 13), (8, 14), (14, 15), (15, 16)]
GT_C, PR_C = "#2e9e4f", "#d62728"


def relative(p):
    return p - p[:, :1]


def to_plot(p):  # MM-Fi: x right, y down, z depth -> plot (x, z, up)
    return p[:, 0], p[:, 2], -p[:, 1]


def load(args):
    rec = REPO / args.root / args.rec
    gt = relative(np.load(rec / "ground_truth.npy").astype(np.float32))
    pred = None
    if args.pred:
        z = np.load(REPO / args.pred)
        pred = relative(z["pred"][list(map(str, z["rids"])).index(args.rec)].astype(np.float32))[:len(gt)]
    csi = np.concatenate([sio.loadmat(rec / f"wifi-csi/frame{k:03d}.mat")["CSIamp"][0]
                          for k in range(1, len(gt) + 1)], axis=1)          # [114, T*10]
    csi[~np.isfinite(csi)] = np.nan
    lo, hi = np.nanpercentile(csi, [2, 98])
    csi = np.nan_to_num(np.clip(csi, lo, hi), nan=float(np.nanmedian(csi)))
    return rec, gt, pred, csi


def depth(rec, f):
    return np.asarray(Image.open(rec / f"depth/frame{f + 1:03d}.png")).astype(np.float32)[40:440, 60:580]


def draw_pose(ax, gt, pr):
    ax.clear()
    for q, c in ((gt, GT_C), (pr, PR_C)) if pr is not None else ((gt, GT_C),):
        x, y, z = to_plot(q)
        for a, b in BONES:
            ax.plot([x[a], x[b]], [y[a], y[b]], [z[a], z[b]], color=c, lw=2.2)
        ax.scatter(x, y, z, color=c, s=8)
    ax.set_xlim(-0.6, 0.6); ax.set_ylim(-0.6, 0.6); ax.set_zlim(-1.0, 0.8)
    ax.view_init(elev=12, azim=-70); ax.set_box_aspect((1, 1, 1.4))
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    ax.set_title("RecallPose" if pr is not None else "3D reference pose", fontsize=13, family="serif",
                 fontweight="bold" if pr is not None else "normal")


def legend(fig, loc, with_pred=True):
    if with_pred:
        fig.legend(handles=[plt.Line2D([], [], color=GT_C, lw=2, label="Ground truth"),
                            plt.Line2D([], [], color=PR_C, lw=2, label="Prediction from Wi-Fi")],
                   loc=loc, ncol=2, frameon=False, fontsize=11)


def video(rec, gt, pred, csi, out, with_depth=True, gif=False):
    if with_depth:
        fig = plt.figure(figsize=(12.8, 4.6), dpi=100)
        ax_d = fig.add_axes([0.01, 0.10, 0.31, 0.78])
        ax_c = fig.add_axes([0.345, 0.10, 0.31, 0.78])
        ax_p = fig.add_axes([0.67, 0.06, 0.33, 0.86], projection="3d")
    else:
        fig = plt.figure(figsize=(8.6, 4.0), dpi=90)
        ax_c = fig.add_axes([0.03, 0.08, 0.50, 0.80])
        ax_p = fig.add_axes([0.55, 0.04, 0.45, 0.90], projection="3d")
    legend(fig, "lower right", pred is not None)
    w, h = fig.canvas.get_width_height()
    encode = (["-vf", "split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer", "-loop", "0"]
              if gif else ["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-crf", "24",
                           "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}",
                           "-r", str(FPS), "-i", "-", *encode, str(out)], stdin=subprocess.PIPE)
    for f in range(len(gt)):
        ax_c.clear()
        if with_depth:
            ax_d.clear()
            ax_d.imshow(depth(rec, f), cmap="gray", aspect="auto"); ax_d.axis("off")
            ax_d.set_title(f"Depth image (reference)  t = {f / FPS:.1f} s", fontsize=12, family="serif")
        lo = max(0, min((f - 30) * 10, csi.shape[1] - 600))
        ax_c.imshow(csi[:, lo:lo + 600], aspect="auto", cmap="jet", origin="lower")
        ax_c.axvline(f * 10 - lo, color="white", lw=1.5)
        ax_c.set_xticks([]); ax_c.set_yticks([])
        ax_c.set_title("Wi-Fi CSI amplitude" + ("" if with_depth else f"   t = {f / FPS:.1f} s"),
                       fontsize=12, family="serif")
        draw_pose(ax_p, gt[f], None if pred is None else pred[f])
        fig.canvas.draw()
        ff.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
    ff.stdin.close(); ff.wait()


def frames_figure(rec, gt, pred, csi, out, rows=3):
    # time points chosen by ground-truth body height (tallest, median, lowest), at least 3 s apart
    n = len(gt)
    height = gt[:, :, 1].max(1) - gt[:, :, 1].min(1)
    frames = []
    for target in (height.max(), np.median(height), height.min()):
        for f in np.argsort(np.abs(height - target)):
            if 15 <= f < n - 15 and all(abs(f - g) >= 30 for g in frames):
                frames.append(int(f)); break
    frames.sort()
    fig = plt.figure(figsize=(11.5, 3.4 * rows))
    for r, f in enumerate(frames):
        ax = fig.add_subplot(rows, 3, 3 * r + 1)
        ax.imshow(depth(rec, f), cmap="gray", aspect="auto"); ax.axis("off")
        ax.set_title(f"Depth image  (t = {f / FPS:.1f} s)", fontsize=13, family="serif")
        ax = fig.add_subplot(rows, 3, 3 * r + 2)
        lo, hi = max(0, (f - 30) * 10), min(csi.shape[1], (f + 30) * 10)
        ax.imshow(csi[:, lo:hi], aspect="auto", cmap="jet", origin="lower")
        ax.axvline(f * 10 - lo, color="white", lw=1.5)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("Wi-Fi CSI amplitude", fontsize=13, family="serif")
        draw_pose(fig.add_subplot(rows, 3, 3 * r + 3, projection="3d"), gt[f], pred[f])
    legend(fig, "lower center")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.07, wspace=0.08, hspace=0.25)
    fig.savefig(out, dpi=130, facecolor="white")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", help="RecallPose pred.npz (relative to the repository root); omit to show data only")
    ap.add_argument("--rec", default="E04/S40/A12", help="recording id under --root")
    ap.add_argument("--root", default="data/MMFi_Dataset")
    ap.add_argument("--gif", help="write only an animated GIF of CSI and pose (no depth) to this path")
    ap.add_argument("--out", default="docs/static", help="writes videos/recallpose.mp4 and images/frames.png")
    ap.add_argument("--figure-only", action="store_true")
    args = ap.parse_args()
    rec, gt, pred, csi = load(args)
    if args.gif:
        video(rec, gt, pred, csi, Path(args.gif).resolve(), with_depth=False, gif=True)
        print(args.gif, len(gt), "frames")
        return
    out = REPO / args.out
    (out / "videos").mkdir(parents=True, exist_ok=True); (out / "images").mkdir(parents=True, exist_ok=True)
    if not args.figure_only:
        video(rec, gt, pred, csi, out / "videos/recallpose.mp4")
    frames_figure(rec, gt, pred, csi, out / "images/frames.png")
    print(out, len(gt), "frames")


if __name__ == "__main__":
    main()
