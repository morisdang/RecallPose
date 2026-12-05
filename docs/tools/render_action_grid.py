"""Animated dataset preview: a grid of XRoom actions, each shown as Wi-Fi CSI | 3D reference pose.

    pixi run python docs/tools/render_action_grid.py --root data/XRoom --subject S01 \
        --gif ../wifi-csi-3d-pose-dataset/assets/xroom_actions.gif

The pose is drawn in camera coordinates (pelvis moves with the body); each panel keeps fixed axes centred on
its recording, with the floor at the lowest foot. All panels share the time axis. Needs ffmpeg and matplotlib.
"""

import argparse
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy.io as sio  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
FPS = 10
BONES = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (0, 7), (7, 8), (8, 9), (9, 10),
         (8, 11), (11, 12), (12, 13), (8, 14), (14, 15), (15, 16)]
NAMES = ["Stretching and relaxing", "Horizontal chest expansion", "Vertical chest expansion", "Twist left",
         "Twist right", "Mark time", "Left limb extension", "Right limb extension", "Left front lunge",
         "Right front lunge", "Both-side upper-limb extension", "Squat", "Raise left hand", "Raise right hand",
         "Left side lunge", "Right side lunge", "Wave left hand", "Wave right hand", "Picking up things",
         "Throwing toward the left", "Throwing toward the right", "Kicking toward the left (right leg)",
         "Kicking toward the right (left leg)", "Body extension to the left", "Body extension to the right",
         "Jumping up", "Bowing"]
DEFAULT_ACTIONS = "A06,A09,A12,A13,A15,A17,A19,A22,A26"
COLOR = "#2e9e4f"


def load(rec, n):
    gt = np.load(rec / "ground_truth.npy").astype(np.float32)[:n]
    csi = np.concatenate([sio.loadmat(rec / f"wifi-csi/frame{k:03d}.mat")["CSIamp"][0]
                          for k in range(1, len(gt) + 1)], axis=1)          # first receive antenna [114, T*10]
    csi[~np.isfinite(csi)] = np.nan
    lo, hi = np.nanpercentile(csi, [2, 98])
    csi = np.nan_to_num(np.clip(csi, lo, hi), nan=float(np.nanmedian(csi)))
    return gt, csi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/XRoom")
    ap.add_argument("--subject", default="S01")
    ap.add_argument("--actions", default=DEFAULT_ACTIONS, help="comma-separated, 9 for a 3x3 grid")
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--scale", type=float, default=1.0, help="cell size; 2 with one action gives a single large view")
    ap.add_argument("--width", type=int, default=1040, help="GIF width in pixels")
    ap.add_argument("--mp4")
    ap.add_argument("--gif")
    args = ap.parse_args()

    actions = args.actions.split(",")
    n = int(args.seconds * FPS)
    data = [load(REPO / args.root / args.subject / a, n) for a in actions]
    n = min(n, *(len(g) for g, _ in data))
    rows = -(-len(actions) // args.cols)

    cw, ch = 3.8 * args.scale, 2.3 * args.scale   # one cell: CSI | pose
    fig = plt.figure(figsize=(cw * args.cols, ch * rows), dpi=90)
    cells = []
    for i, (a, (gt, csi)) in enumerate(zip(actions, data)):
        r, c = divmod(i, args.cols)
        x0, y0 = c / args.cols, 1 - (r + 1) / rows
        sx, sy = 1 / args.cols, 1 / rows
        ax_c = fig.add_axes([x0 + 0.04 * sx, y0 + 0.06 * sy, 0.42 * sx, 0.74 * sy])
        ax_p = fig.add_axes([x0 + 0.48 * sx, y0 + 0.00 * sy, 0.52 * sx, 0.86 * sy], projection="3d")
        fig.text(x0 + 0.5 * sx, y0 + 0.88 * sy, f"{a}  {NAMES[int(a[1:]) - 1]}", ha="center",
                 fontsize=11 * args.scale, family="serif")
        im_c = ax_c.imshow(csi[:, :600], aspect="auto", cmap="jet", origin="lower")
        cur = ax_c.axvline(0, color="white", lw=1.2); ax_c.set_xticks([]); ax_c.set_yticks([])
        if i == 0:
            ax_c.set_title("CSI amplitude", fontsize=9 * args.scale, family="serif")
        # fixed per-recording axes in camera coordinates: x right, y down, z depth -> plot (x, z, up)
        cx, cz = gt[:n, 0, 0].mean(), gt[:n, 0, 2].mean()
        floor = gt[:n, :, 1].max()
        ax_p.set_xlim(cx - 0.7, cx + 0.7); ax_p.set_ylim(cz - 0.7, cz + 0.7); ax_p.set_zlim(-floor - 0.05, -floor + 1.95)
        ax_p.view_init(elev=10, azim=-80); ax_p.set_box_aspect((1, 1, 1.43), zoom=1.25)
        ax_p.set_xticklabels([]); ax_p.set_yticklabels([]); ax_p.set_zticklabels([])
        lines = [ax_p.plot([], [], [], color=COLOR, lw=1.8 * args.scale ** 0.5)[0] for _ in BONES]
        cells.append((gt, csi, im_c, cur, lines))
    w, h = fig.canvas.get_width_height()

    outputs = []
    if args.mp4:
        outputs.append(["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-crf", "26", "-preset", "slow",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(Path(args.mp4).resolve())])
    if args.gif:
        outputs.append(["-vf", f"scale={args.width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64:stats_mode=diff[p];"
                        "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", "-loop", "0",
                        str(Path(args.gif).resolve())])
    procs = [subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}",
                               "-r", str(FPS), "-i", "-", *o], stdin=subprocess.PIPE) for o in outputs]
    for f in range(n):
        for gt, csi, im_c, cur, lines in cells:
            lo = max(0, min((f - 30) * 10, csi.shape[1] - 600))
            im_c.set_data(csi[:, lo:lo + 600]); cur.set_xdata([f * 10 - lo] * 2)
            x, y, z = gt[f, :, 0], gt[f, :, 2], -gt[f, :, 1]
            for line, (a, b) in zip(lines, BONES):
                line.set_data_3d([x[a], x[b]], [y[a], y[b]], [z[a], z[b]])
        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba()).tobytes()
        for p in procs:
            p.stdin.write(frame)
    for p in procs:
        p.stdin.close(); p.wait()
    print(n, "frames")


if __name__ == "__main__":
    main()
