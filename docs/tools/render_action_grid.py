"""Animated grid of the 3D reference poses of all 27 actions of one subject (dataset preview).

    pixi run python docs/tools/render_action_grid.py --root data/XRoom --subject S01 \
        --mp4 docs/static/videos/xroom_actions.mp4 --gif xroom_actions.gif

Each panel plays one recording (pelvis-relative reference pose); all panels share the time axis.
"""

import argparse
import subprocess
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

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
COLOR = "#2e9e4f"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/XRoom")
    ap.add_argument("--subject", default="S01")
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--mp4")
    ap.add_argument("--gif")
    args = ap.parse_args()

    poses = []
    for k in range(27):
        gt = np.load(REPO / args.root / args.subject / f"A{k + 1:02d}" / "ground_truth.npy").astype(np.float32)
        poses.append(gt - gt[:, :1])
    n = min(int(args.seconds * FPS), *(len(p) for p in poses))

    fig = plt.figure(figsize=(16, 6.6), dpi=80)
    lines = []
    for k in range(27):
        ax = fig.add_subplot(3, 9, k + 1, projection="3d")
        ax.set_xlim(-0.6, 0.6); ax.set_ylim(-0.6, 0.6); ax.set_zlim(-1.0, 0.8)
        ax.view_init(elev=12, azim=-70); ax.set_box_aspect((1, 1, 1.4))
        ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
        ax.set_title(f"A{k + 1:02d}\n" + textwrap.fill(NAMES[k], 20), fontsize=8.5, family="serif")
        lines.append([ax.plot([], [], [], color=COLOR, lw=1.8)[0] for _ in BONES])
    fig.subplots_adjust(left=0.0, right=1.0, top=0.92, bottom=0.0, wspace=0.0, hspace=0.32)
    w, h = fig.canvas.get_width_height()

    outputs = []
    if args.mp4:
        outputs.append(["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-crf", "26", "-preset", "slow",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(REPO / args.mp4)])
    if args.gif:
        outputs.append(["-vf", "scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=32:stats_mode=diff[p];"
                        "[b][p]paletteuse=dither=none:diff_mode=rectangle", "-loop", "0", str(Path(args.gif).resolve())])
    procs = [subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}",
                               "-r", str(FPS), "-i", "-", *o], stdin=subprocess.PIPE) for o in outputs]
    for f in range(n):
        for k in range(27):
            p = poses[k][f]
            x, y, z = p[:, 0], p[:, 2], -p[:, 1]      # MM-Fi: x right, y down, z depth -> plot (x, z, up)
            for line, (a, b) in zip(lines[k], BONES):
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
