"""Pose-motion helpers: action axes, motion period, clip descriptor and k-medoids."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from ..models.pose_net import SKELETON_EDGES

MIN_DIST_FRAC, PROMINENCE = 0.6, 0.3


def pelvis_relative(gt):
    return gt - gt[..., :1, :]


def fit_action_axes(gt, actions, num_actions=27):
    """Per-action mean pose and first principal motion axis from source GT [N,T,17,3]."""
    rel = pelvis_relative(gt)
    mean_pose, axis = {}, {}
    for a in sorted(set(int(x) for x in actions)):
        x = rel[actions == a]
        mean_pose[a] = x.reshape(-1, 17, 3).mean(0)
        xc = (x - x.mean(1, keepdims=True)).reshape(-1, 51)
        axis[a] = np.linalg.svd(xc[::3], full_matrices=False)[2][0]
    present = sorted(mean_pose)
    fill = np.mean([mean_pose[a] for a in present], 0)
    for a in range(num_actions):            # protocol subsets: absent actions get the mean pose
        if a not in mean_pose:
            mean_pose[a], axis[a] = fill, axis[present[0]]
    return mean_pose, axis


def _z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / (x.std() + 1e-9)


def acf_period(x, lo=8, hi=60):
    """Dominant period (frames): the highest local maximum of the autocorrelation in [lo, hi]."""
    x = np.asarray(x, float)
    x = x[:, None] if x.ndim == 1 else x
    x = x - x.mean(0)
    d = (x * x).sum(0) + 1e-12
    acf = np.array([((x[l:] * x[:-l]).sum(0) / d).mean() for l in range(1, hi + 2)])
    best, lag = -np.inf, 20
    for l in range(lo, hi + 1):
        if acf[l - 1] > acf[l - 2] and acf[l - 1] >= acf[l] and acf[l - 1] > best:
            best, lag = acf[l - 1], l
    return lag


def half_period(rel_seq, action, mean_pose, axis, smooth=3):
    """Half of the motion period of one source recording, from its projection on the action axis."""
    proj = (rel_seq - mean_pose[action]).reshape(len(rel_seq), -1) @ axis[action]
    return max(3, int(round(acf_period(_z(uniform_filter1d(proj, smooth, mode='nearest'))) / 2)))


def _resample(values, n):
    flat = values.reshape(values.shape[0], -1).transpose(0, 1)[None]
    out = F.interpolate(flat, size=n, mode='linear', align_corners=True)[0].transpose(0, 1)
    return out.reshape(n, *values.shape[1:])


def _skeleton_height(pose):
    lengths = torch.stack([(pose[:, c] - pose[:, p]).norm(dim=-1) for p, c in SKELETON_EDGES], 1).mean(0)
    return (0.5 * (lengths[0:3].sum() + lengths[3:6].sum()) + lengths[6:10].sum()).clamp_min(1e-6)


def canonicalize(pose):
    """Body-frame, height-normalised pelvis-relative pose and root track of one clip [T,17,3]."""
    pose = torch.as_tensor(pose, dtype=torch.float32)
    root = pose[:, 0]
    relative = pose - root[:, None]
    ref = relative[:5].mean(0)
    lateral = F.normalize((ref[1] - ref[4]) + (ref[14] - ref[11]), dim=-1, eps=1e-8)
    up_hint = F.normalize(ref[8] - ref[0], dim=-1, eps=1e-8)
    forward = F.normalize(torch.cross(lateral, up_hint, dim=-1), dim=-1, eps=1e-8)
    up = F.normalize(torch.cross(forward, lateral, dim=-1), dim=-1, eps=1e-8)
    basis = torch.stack((lateral, up, forward), dim=-1)
    height = _skeleton_height(pose)
    return relative @ basis / height, (root - root[:1]) @ basis / height


def motion_descriptor(pose, samples=7):
    """Articulation, bone-rotation and root motion of a clip relative to its first frame."""
    relative, root = canonicalize(pose)
    bones = torch.stack([F.normalize(relative[:, c] - relative[:, p], dim=-1, eps=1e-8)
                         for p, c in SKELETON_EDGES], 1)
    parts = (_resample(relative - relative[:1], samples), _resample(bones - bones[:1], samples),
             _resample(root, samples))
    return torch.cat([v.flatten() / np.sqrt(v.numel()) for v in parts])


def kmedoids(distance, k, max_iterations=25):
    """Deterministic PAM-style k-medoids; returns indices of real clips."""
    n = distance.shape[0]
    medoids = [int(distance.sum(1).argmin())]
    while len(medoids) < k:
        nearest = distance[:, medoids].amin(1)
        nearest[torch.tensor(medoids)] = -1.0
        medoids.append(int(nearest.argmax()))
    for _ in range(max_iterations):
        assignment = distance[:, medoids].argmin(1)
        updated = []
        for c in range(k):
            members = torch.nonzero(assignment == c).flatten()
            if members.numel() == 0:
                nearest = distance[:, medoids].amin(1)
                nearest[torch.tensor(medoids)] = -1.0
                updated.append(int(nearest.argmax()))
            else:
                updated.append(int(members[distance[members][:, members].sum(1).argmin()]))
        if updated == medoids:
            break
        medoids = updated
    return medoids


def lowest_foot(pose_abs, ankles=(3, 6), pct=95):
    """Floor-contact height of a recording: 95th percentile over frames of the lower ankle (y down)."""
    return float(np.percentile(pose_abs[:, list(ankles), 1].max(1), pct))
