"""Pose metrics (mm). All tables use frame-level means over recordings of equal length.

rel : MPJPE after subtracting the pelvis from prediction and ground truth
pa  : MPJPE after per-frame similarity Procrustes alignment (scale, rotation, translation)
abs : MPJPE of the absolute pose (pelvis-relative pose + predicted root)
"""

import numpy as np
import torch


def procrustes_error(pred, gt):
    """pred, gt [F, J, 3] -> per-frame PA joint error (reflection-corrected Kabsch with scale)."""
    pc = pred - pred.mean(1, keepdims=True)
    gc = gt - gt.mean(1, keepdims=True)
    pn, gn = np.linalg.norm(pc, axis=(1, 2)), np.linalg.norm(gc, axis=(1, 2))
    tol = np.finfo(np.float64).eps * pred[0].size
    deg = (pn <= tol) | (gn <= tol)
    pn_s, gn_s = np.where(deg, 1.0, pn), np.where(deg, 1.0, gn)
    m = np.einsum('fji,fjk->fik', pc / pn_s[:, None, None], gc / gn_s[:, None, None])
    u, s, vt = np.linalg.svd(m)
    flip = np.linalg.det(u @ vt) < 0
    u[flip, :, -1] *= -1
    s[flip, -1] *= -1
    scale = s.sum(1) * gn_s / pn_s
    aligned = scale[:, None, None] * np.einsum('fji,fik->fjk', pc, u @ vt) + gt.mean(1, keepdims=True)
    err = np.linalg.norm(aligned - gt, axis=-1).mean(1)
    if deg.any():
        a = pred[deg] - pred[deg].mean(1, keepdims=True) + gt[deg].mean(1, keepdims=True)
        err[deg] = np.linalg.norm(a - gt[deg], axis=-1).mean(1)
    return err


def recording_errors(rel, gt, root=None):
    """rel [N,T,J,3] pelvis-relative prediction, gt [N,T,J,3], root [N,T,3] -> dict of [N,T] errors (mm)."""
    rel, gt = rel.astype(np.float64), gt.astype(np.float64)
    rp, rg = rel - rel[..., :1, :], gt - gt[..., :1, :]
    n, t = gt.shape[:2]
    out = {
        'rel': np.linalg.norm(rp - rg, axis=-1).mean(-1) * 1000,
        'pa': procrustes_error(rp.reshape(-1, *gt.shape[2:]), gt.reshape(-1, *gt.shape[2:])).reshape(n, t) * 1000,
    }
    if root is not None:
        out['abs'] = np.linalg.norm(rp + root[:, :, None].astype(np.float64) - gt, axis=-1).mean(-1) * 1000
    return out


def summarize(errors, subjects, subsets):
    """Frame-level mean of each metric inside each subject subset."""
    subjects = np.asarray(subjects)
    return {name: {m: float(v[np.isin(subjects, members)].mean()) for m, v in errors.items()}
            for name, members in subsets.items()}


class FrameStitcher:
    """Average overlapping window outputs per physical frame of each recording."""

    def __init__(self):
        self.sums, self.counts = {}, {}

    def add(self, recording_ids, frames, **values):
        frames = frames.cpu().numpy()
        for name, v in values.items():
            v = v.detach().double().cpu().numpy()
            for b, rid in enumerate(recording_ids):
                f = frames[b]
                keep = f >= 0
                key = (name, rid)
                if key not in self.sums:
                    self.sums[key] = {}
                    self.counts[key] = {}
                for frame, x in zip(f[keep], v[b][keep]):
                    self.sums[key][frame] = self.sums[key].get(frame, 0) + x
                    self.counts[key][frame] = self.counts[key].get(frame, 0) + 1

    def result(self, name):
        rids = sorted({rid for (n, rid) in self.sums if n == name})
        out = []
        for rid in rids:
            s, c = self.sums[(name, rid)], self.counts[(name, rid)]
            frames = sorted(s)
            if frames != list(range(len(frames))):
                raise ValueError(f'{rid}: missing frames')
            out.append(np.stack([s[f] / c[f] for f in frames]))
        return rids, np.stack(out)
