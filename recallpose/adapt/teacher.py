"""Per-recording teacher produced by ``scripts/retrieve.py``."""

import numpy as np
import torch

from ..data.mmfi import opaque_recording_id


class TeacherBank:
    """Pose teacher [T,17,3], root teacher [T,3] and retrieved source features [T,D] per recording.

    Keys are the recording ids and their opaque target-side aliases.
    """

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            rids = [str(r) for r in z['rids']]
            arrays = [torch.as_tensor(z[k], dtype=torch.float32) for k in ('pose', 'root', 'features')]
        self.index = {}
        for i, r in enumerate(rids):
            self.index[r] = self.index[opaque_recording_id(r)] = i
        self.pose, self.root, self.features = arrays

    def batch(self, recording_ids, frames, device):
        """Slice windows. Padded frames (id -1) read frame 0 for pose/root and zeros for features."""
        rows = torch.tensor([self.index[r] for r in recording_ids])
        f = frames.clamp_min(0)
        pose = self.pose[rows[:, None], f]
        root = self.root[rows[:, None], f]
        feats = self.features[rows[:, None], f] * (frames >= 0)[..., None]
        return pose.to(device), root.to(device), feats.to(device)
