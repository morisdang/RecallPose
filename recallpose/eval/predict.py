"""Frozen-estimator outputs stitched over whole recordings (overlapping windows averaged per frame)."""

import torch

from ..data.mmfi import make_loader
from .metrics import FrameStitcher


@torch.inference_mode()
def frozen_outputs(model, dataset, device, batch_size=8, num_workers=8, features=False):
    """Returns rids and stitched pelvis-relative pose [N,T,17,3], root [N,T,3] (and features [N,T,D])."""
    stitch = FrameStitcher()
    model.eval()
    for batch in make_loader(dataset, batch_size, train=False, num_workers=num_workers):
        pose, state = model(batch['csi'].unsqueeze(-1).to(device), batch['lengths'].to(device))
        values = {'rel': (pose - pose[:, :, :1]).float(), 'root': state.root.float()}
        if features:
            values['feat'] = state.temporal_features.mean(dim=2).float()
        stitch.add(batch['recording_id'], batch['frames'], **values)
    rids, rel = stitch.result('rel')
    out = {'rids': rids, 'rel': rel, 'root': stitch.result('root')[1]}
    if features:
        out['features'] = stitch.result('feat')[1]
    return out
