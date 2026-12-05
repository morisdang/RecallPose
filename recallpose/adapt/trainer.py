"""Stage 2: train the RecallPose adapter on unlabeled target CSI toward the retrieved teacher."""

import json
import math
from pathlib import Path

import numpy as np
import torch

from ..eval.metrics import FrameStitcher
from .losses import stage2_loss


def cosine_with_warmup(optimizer, epochs, warmup):
    def factor(e):
        if warmup and e < warmup:
            return (e + 1) / warmup
        progress = (e - warmup + 1) / max(1, epochs - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def run_windows(model, loader, bank, device):
    """Adapter (and frozen) outputs stitched per physical frame."""
    stitch = FrameStitcher()
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            pose, root, feats = bank.batch(batch['recording_id'], batch['frames'], device)
            out = model(batch['csi'].unsqueeze(-1).to(device), batch['lengths'].to(device), pose, root, feats)
            stitch.add(batch['recording_id'], batch['frames'], rel=out['relative'].float(), root=out['root'].float(),
                       frozen_rel=out['frozen_relative'].float(), frozen_root=out['frozen_root'].float())
    return stitch


def stitched_outputs(stitch):
    rids, rel = stitch.result('rel')
    out = {'rids': rids, 'rel': rel, 'root': stitch.result('root')[1],
           'frozen_rel': stitch.result('frozen_rel')[1], 'frozen_root': stitch.result('frozen_root')[1]}
    return out


def absolute_mpjpe(stitch, gt_lookup, frozen=False):
    o = stitched_outputs(stitch)
    rel, root = (o['frozen_rel'], o['frozen_root']) if frozen else (o['rel'], o['root'])
    gt = np.stack([gt_lookup(r) for r in o['rids']]).astype(np.float64)
    return float(np.linalg.norm(rel + root[:, :, None] - gt, axis=-1).mean() * 1000)


def train(model, train_loader, val_loader, bank, gt_lookup, cfg, out_dir, device):
    """Adapter training; keeps the adapter after the last epoch (``select: last``, default).

    ``cfg``: epochs, warmup_epochs, lr, weight_decay, loss_weights, select ('last'|'val');
    ``select: val`` also needs patience and min_delta and keeps the lowest validation absolute MPJPE.
    The frozen estimator (adapter disabled) is the epoch-0 candidate when selecting on validation.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=cfg['weight_decay'],
                                  fused=device.type == 'cuda')
    scheduler = cosine_with_warmup(optimizer, cfg['epochs'], cfg['warmup_epochs'])
    select = cfg.get('select', 'last')
    history = []

    def save(epoch, value, use_adapter):
        state = model.adapter_state_dict()
        state['target_prompt_scale'] = torch.tensor(1.0 if use_adapter else 0.0)
        torch.save({'model_state_dict': state, 'epoch': epoch, 'selection_value': value}, out_dir / 'adapter.pt')

    best, best_epoch, stale = math.inf, 0, 0
    if select == 'val':
        best = absolute_mpjpe(run_windows(model, val_loader, bank, device), gt_lookup, frozen=True)
        save(0, best, False)
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        totals = {}
        for batch in train_loader:
            pose, root, feats = bank.batch(batch['recording_id'], batch['frames'], device)
            out = model(batch['csi'].unsqueeze(-1).to(device), batch['lengths'].to(device), pose, root, feats)
            loss, parts = stage2_loss(out, cfg['loss_weights'])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            for k, v in parts.items():
                totals[k] = totals.get(k, 0.0) + v / len(train_loader)
        scheduler.step()
        record = {'epoch': epoch, **totals}
        if select == 'val':
            value = absolute_mpjpe(run_windows(model, val_loader, bank, device), gt_lookup)
            record['val_abs_mpjpe'] = value
            if value < best - cfg['min_delta']:
                best, best_epoch, stale = value, epoch, 0
                save(epoch, value, True)
            else:
                stale += 1
        history.append(record)
        print(json.dumps(record), flush=True)
        if select == 'val' and cfg.get('patience') and stale >= cfg['patience']:
            break
    if select == 'last':
        save(cfg['epochs'], None, True)
        best_epoch = cfg['epochs']
    (out_dir / 'history.json').write_text(json.dumps({'selected_epoch': best_epoch, 'history': history}, indent=1))
    state = torch.load(out_dir / 'adapter.pt', map_location='cpu')['model_state_dict']
    model.load_adapter_state_dict(state)
    return model
