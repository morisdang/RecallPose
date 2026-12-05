"""Supervised training of the source estimator on labelled source scenes."""

import json
import math

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from .objective import source_loss


def pelvis_statistics(dataset):
    """Mean and std of the ground-truth pelvis over every frame of every training recording."""
    folders = sorted({it['folder'] for it in dataset.items})
    pelvis = np.concatenate([np.load(f'{f}/ground_truth.npy', mmap_mode='r')[:, 0].astype(np.float64)
                             for f in folders])
    mean = pelvis.mean(0)
    std = np.sqrt(np.maximum((pelvis ** 2).mean(0) - mean ** 2, 1e-8))
    return torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)


def init_weights(model):
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.xavier_normal_(m.weight)
        elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
    model.reset_parameters()


def cosine_warmup(optimizer, epochs, warmup):
    def factor(e):
        if e < warmup:
            return (e + 1) / warmup
        return 0.5 * (1.0 + math.cos(math.pi * (e - warmup) / max(1, epochs - warmup)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


@torch.no_grad()
def validation_mpjpe(model, loader, device):
    """Absolute MPJPE (mm) over every valid frame of every validation window."""
    model.eval()
    total, count = 0.0, 0
    for b in loader:
        pose, state = model(b['csi'].unsqueeze(-1).to(device), b['lengths'])
        err = torch.linalg.vector_norm(pose - b['pose'].to(device), dim=-1).mean(-1)
        valid = state.valid_time_mask
        total += float(err[valid].sum())
        count += int(valid.sum())
    return 1000.0 * total / count


def train(model, train_loader, val_loader, cfg, out_dir, device):
    """cfg: the ``train`` block of a source config. Saves ``pose.pt``.

    Without ``val_loader`` the checkpoint after the last epoch is kept. With one, the checkpoint with the
    lowest validation MPJPE is kept, with early stopping after ``patience`` epochs without a
    ``min_delta`` improvement.
    """
    steps = cfg['batch_size'] // cfg['micro_batch_size']
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    sched = cosine_warmup(opt, cfg['epochs'], cfg['warmup_epochs'])
    best, stale, history = math.inf, 0, []
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        opt.zero_grad()
        losses = []
        for i, b in enumerate(tqdm(train_loader, desc=f'epoch {epoch}', leave=False), 1):
            pose, state = model(b['csi'].unsqueeze(-1).to(device), b['lengths'])
            loss, _ = source_loss(pose, state.frame_pose, b['pose'].to(device), state.valid_time_mask,
                                  cfg.get('loss_weights'))
            (loss / steps).backward()
            losses.append(float(loss))
            if i % steps == 0:   # trailing micro-batches of an incomplete effective batch are dropped
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
        sched.step()
        history.append({'epoch': epoch, 'train_loss': float(np.mean(losses))})
        if val_loader is None:
            torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch}, out_dir / 'pose.pt')
        else:
            val = validation_mpjpe(model, val_loader, device)
            history[-1]['val_mpjpe_mm'] = val
            if val < best:
                torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch, 'val_mpjpe_mm': val},
                           out_dir / 'pose.pt')
            stale = 0 if val < best - cfg['min_delta'] else stale + 1
            best = min(best, val)
        print(json.dumps(history[-1]))
        (out_dir / 'history.json').write_text(json.dumps(history, indent=1))
        if val_loader is not None and cfg.get('patience') and stale >= cfg['patience']:
            break
    return history[-1]
