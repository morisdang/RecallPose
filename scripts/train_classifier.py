"""Train the A-DC action classifier on source CSI windows (33 frames, stride 33).

    python scripts/train_classifier.py --config configs/recallpose/e04.yaml --set classifier.seed=43
writes work/<name>/classifier_seed<seed>.pt, the checkpoint after the last epoch. With ``classifier.selection_split``
set, the epoch with the best recording Top-5 accuracy on that split is kept (ties: Top-3, Top-1, macro F1).
"""

import json
import math

import numpy as np
import torch
import torch.nn.functional as F

from _common import parser, seed_everything, setup
from recallpose.data.csi_cache import build_cache, load_cache
from recallpose.models.classifier import ADCClassifier


def windows(cache, window=33):
    x = torch.as_tensor(cache['series'])
    starts = range(0, x.shape[-1] - window + 1, window)
    w = torch.stack([x[:, :, s:s + window] for s in starts], 1)            # [N, W, 342, 33]
    y = torch.as_tensor(cache['action']).long()[:, None].expand(-1, len(starts))
    rec = torch.arange(len(x))[:, None].expand(-1, len(starts))
    return w.flatten(0, 1), y.flatten(), rec.flatten()


@torch.no_grad()
def recording_metrics(model, x, y, rec, device):
    model.eval()
    logits = torch.cat([model(b.to(device)).cpu() for b in x.split(1024)])
    n = int(rec.max()) + 1
    mean = torch.zeros(n, logits.shape[1]).index_add_(0, rec, logits) / torch.bincount(rec, minlength=n)[:, None]
    labels = torch.zeros(n, dtype=torch.long).index_put_((rec,), y)
    ranked = mean.argsort(1, descending=True)
    top = {k: float((ranked[:, :k] == labels[:, None]).any(1).float().mean()) for k in (1, 3, 5)}
    pred = ranked[:, 0]
    f1 = []
    for c in labels.unique():
        tp = float(((pred == c) & (labels == c)).sum())
        p_, r_ = tp / max(1, int((pred == c).sum())), tp / max(1, int((labels == c).sum()))
        f1.append(0.0 if tp == 0 else 2 * p_ * r_ / (p_ + r_))
    return {'top1': top[1], 'top3': top[3], 'top5': top[5], 'macro_f1': float(np.mean(f1))}


def main():
    args = parser(__doc__).parse_args()
    cfg, out, device = setup(args)
    c = cfg['classifier']
    selection = c.get('selection_split')
    caches = {}
    for split in ('source',) + ((selection,) if selection else ()):
        name = 'target' if split in ('test', 'target') else split
        path = out / f'csi_{name}.npz'
        if not path.exists():
            build_cache(cfg, 'target' if name == 'target' else split, path, cfg['num_workers'])
        caches[split] = load_cache(path)
    seed_everything(int(c['seed']))
    x, y, _ = windows(caches['source'])
    if selection:
        sx, sy, srec = windows(caches[selection])
    model = ADCClassifier(double_center=cfg['classifier'].get('double_center', True)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=c['lr'], weight_decay=c['weight_decay'])
    E, W, floor = c['epochs'], c['warmup_epochs'], c['min_lr_ratio']

    def factor(e):
        if W and e < W:
            return (e + 1) / W
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(max((e - W) / max(1, E - W), 0.0), 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    generator = torch.Generator().manual_seed(int(c['loader_seed']))
    best, history = None, []
    for epoch in range(1, E + 1):
        model.train()
        order = torch.randperm(len(x), generator=generator)
        losses = []
        for i in range(0, len(order) - c['batch_size'] + 1, c['batch_size']):
            idx = order[i:i + c['batch_size']]
            loss = F.cross_entropy(model(x[idx].to(device)), y[idx].to(device), label_smoothing=c['label_smoothing'])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss))
        scheduler.step()
        path = out / f"classifier_seed{c['seed']}.pt"
        if not selection:
            history.append({'epoch': epoch, 'train_loss': float(np.mean(losses))})
            torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch}, path)
            print(json.dumps(history[-1]), flush=True)
            continue
        m = recording_metrics(model, sx, sy, srec, device)
        history.append({'epoch': epoch, **m})
        key = (m['top5'], m['top3'], m['top1'], m['macro_f1'])
        if best is None or key > best:
            best = key
            torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch, 'metrics': m}, path)
        print(json.dumps(history[-1]), flush=True)
    (out / f"classifier_seed{c['seed']}_history.json").write_text(json.dumps(history, indent=1))


if __name__ == '__main__':
    main()
