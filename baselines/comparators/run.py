"""Run a test-time adaptation comparator from the frozen source estimator.

    # once: source preparation of TTT-CSI and SFDA-HPE on labelled E01-E03
    python baselines/comparators/run.py prepare --method ttt_csi  --config configs/recallpose/e04.yaml
    python baselines/comparators/run.py prepare --method sfda_hpe --config configs/recallpose/e04.yaml
    # adaptation on the config's unlabeled target CSI (target_epochs: E04 20, XRoom 7), then prediction
    python baselines/comparators/run.py adapt --method adabn --config configs/recallpose/e04.yaml
    python baselines/comparators/run.py adapt --method ttt_csi --config configs/recallpose/xroom.yaml

Writes work/<name>/comparators/<method>/{adapted.pt, pred.npz, metrics.json}; score with scripts/score.py.
"""

import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / 'scripts')]
from _common import resolve, seed_everything, setup  # noqa: E402
from methods import (SFDAMethod, TTTMethod, adabn, ema_update, mask_csi, protect_losses,  # noqa: E402
                     source_support, target_loss)
from recallpose.data.mmfi import (CSIWindowDataset, load_ground_truth, make_loader, recording_frames,  # noqa: E402
                                  split_dataset, split_recordings)
from recallpose.eval.metrics import FrameStitcher, recording_errors, summarize  # noqa: E402
from recallpose.models.pose_net import load_source_model  # noqa: E402
from recallpose.source.objective import source_loss  # noqa: E402
from recallpose.utils.config import load_config  # noqa: E402

# Supervised articulation terms of the source objective; the root localizer is not trained here.
PREPARE_WEIGHTS = {'root_position': 0.0}


def adam_step(optimizer, params, loss):
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in params if p.grad is not None], 1.0, error_if_nonfinite=True)
    optimizer.step()


def build(method, cfg, c, device):
    torch.manual_seed(0)
    backbone = load_source_model(resolve(cfg['source_model']['checkpoint']), device)
    if method == 'adabn':
        return backbone
    torch.manual_seed(0)
    if method == 'ttt_csi':
        return TTTMethod(backbone, c['ttt_csi']['mask_width']).to(device)
    gt = [load_ground_truth(cfg, f'{r[1]}/{r[2]}/{r[3]}') for r in split_recordings(cfg, 'source')]
    return SFDAMethod(backbone, **source_support(gt)).to(device)


def prepare(method, cfg, c, device, path):
    model = build(method, cfg, c, device)
    params = model.configure('prepare')
    opt = torch.optim.Adam(params, lr=c['prepare']['lr'][method], weight_decay=0.0)
    data = CSIWindowDataset(split_recordings(cfg, 'source'), window=33, stride=33, labels=True)
    loader = make_loader(data, batch_size=1, train=True, seed=c['seed'], num_workers=cfg['num_workers'])
    mask_gen = torch.Generator().manual_seed(c['seed'])
    random.seed(c['seed'])
    np.random.seed(c['seed'])
    torch.manual_seed(c['seed'])
    for epoch in range(1, c['prepare']['epochs'] + 1):
        total = 0.0
        for b in loader:
            x, lengths = b['csi'].unsqueeze(-1).to(device), b['lengths']
            gt = b['pose'].to(device)
            opt.zero_grad(set_to_none=True)
            if method == 'ttt_csi':
                pose, state = model(x, lengths)
                loss = source_loss(pose, state.frame_pose, gt, state.valid_time_mask, PREPARE_WEIGHTS)[0]
                loss = loss + model.reconstruction_loss(x[..., 0][state.valid_time_mask], mask_gen)
            else:
                valid = torch.arange(x.shape[1], device=device)[None] < lengths.to(device)[:, None]
                loss = model.source_loss(x, lengths, gt, valid)
            adam_step(opt, params, loss)
            total += float(loss)
        print(f'{method} prepare epoch {epoch}: loss {total / len(loader):.4f}')
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict()}, path)


def target_epochs(cfg, c):
    """Epochs over the unlabeled target CSI for TTT-CSI and SFDA-HPE, set per target scene."""
    return int(c['target_epochs'][cfg['data']['splits']['target']['scene']])


def adapt(method, cfg, c, device, prepared):
    """AdaBN: one pass of population statistics. TTT-CSI / SFDA-HPE: ``target_epochs`` epochs over the same
    target order; model, optimizer, EMA and mask RNG state carry across epochs and the last epoch is kept."""
    model = build(method, cfg, c, device)
    if method != 'adabn':
        model.load_state_dict(torch.load(prepared, map_location='cpu')['model'])
    recordings = split_recordings(cfg, 'adapt')
    mask_gen = torch.Generator().manual_seed(c['seed'])
    if method == 'adabn':
        frames = [torch.from_numpy(recording_frames(r)).unsqueeze(-1).to(device) for r in recordings]
        adabn(model, frames, c['adabn_chunk'])
        return model
    epochs = target_epochs(cfg, c)
    if method == 'ttt_csi':
        params = model.configure('target')
        opt = torch.optim.Adam(params, lr=c['ttt_csi']['lr'], weight_decay=0.0)
        for epoch in range(1, epochs + 1):
            for r in recordings:
                frames = torch.from_numpy(recording_frames(r))
                for s in range(0, len(frames), c['ttt_csi']['chunk']):
                    opt.zero_grad(set_to_none=True)
                    adam_step(opt, params, model.reconstruction_loss(frames[s:s + c['ttt_csi']['chunk']].to(device),
                                                                     mask_gen))
            print(f'ttt_csi target epoch {epoch}/{epochs}', flush=True)
        return model
    return sfda_adapt(model, cfg, c, device, mask_gen, epochs)


def sfda_adapt(model, cfg, c, device, mask_gen, epochs):
    s = c['sfda_hpe']
    source, inter, target = (copy.deepcopy(model) for _ in range(3))
    del model
    groups = {}
    for name, m in (('source', source), ('intermediate', inter), ('target', target)):
        params = m.configure(name)
        groups[name] = (params, torch.optim.Adam(params, lr=s['lr'][name], weight_decay=0.0))
    loader = make_loader(split_dataset(cfg, 'adapt', labels=False), batch_size=1, num_workers=cfg['num_workers'])
    bins = source.head.bins
    for epoch in range(1, epochs + 1):
        for b in loader:
            x, lengths = b['csi'].unsqueeze(-1).to(device), b['lengths']
            valid = torch.arange(x.shape[1], device=device)[None] < lengths.to(device)[:, None]
            strong, _ = mask_csi(x[..., 0].reshape(-1, *x.shape[2:5]), mask_gen, s['mask_width'])
            strong = strong.reshape_as(x[..., 0]).unsqueeze(-1)
            for name in ('source', 'intermediate'):
                groups[name][1].zero_grad(set_to_none=True)
            sr_loss, in_loss = protect_losses(source.distribution(strong, lengths)[0],
                                              inter.distribution(strong, lengths)[0], valid, bins)
            sr_loss.backward()
            in_loss.backward()
            for name in ('source', 'intermediate'):
                params, opt = groups[name]
                torch.nn.utils.clip_grad_norm_([p for p in params if p.grad is not None], 1.0, error_if_nonfinite=True)
                opt.step()
            with torch.no_grad():
                teacher = inter.distribution(strong, lengths)[0]
            groups['target'][1].zero_grad(set_to_none=True)
            adam_step(groups['target'][1], groups['target'][0],
                      target_loss(target.distribution(strong, lengths)[0], teacher, valid, bins))
            ema_update(inter, target, s['ema'])
        print(f'sfda_hpe target epoch {epoch}/{epochs}', flush=True)
    return inter   # SFDA-HPE outputs the intermediate model


@torch.no_grad()
def predict(model, cfg, c, device):
    model.eval()
    stitch = FrameStitcher()
    loader = make_loader(split_dataset(cfg, 'test'), c['export_batch_size'],
                         num_workers=cfg['num_workers'])
    for b in loader:
        pose = model(b['csi'].unsqueeze(-1).to(device), b['lengths'])[0].double()
        stitch.add(b['recording_id'], b['frames'], rel=pose - pose[:, :, :1], root=pose[:, :, 0])
    rids, rel = stitch.result('rel')
    return rids, rel, stitch.result('root')[1]


def main():
    from _common import parser
    ap = parser(__doc__)
    ap.add_argument('stage', choices=['prepare', 'adapt'])
    ap.add_argument('--method', required=True, choices=['adabn', 'ttt_csi', 'sfda_hpe'])
    ap.add_argument('--comparators', default='configs/baselines/comparators.yaml')
    args = ap.parse_args()
    cfg, work, device = setup(args)
    c = load_config(resolve(args.comparators))
    seed_everything(c['seed'])
    prepared = resolve(c['prepared_dir']) / f'{args.method}.pt'
    if args.stage == 'prepare':
        if args.method == 'adabn':
            raise SystemExit('AdaBN has no source preparation')
        return prepare(args.method, cfg, c, device, prepared)
    model = adapt(args.method, cfg, c, device, prepared)
    out = work / 'comparators' / args.method
    out.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict()}, out / 'adapted.pt')
    rids, rel, root = predict(model, cfg, c, device)
    np.savez_compressed(out / 'pred.npz', rids=np.array(rids), pred=rel.astype(np.float32),
                        root=root.astype(np.float32))
    gt = np.stack([load_ground_truth(cfg, r) for r in rids])
    metrics = summarize(recording_errors(rel.astype(np.float32), gt, root), [r.split('/')[1] for r in rids],
                        cfg['report_subsets'])
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))


if __name__ == '__main__':
    main()
