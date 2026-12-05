"""RecallPose on another frozen Wi-Fi pose backbone (Figure "backbone portability", XRoom).

    python scripts/retrieve.py --config configs/recallpose/xroom.yaml          # teacher + retrieval trace
    python baselines/backbones/adapt_backbone.py --config configs/recallpose/xroom.yaml \
        --family metafi --set seed=42          # after: bash baselines/backbones/setup.sh

The pose teacher, the medoid assignments and the Viterbi offsets come from the RecallPose retrieval of the
same config. Only the backbone changes: its native features replace RecallPose's features, its frozen pose is
the base, and the root teacher is re-anchored on its own smoothed frozen root. Trains a fixed number of epochs
(``backbone_epochs``) and writes work/<name>/backbones/<family>/seed<seed>/{adapter.pt, pred.npz, metrics.json}.
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / 'scripts'), str(Path(__file__).resolve().parent)]
from _common import parser, resolve, setup  # noqa: E402
from adapter import BackboneAdapter, adapter_loss  # noqa: E402
from zoo import FAMILIES, NativeBoundary, load_recording_inputs  # noqa: E402
from recallpose.adapt.trainer import cosine_with_warmup  # noqa: E402
from recallpose.data.mmfi import load_ground_truth, split_recordings  # noqa: E402
from recallpose.eval.metrics import recording_errors, summarize  # noqa: E402
from recallpose.retrieval.bank import CONTEXT, TARGET_STRIDE, WINDOW, lowest_foot  # noqa: E402

STRIDE = 16   # adaptation windows: 33 frames, stride 16


def folder(cfg, rid):
    return Path(cfg['data']['xroom_root'] if rid.startswith('XRoom/') else cfg['data']['mmfi_root']) / rid


def encode_recordings(boundary, cfg, rids, device):
    out = {}
    for rid in rids:
        inputs, frames = load_recording_inputs(folder(cfg, rid), boundary.family)
        feats, pose = boundary.extract(inputs, device)
        out[rid] = (feats, pose, frames)
    return out


def source_memory(boundary, cfg, trace, target_rids, device):
    """Native features of the retrieved source segments, mixed with the teacher's weights and offsets."""
    rids, seg = [str(r) for r in trace['medoid_rids']], trace['segment_starts']
    segments = [None] * len(rids)
    for rid in sorted(set(rids)):   # one recording at a time: only the pooled per-joint view is kept
        inputs, frames = load_recording_inputs(folder(cfg, rid), boundary.family)
        dense = boundary.pooled(boundary.extract(inputs, device)[0])
        del inputs
        lookup = {int(f): k for k, f in enumerate(frames)}
        for i in (i for i, r in enumerate(rids) if r == rid):
            # frames a backbone cannot encode (RePos: 0..3) reuse its first encodable frame
            segments[i] = torch.stack([dense[lookup.get(f, 0)] for f in range(seg[i], seg[i] + CONTEXT)])
    segments = torch.stack(segments)                                     # [M, 99, 17, D]
    T = int(trace['offsets'].shape[-1] - 1) * TARGET_STRIDE + WINDOW
    starts = np.arange(0, T - WINDOW + 1, TARGET_STRIDE)
    hann = torch.as_tensor(np.hanning(WINDOW + 2)[1:-1], dtype=torch.float32)
    cover = torch.zeros(T)
    for s in starts:
        cover[s:s + WINDOW] += hann
    within = torch.arange(WINDOW)
    memory = {}
    for n, rid in enumerate(target_rids):
        keep = trace['medoid_index'][n] >= 0
        m = torch.as_tensor(trace['medoid_index'][n][keep])
        w = torch.as_tensor(trace['weights'][n][keep]).float()
        off = torch.as_tensor(trace['offsets'][n][keep])
        acc = torch.zeros((T, *segments.shape[2:]))
        for i, s in enumerate(starts):
            mix = (w.view(-1, 1, 1, 1) * segments[m[:, None], off[:, i][:, None] + within]).sum(0)
            acc[s:s + WINDOW] += hann.view(-1, 1, 1) * mix
        memory[rid] = acc / cover.view(-1, 1, 1)
    return memory


def build_windows(cfg, target, teacher, floor):
    """Per-recording arrays and the adaptation windows over each backbone's encodable frames."""
    rec, windows = {}, []
    t_rids = [str(r) for r in teacher['rids']]
    disp = teacher['root'] - uniform_filter1d(teacher['frozen_root'], 33, axis=1, mode='nearest')
    for rid, (feats, frozen, frames) in target.items():
        j, first = t_rids.index(rid), int(frames[0])
        rel = teacher['pose'][j, first:].astype(np.float32)
        root = uniform_filter1d(frozen[:, 0].numpy(), 33, axis=0, mode='nearest') + disp[j, first:]
        root[:, 1] += floor - lowest_foot(rel + root[:, None])
        rec[rid] = dict(feature=feats, frozen=frozen, teacher_rel=torch.as_tensor(rel),
                        teacher_root=torch.as_tensor(root, dtype=torch.float32), first=first)
        n = len(frames)
        windows += [(rid, s, min(s + WINDOW, n)) for s in range(0, n, STRIDE)]
    return rec, windows


def batch(items, rec, memory, device):
    cols = [[] for _ in range(8)]
    for rid, a, b in items:
        r, L = rec[rid], b - a
        first = r['first']

        def pad(x):
            out = torch.zeros((WINDOW, *x.shape[1:]))
            out[:L] = x[a:b]
            return out
        p0 = r['frozen'][a]
        for col, v in zip(cols, (pad(r['feature']), pad(r['frozen']), pad(memory[rid][first:]),
                                 p0 - p0[:1], p0[0], pad(r['teacher_rel']), pad(r['teacher_root']),
                                 torch.arange(WINDOW) < L)):
            col.append(v)
    return [torch.stack(c).to(device) for c in cols]


@torch.no_grad()
def predict(model, rec, windows, memory, device):
    model.eval()
    sums = {rid: torch.zeros_like(r['frozen'], dtype=torch.float64) for rid, r in rec.items()}
    counts = {rid: torch.zeros(len(r['frozen'])) for rid, r in rec.items()}
    for s in range(0, len(windows), 8):
        items = windows[s:s + 8]
        out = model(*batch(items, rec, memory, device))[2].double().cpu()
        for row, (rid, a, b) in enumerate(items):
            sums[rid][a:b] += out[row, :b - a]
            counts[rid][a:b] += 1
    return {rid: (sums[rid] / counts[rid][:, None, None]).float() for rid in rec}


def main():
    ap = parser(__doc__)
    ap.add_argument('--family', required=True, choices=list(FAMILIES))
    ap.add_argument('--checkpoints', default='weights/backbones', help='directory with <family>.pt')
    ap.add_argument('--adapter', help='evaluate a trained adapter instead of training')
    args = ap.parse_args()
    cfg, work, device = setup(args)
    seed, epochs = int(cfg['seed']), int(cfg.get('backbone_epochs', 7))
    out = work / 'backbones' / args.family / f'seed{seed}'
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(42)
    boundary = NativeBoundary(args.family, resolve(args.checkpoints), device)
    teacher = np.load(work / 'teacher.npz')
    trace = np.load(work / 'retrieval_trace.npz')
    floor = json.loads((work / 'retrieval.json').read_text())['floor_m']
    target_rids = [str(r) for r in trace['target_rids']]
    test = [f'{r[1]}/{r[2]}/{r[3]}' for r in split_recordings(cfg, 'test')]
    target = encode_recordings(boundary, cfg, test, device)
    memory = source_memory(boundary, cfg, trace, target_rids, device)
    rec, windows = build_windows(cfg, target, teacher, floor)
    dim = int(rec[test[0]]['feature'].shape[-1])
    boundary.hook.remove()
    del boundary
    torch.cuda.empty_cache()

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = BackboneAdapter(dim, {'hpeli': 'global', 'metafi': 'joint_slots'}.get(args.family, 'joint')).to(device)
    if args.adapter:
        model.load_state_dict(torch.load(args.adapter, map_location='cpu', weights_only=False)['model'])
    else:
        a = cfg['adapt']
        opt = torch.optim.AdamW(model.parameters(), lr=a['lr'], weight_decay=a['weight_decay'])
        sched = cosine_with_warmup(opt, epochs, a['warmup_epochs'])
        for epoch in range(1, epochs + 1):
            model.train()
            perm = np.random.permutation(len(windows))
            for s in range(0, len(perm), cfg['batch_size']):
                b = batch([windows[i] for i in perm[s:s + cfg['batch_size']]], rec, memory, device)
                relative, root, _ = model(*b)
                loss = adapter_loss(relative, root, b[5], b[6], b[3], b[7], cfg['adapt']['loss_weights']['bone'])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            print(f'{args.family} epoch {epoch}/{epochs}: last loss {float(loss):.4f}', flush=True)
        torch.save({'model': model.state_dict(), 'epoch': epochs}, out / 'adapter.pt')

    pred = predict(model, rec, windows, memory, device)
    rids = sorted(pred)
    first = rec[rids[0]]['first']
    pose = {name: torch.stack([v[r] for r in rids]).numpy()
            for name, v in (('adapted', pred), ('frozen', {r: rec[r]['frozen'] for r in rids}))}
    np.savez_compressed(out / 'pred.npz', rids=np.array(rids), first_frame=first,
                        pred=pose['adapted'] - pose['adapted'][:, :, :1], root=pose['adapted'][:, :, 0],
                        pred_frozen=pose['frozen'] - pose['frozen'][:, :, :1], root_frozen=pose['frozen'][:, :, 0])
    gt = np.stack([load_ground_truth(cfg, r)[first:] for r in rids])
    subjects = [r.split('/')[1] for r in rids]
    metrics = {name: summarize(recording_errors(p - p[:, :, :1], gt, p[:, :, 0]), subjects, cfg['report_subsets'])
               for name, p in pose.items()}
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))


if __name__ == '__main__':
    main()
