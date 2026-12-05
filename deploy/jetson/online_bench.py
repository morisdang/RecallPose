"""Per-window compute time of causal RecallPose inference (Section "Deployment", latency table).

    python deploy/jetson/online_bench.py --config configs/recallpose/e04.yaml --set seed=42 \
        --stride 2 --history 5 --out work/e04/online_s2_h5.json

Needs the trained adapter (work/<name>/seed<seed>/adapter.pt) and the retrieval outputs of the same
config (retrieval_encoders.pt, source_memory.npz). Streams three E04 recordings (S38/A01 warm-up,
S39/A01 and S40/A01 timed) window by window at batch 1; each window sees only the CSI received by its
last frame plus LAG frames. Reports per-stage times; run tegrastats alongside for power and memory
(see README.md). Latency = stride x 0.1 s (window period at 10 frames/s) + transfer + compute.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / 'scripts')]
from _common import parser, resolve, setup  # noqa: E402
from adapt import build_model  # noqa: E402
from classify import load_classifier  # noqa: E402
from recallpose.data.csi_cache import read_csi_raw  # noqa: E402
from recallpose.data.mmfi import read_csi_frame  # noqa: E402
from recallpose.models.retrieval_encoder import WindowEncoder  # noqa: E402
from recallpose.online import OnlineRecallPose  # noqa: E402
from recallpose.retrieval.bank import LAG, WINDOW  # noqa: E402

RECORDINGS = ('E04/S38/A01', 'E04/S39/A01', 'E04/S40/A01')


def load_recording(cfg, rid):
    d = Path(cfg['data']['mmfi_root']) / rid / 'wifi-csi'
    files = sorted(d.glob('frame*.mat'))
    raw = torch.from_numpy(np.stack([read_csi_raw(f) for f in files]))
    norm = torch.from_numpy(np.stack([read_csi_frame(str(f)) for f in files]))
    return raw, norm


def main():
    ap = parser(__doc__)
    ap.add_argument('--stride', type=int, default=2, help='frames between consecutive windows (delta_inf)')
    ap.add_argument('--history', type=int, default=5, help='A-DC windows averaged for the action evidence (N_h)')
    ap.add_argument('--warmup', type=int, default=1, help='leading recordings run but not timed')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    cfg, work, device = setup(args)
    t_setup = time.perf_counter()
    model = build_model(cfg, device)
    state = torch.load(work / f"seed{cfg['seed']}" / 'adapter.pt', map_location='cpu')
    model.load_adapter_state_dict(state.get('model_state_dict', state))
    model.eval()
    classifier = load_classifier(resolve(cfg['classifier']['checkpoint']), device)
    enc_c = WindowEncoder(57)
    enc_c.load_state_dict(torch.load(work / 'retrieval_encoders.pt', map_location='cpu')['csi'])
    with np.load(work / 'source_memory.npz') as z:
        memory = {k: z[k] for k in ('actions', 'embeddings', 'relative', 'root', 'features')}
    online = OnlineRecallPose(model, classifier, enc_c.to(device).eval(), memory,
                              topk=cfg['retrieval']['topk'], history=args.history, device=device)
    data = [(rid, *load_recording(cfg, rid)) for rid in RECORDINGS]
    t_setup = time.perf_counter() - t_setup

    rows = []
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    for i, (rid, raw, norm) in enumerate(data):
        T = len(raw)
        online.reset(T)
        got = 0
        for s in range(0, T, args.stride):
            n = min(WINDOW, T - s)
            ready = min(s + WINDOW - 1 + LAG, T - 1)
            if ready + 1 > got:              # frames arriving before this window can run
                online.receive(got, raw[got:ready + 1])
                got = ready + 1
            _, _, ms = online.step(s, norm[s:s + n])
            if i >= args.warmup:
                rows.append({'recording': rid, 'start': s, 'frames': n, **ms})
        print(f'{rid}: {len(rows)} timed windows', flush=True)
    stages = ['adc', 'source', 'retrieval', 'teacher', 'adapted', 'total']
    summary = {k: {'mean_ms': float(np.mean([r[k] for r in rows])), 'median_ms': float(np.median([r[k] for r in rows])),
                   'p95_ms': float(np.percentile([r[k] for r in rows], 95)), 'max_ms': float(np.max([r[k] for r in rows]))}
               for k in stages}
    period = args.stride * 100.0
    total = np.array([r['total'] for r in rows])
    res = {'device': torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu',
           'stride_frames': args.stride, 'history': args.history, 'window_period_ms': period,
           'timed_windows': len(rows), 'setup_s': t_setup, 'per_stage': summary,
           'windows_over_period': int((total > period).sum()),
           'latency_p95_s': args.stride * 0.1 + 0.1 + summary['total']['p95_ms'] / 1e3,
           'torch_alloc_peak_mib': torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == 'cuda' else None,
           'windows': rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'windows'}, indent=1))


if __name__ == '__main__':
    main()
