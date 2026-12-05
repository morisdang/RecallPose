"""Predict every test recording with a trained adapter and write predictions + metrics.

    python scripts/evaluate.py --config configs/recallpose/e04.yaml --set seed=42
    python scripts/evaluate.py --config configs/recallpose/e04.yaml --adapter weights/recallpose/e04_seed42.pt

Writes work/<name>/seed<seed>/pred.npz (rids, pred = pelvis-relative pose (float16), root, pred_frozen,
root_frozen) and metrics.json (rel / PA / abs MPJPE per report subset, adapted and frozen).
"""

import json
from pathlib import Path

import numpy as np
import torch

from _common import parser, resolve, setup
from adapt import build_model
from recallpose.adapt.teacher import TeacherBank
from recallpose.adapt.trainer import run_windows, stitched_outputs
from recallpose.data.mmfi import load_ground_truth, make_loader, split_dataset
from recallpose.eval.metrics import recording_errors, summarize


def main():
    ap = parser(__doc__)
    ap.add_argument('--adapter', help='adapter checkpoint (default work/<name>/seed<seed>/adapter.pt)')
    ap.add_argument('--teacher', help='teacher.npz (default work/<name>/teacher.npz)')
    ap.add_argument('--out', help='output directory (default work/<name>/seed<seed>)')
    args = ap.parse_args()
    cfg, work, device = setup(args)
    seed_dir = work / f"seed{cfg['seed']}"
    model = build_model(cfg, device)
    state = torch.load(resolve(args.adapter) if args.adapter else seed_dir / 'adapter.pt', map_location='cpu')
    model.load_adapter_state_dict(state.get('model_state_dict', state))
    bank = TeacherBank(resolve(args.teacher) if args.teacher else work / 'teacher.npz')
    loader = make_loader(split_dataset(cfg, 'test'), cfg['batch_size'], num_workers=cfg['num_workers'])
    o = stitched_outputs(run_windows(model, loader, bank, device))
    out = Path(args.out) if args.out else seed_dir
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'pred.npz', rids=np.array(o['rids']), pred=o['rel'].astype(np.float16),
                        root=o['root'].astype(np.float32), pred_frozen=o['frozen_rel'].astype(np.float16),
                        root_frozen=o['frozen_root'].astype(np.float32))
    gt = np.stack([load_ground_truth(cfg, r) for r in o['rids']])
    subjects = [r.split('/')[1] for r in o['rids']]
    metrics = {}
    for name, rel, root in (('recallpose', o['rel'].astype(np.float16), o['root']),
                            ('frozen', o['frozen_rel'].astype(np.float16), o['frozen_root'])):
        metrics[name] = summarize(recording_errors(rel.astype(np.float32), gt, root), subjects,
                                  cfg['report_subsets'])
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))


if __name__ == '__main__':
    main()
