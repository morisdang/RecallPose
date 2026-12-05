"""Score saved predictions (seed means, subject subsets, per action, bootstrap CIs). CPU only.

    python scripts/score.py --config configs/recallpose/e04.yaml \
        --row RecallPose=work/e04/seed42/pred.npz,work/e04/seed43/pred.npz,work/e04/seed44/pred.npz \
        --row Frozen=work/e04/seed42/pred.npz:frozen --pair RecallPose:Frozen --bootstrap 10000 --per-action

``path:frozen`` scores the frozen source predictions stored in a RecallPose pred.npz. Subsets come from
``report_subsets`` of the config. Writes scores.json and scores.csv to --out (default work/<name>/scores).
"""

import csv
import json
from pathlib import Path

from _common import parser, resolve, setup
from recallpose.data.mmfi import load_ground_truth
from recallpose.eval.scoring import score


def main():
    ap = parser(__doc__)
    ap.add_argument('--row', action='append', required=True, metavar='NAME=FILE[,FILE...]')
    ap.add_argument('--pair', action='append', default=[], metavar='A:B', help='paired difference A - B')
    ap.add_argument('--bootstrap', type=int, default=0, metavar='B', help='bootstrap resamples (0 = none)')
    ap.add_argument('--unit', action='append', choices=['recording', 'subject'],
                    help='bootstrap resampling unit; repeat for both (default: recording, as in the paper)')
    ap.add_argument('--per-action', action='store_true')
    ap.add_argument('--out')
    args = ap.parse_args()
    cfg, work, _ = setup(args)
    rows = {}
    for r in args.row:
        name, files = r.split('=', 1)
        rows[name] = [str(resolve(f.split(':')[0])) + (':frozen' if f.endswith(':frozen') else '')
                      for f in files.split(',')]
    cache = {}

    def ground_truth(rid):
        if rid not in cache:
            cache[rid] = load_ground_truth(cfg, rid)
        return cache[rid]

    res = score(rows, ground_truth, cfg['report_subsets'], [p.split(':') for p in args.pair],
                args.bootstrap, args.per_action, tuple(args.unit or ['recording']))
    out = Path(args.out) if args.out else work / 'scores'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'scores.json').write_text(json.dumps(res, indent=1))
    with open(out / 'scores.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['subset', 'row', 'metric', 'mean', 'seed_sd', 'ci95_recording', 'ci95_subject'])
        for sub, e in res['subsets'].items():
            for kind in ('rows', 'pairs'):
                for name, metrics in e[kind].items():
                    for m, v in metrics.items():
                        sd = v.get('seed_sd')
                        w.writerow([sub, name, m, f"{v['mean']:.2f}", '' if sd is None else f'{sd:.2f}',
                                    *(' '.join(f'{x:.2f}' for x in v.get(f'ci95_{u}', [])) for u in
                                      ('recording', 'subject'))])
                        print(f"{sub:8s} {name:28s} {m:4s} {v['mean']:8.2f}" + ('' if sd is None else f'  sd {sd:.2f}'))
    print(f'-> {out}')


if __name__ == '__main__':
    main()
