"""Posteriors with a set Top-5 accuracy for the candidate-accuracy experiment (figure "classifier accuracy").

    python scripts/candidate_accuracy.py --config configs/recallpose/e04.yaml

Reads work/<name>/posteriors.npz (scripts/classify.py) and writes, for every level and draw,
work/<name>_acc_l<level>_d<draw>/posteriors.npz. A changed recording swaps the posterior value of its true
action with the value of the action at another rank, so each recording keeps its sorted posterior values:
  - to raise accuracy, a Top-5 miss gets the true action at a rank drawn from the ranks (1..5) of the real hits;
  - to lower accuracy, a Top-5 hit gets the true action at a rank drawn from the ranks (>5) of the real misses.
Levels are fractions of recordings with the true action in the Top-5, applied per stratum (S31-S37, S38-S40) so
both reported subject sets reach the level. A draw fixes the conversion order and the replacement ranks; levels
are nested within a draw. Each variant is then retrieved and evaluated with the Top-5 adapter, unchanged:

    python scripts/retrieve.py  --config configs/recallpose/e04.yaml --set name=e04_acc_l050_d0
    python scripts/evaluate.py  --config configs/recallpose/e04.yaml --set name=e04_acc_l050_d0 seed=42 \
        --adapter work/e04/seed42/adapter.pt
"""

import numpy as np

from _common import parser, setup

LEVELS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9, 1.0)
DRAWS = (0, 1, 2)
HELD_OUT = ('S38', 'S39', 'S40')


def true_ranks(p, true):
    order = np.argsort(-p, axis=1, kind='stable')
    return np.array([int(np.where(order[i] == true[i])[0][0]) + 1 for i in range(len(p))]), order


def variants(rids, p):
    true = np.array([int(r.split('/')[2][1:]) - 1 for r in rids])
    held = np.isin([r.split('/')[1] for r in rids], HELD_OUT)
    rank, order = true_ranks(p, true)
    hit_ranks, miss_ranks = rank[rank <= 5], rank[rank > 5]
    for d in DRAWS:
        rng = np.random.default_rng(3300 + d)
        new_rank = np.where(rank <= 5, rng.choice(miss_ranks, len(rank)), rng.choice(hit_ranks, len(rank)))
        priority = rng.permutation(len(rank))
        for level in LEVELS:
            q = p.copy()
            for stratum in (~held, held):
                idx = np.where(stratum)[0]
                hits, miss = idx[rank[idx] <= 5], idx[rank[idx] > 5]
                target = int(round(level * len(idx)))
                if target > len(hits):
                    change = miss[np.argsort(priority[miss])][:target - len(hits)]
                else:
                    change = hits[np.argsort(priority[hits])][:len(hits) - target]
                for i in change:
                    other = order[i, new_rank[i] - 1]
                    q[i, true[i]], q[i, other] = p[i, other], p[i, true[i]]
            yield f'l{int(round(level * 100)):03d}_d{d}', q


def main():
    args = parser(__doc__).parse_args()
    cfg, out, _ = setup(args)
    with np.load(out / 'posteriors.npz') as z:
        rids, p = [str(r) for r in z['rids']], z['posterior'].astype(np.float64)
    for tag, q in variants(rids, p):
        target = out.parent / f"{cfg['name']}_acc_{tag}"
        target.mkdir(parents=True, exist_ok=True)
        np.savez(target / 'posteriors.npz', rids=np.array(rids), posterior=q.astype(np.float32))
        top5 = np.mean(true_ranks(q, np.array([int(r.split('/')[2][1:]) - 1 for r in rids]))[0] <= 5) * 100
        print(f'{target.name}: Top-5 {top5:.2f}%')


if __name__ == '__main__':
    main()
