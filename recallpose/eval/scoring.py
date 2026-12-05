"""Score saved predictions: seed-averaged rows, subject subsets, per-action means and bootstrap CIs.

A row is one or more prediction files (adapter seeds) of the same recordings. Per-recording errors
are averaged over seeds; the row value is the frame-weighted mean over the recordings of a subset.
Seed spread is the sample SD (ddof=1) of the per-seed row values. Bootstrap CIs resample recordings
(``recording``) or subjects with all their recordings (``subject``) and use percentile intervals;
a pair ``A:B`` resamples the same recordings for both rows (difference A - B, negative = A better).
"""

import numpy as np

from .metrics import recording_errors

BOOTSTRAP_SEED = 20261120


def load_predictions(spec):
    """``path`` or ``path:frozen`` -> (sorted recording ids, pelvis-relative pose [N,T,J,3], root [N,T,3] or None,
    first frame).

    Reads RecallPose ``pred.npz`` (rids, pred, root, pred_frozen, root_frozen, optional first_frame for backbones
    that cannot predict the first frames), the pose teacher ``teacher.npz`` (rids, pose, root) and the flat baseline
    format (scene, subject, action, idx, pred_pose).
    """
    path, frozen_suffix, _ = spec.partition(':frozen')
    z = np.load(path)
    if 'pred_pose' in z.files:
        rid = np.char.add(np.char.add(np.char.add(np.char.add(z['scene'].astype(str), '/'), z['subject'].astype(str)),
                                      '/'), z['action'].astype(str))
        order = np.lexsort((z['idx'], rid))
        rid, pose = rid[order], z['pred_pose'][order]
        rids = sorted(set(rid.tolist()))
        pose = pose.reshape(len(rids), -1, *pose.shape[1:])
        root = pose[:, :, 0].copy()
        return rids, pose - pose[:, :, :1], root, 0
    rids = [str(r) for r in z['rids']]
    if 'pose' in z.files:   # pose teacher of scripts/retrieve.py (teacher.npz), scored as a prediction
        pose, root_key = z['pose'], 'root'
    else:
        frozen = bool(frozen_suffix) or 'pred' not in z.files
        pose = z['pred_frozen' if frozen else 'pred']
        root_key = 'root_frozen' if frozen else 'root'
    root = z[root_key] if root_key in z.files else None
    order = np.argsort(rids)
    first = int(z['first_frame']) if 'first_frame' in z.files else 0
    return [rids[i] for i in order], pose[order], None if root is None else root[order], first


def score_row(files, ground_truth):
    """files: prediction specs of one row; ground_truth: rid -> [T,J,3]. Returns rids and {metric: [S, N]}."""
    rids0, per_seed = None, []
    for f in files:
        rids, rel, root, first = load_predictions(f)
        if rids0 is not None and rids != rids0:
            raise ValueError(f'{f}: recording ids differ from {files[0]}')
        rids0 = rids
        gt = np.stack([ground_truth(r)[first:] for r in rids])
        errs = recording_errors(rel.astype(np.float32), gt, root)
        per_seed.append({m: v.mean(1) for m, v in errs.items()})
        frames = gt.shape[1]
    out = {m: np.stack([s[m] for s in per_seed]) for m in per_seed[0]}
    return rids0, out, np.full(len(rids0), float(frames))


def _draws(groups, unit, n_boot, rng):
    if unit == 'recording':
        return rng.integers(0, len(groups), size=(n_boot, len(groups))), None
    subjects = sorted(set(groups))
    return (rng.integers(0, len(subjects), size=(n_boot, len(subjects))),
            [np.flatnonzero(groups == s) for s in subjects])


def _resample(values, weights, idx, members):
    if members is None:
        return (values[idx] * weights[idx]).sum(1) / weights[idx].sum(1)
    sv = np.array([(values[m] * weights[m]).sum() for m in members])
    sw = np.array([weights[m].sum() for m in members])
    return sv[idx].sum(1) / sw[idx].sum(1)


def score(rows, ground_truth, subsets, pairs=(), n_boot=0, per_action=False, units=('recording',)):
    """rows: {name: [prediction spec, ...]}; subsets: {name: [subject, ...]} -> nested dict of results."""
    scored = {name: score_row(files, ground_truth) for name, files in rows.items()}
    rids = next(iter(scored.values()))[0]
    for name, (r, _, _) in scored.items():
        if r != rids:
            raise ValueError(f'row {name}: recording ids differ from the first row')
    subjects = np.array([r.split('/')[1] for r in rids])
    actions = np.array([r.split('/')[2] for r in rids])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    result = {'recordings': len(rids), 'bootstrap': n_boot, 'bootstrap_seed': BOOTSTRAP_SEED, 'subsets': {}}
    for sub, members in subsets.items():
        mask = np.isin(subjects, members)
        draws = {u: _draws(subjects[mask], u, n_boot, rng) for u in units} if n_boot else {}
        entry = result['subsets'][sub] = {'recordings': int(mask.sum()), 'rows': {}, 'pairs': {}}
        for name, (_, err, w) in scored.items():
            row = entry['rows'][name] = {}
            for m, seeds in err.items():
                v, wm = seeds[:, mask].mean(0), w[mask]
                seed_values = [float((s[mask] * wm).sum() / wm.sum()) for s in seeds]
                row[m] = {'mean': float((v * wm).sum() / wm.sum()), 'seeds': seed_values,
                          'seed_sd': float(np.std(seed_values, ddof=1)) if len(seed_values) > 1 else None}
                for u, (idx, mem) in draws.items():
                    row[m][f'ci95_{u}'] = [float(x) for x in np.percentile(_resample(v, wm, idx, mem), [2.5, 97.5])]
                if per_action:
                    row[m]['per_action'] = {a: float(v[actions[mask] == a].mean()) for a in sorted(set(actions[mask]))}
        for a, b in pairs:
            pe = entry['pairs'][f'{a} - {b}'] = {}
            for m in scored[a][1]:
                if m not in scored[b][1]:
                    continue
                d = scored[a][1][m][:, mask].mean(0) - scored[b][1][m][:, mask].mean(0)
                wm = scored[a][2][mask]
                pe[m] = {'mean': float((d * wm).sum() / wm.sum()), 'recordings_improved': int((d < 0).sum())}
                for u, (idx, mem) in draws.items():
                    bs = _resample(d, wm, idx, mem)
                    pe[m][f'ci95_{u}'] = [float(x) for x in np.percentile(bs, [2.5, 97.5])]
                    pe[m][f'p_ge0_{u}'] = float((bs >= 0).mean())
    return result
