"""Source motion memory, CSI-pose retrieval and the per-recording teacher.

1. Retrieval encoders (``train_encoders``) are trained on source CSI/pose only.
2. Source memory: every 33-frame source GT clip (start every 16 frames) is described by
   :func:`motion_descriptor`; k-medoids keeps ``modes`` real clips per action, each opened
   to a ``context``-frame segment of its recording.
3. For one target recording, candidate medoids come from the action route (classifier
   Top-K, all actions, or the true action for the diagnostic row). For each medoid a
   Viterbi path picks the segment offset of every stride-8 target window; the retrieved
   pose, centred root displacement and source features are blended with Hann windows.
"""

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d

from .motion import kmedoids, lowest_foot, motion_descriptor

WINDOW = 33
MODES = 16
CONTEXT = 99
CLIP_STRIDE = 16
TARGET_STRIDE = 8
BETA, TOL = 0.2, 2
POWER = 2.0
LAG = 4
NUM_ACTIONS = 27


def band_levels(series, lag=LAG):
    """Frame-mean CSI [N, 342, T] -> [N, T, 57] band levels (3 antennas x 19 bands of 6 subcarriers),
    z-scored per recording and shifted ``lag`` frames earlier (CSI leads the camera pose)."""
    lv = series.reshape(len(series), 3, 19, 6, -1).mean(3).reshape(len(series), 57, -1).transpose(0, 2, 1)
    lv = lv.astype(np.float32)
    lv = (lv - lv.mean(1, keepdims=True)) / (lv.std(1, keepdims=True) + 1e-6)
    return np.concatenate([lv[:, lag:], np.repeat(lv[:, -1:], lag, axis=1)], axis=1)


def choose_medoids(gt, actions, modes=MODES, window=WINDOW, stride=CLIP_STRIDE):
    T = gt.shape[1]
    starts_grid = list(range(0, T - window + 1, stride))
    rows, starts, desc = [], [], []
    for r in range(len(actions)):
        for s in starts_grid:
            desc.append(motion_descriptor(np.ascontiguousarray(gt[r, s:s + window])))
            rows.append(r)
            starts.append(s)
    rows, starts, desc = np.array(rows), np.array(starts), torch.stack(desc)
    chosen = []
    for a in sorted(set(actions.tolist())):
        idx = np.nonzero(actions[rows] == a)[0]
        chosen += [int(idx[m]) for m in kmedoids(torch.cdist(desc[idx], desc[idx]), min(modes, len(idx)))]
    return rows[chosen], starts[chosen]


def segment_start(start, T, window=WINDOW, context=CONTEXT):
    return int(np.clip(start - (context - window) // 2, 0, T - context))


@torch.no_grad()
def build_memory(gt, actions, deviation, enc_p, source_features, rids):
    """Medoid segments of the source set.

    gt [N,T,17,3] source GT; deviation [N,T,51] pose minus action mean (encoder input);
    source_features(rids) -> {rid: [T, D]} frozen-backbone features of the given source recordings.
    """
    dev = deviation.device
    T = gt.shape[1]
    rows, starts = choose_medoids(gt, actions)
    seg = np.array([segment_start(s, T) for s in starts])
    frames = seg[:, None] + np.arange(CONTEXT)
    clips = torch.as_tensor(gt[rows[:, None], frames], device=dev)
    offsets = torch.arange(CONTEXT - WINDOW + 1, device=dev)[:, None] + torch.arange(WINDOW, device=dev)
    windows = deviation[torch.as_tensor(rows, device=dev)[:, None], torch.as_tensor(frames, device=dev)][:, offsets]
    emb = torch.cat([enc_p(c) for c in windows.flatten(0, 1).split(512)]).reshape(len(rows), CONTEXT - WINDOW + 1, -1)
    table = source_features(sorted({rids[r] for r in rows}))
    feats = torch.stack([torch.as_tensor(table[rids[r]][s:s + CONTEXT]) for r, s in zip(rows, seg)]).to(dev)
    print(f'source memory: {len(rows)} medoids for {len(set(actions.tolist()))} actions', flush=True)
    return {
        'rids': [rids[r] for r in rows], 'starts': starts, 'segment_starts': seg,
        'actions': torch.as_tensor(actions[rows], device=dev), 'embeddings': emb,
        'relative': clips - clips[:, :, :1], 'root': clips[:, :, 0], 'features': feats.float(),
    }


def viterbi(score_map, beta=BETA, step=TARGET_STRIDE, tol=TOL):
    """score_map [M, windows, offsets] -> best offset path per medoid [M, windows].
    Moving by step +- tol frames between consecutive windows is free, any other move costs beta."""
    B, nw, O = score_map.shape
    oo = torch.arange(O, device=score_map.device)
    score, pointers = score_map[:, 0].clone(), []
    for w in range(1, nw):
        best_all, arg_all = score.max(-1)
        cand = (best_all - beta)[:, None].expand(B, O).clone()
        arg = arg_all[:, None].expand(B, O).clone()
        for d in range(step - tol, step + tol + 1):
            src = oo - d
            ok = (src >= 0) & (src < O)
            vals = score[:, src.clamp(0, O - 1)].masked_fill(~ok[None], -1e9)
            better = vals > cand
            cand = torch.where(better, vals, cand)
            arg = torch.where(better, src.clamp(0, O - 1)[None].expand(B, O), arg)
        score = cand + score_map[:, w]
        pointers.append(arg)
    path = [score.argmax(-1)]
    for arg in reversed(pointers):
        path.append(arg.gather(1, path[-1][:, None])[:, 0])
    return torch.stack(path[::-1], 1)


def candidates(memory, route, posterior=None, topk=5, action=None):
    """Candidate medoids and their weights for one target recording."""
    actions = memory['actions']
    dev = actions.device
    if route == 'classifier':
        counts = torch.bincount(actions, minlength=NUM_ACTIONS).float()
        p = torch.as_tensor(posterior, device=dev)
        keep = p.topk(topk).indices
        keep = keep[counts[keep] > 0]
        cand = torch.nonzero((actions[:, None] == keep[None]).any(1)).flatten()
        w = p[actions[cand]] ** POWER / counts[actions[cand]]
    elif route == 'all':
        cand = torch.arange(len(actions), device=dev)
        w = torch.ones(len(cand), device=dev)
    elif route == 'gt':                      # diagnostic only: uses the true action of the target
        cand = torch.nonzero(actions == int(action)).flatten()
        w = torch.ones(len(cand), device=dev)
    else:
        raise ValueError(route)
    if len(cand) == 0:
        raise ValueError('no eligible medoid')
    return cand, w / w.sum()


@torch.no_grad()
def retrieve(target_levels, enc_c, memory, route, posterior=None, topk=5, actions=None):
    """target_levels [N,T,57] -> pose [N,T,17,3], root displacement [N,T,3], features [N,T,D], trace."""
    dev = target_levels.device
    N, T = target_levels.shape[:2]
    starts = torch.arange(0, T - WINDOW + 1, TARGET_STRIDE, device=dev)
    if int(starts[-1]) != T - WINDOW:
        raise ValueError('target window grid must end at the last frame')
    frames = starts[:, None] + torch.arange(WINDOW, device=dev)
    hann = torch.as_tensor(np.hanning(WINDOW + 2)[1:-1], device=dev, dtype=torch.float32)
    cover = hann.new_zeros(T)
    cover.index_add_(0, frames.flatten(), hann.expand_as(frames).flatten())
    values = (memory['relative'], memory['root'], memory['features'])
    outs = [torch.zeros((N, T, *v.shape[2:]), device=dev) for v in values]
    trace = []
    within = torch.arange(WINDOW, device=dev)
    for n in range(N):
        cand, w = candidates(memory, route, None if posterior is None else posterior[n], topk,
                             None if actions is None else actions[n])
        offsets = viterbi(torch.einsum('wd,mod->mwo', enc_c(target_levels[n, frames]), memory['embeddings'][cand]))
        trace.append({'medoids': cand.cpu().numpy(), 'weights': w.cpu().numpy(), 'offsets': offsets.cpu().numpy()})
        src = offsets[..., None] + within
        for out, v in zip(outs, values):
            clips = v.flatten(2)[cand[:, None, None], src]
            if v is memory['root']:
                clips = clips - clips.mean(dim=2, keepdim=True)
            mix = torch.einsum('m,mwtd->wtd', w, clips)
            acc = mix.new_zeros(T, mix.shape[-1])
            acc.index_add_(0, frames.flatten(), (hann[None, :, None] * mix).flatten(0, 1))
            out[n] = (acc / cover[:, None]).reshape_as(out[n])
    pose, displacement, features = (o.cpu().numpy() for o in outs)
    return pose, displacement, features, trace


def source_floor(source_gt):
    """Floor height of the source rooms: median over source recordings of the lowest-foot height."""
    return float(np.median([lowest_foot(g) for g in source_gt]))


def make_teacher(pose, displacement, frozen_root, floor):
    """Pose teacher (pelvis-relative) and root teacher for every target recording.

    Root = frozen root smoothed over one window + retrieved vertical displacement, then shifted
    vertically so the lowest foot of the teacher touches the source floor.
    """
    rel = pose.astype(np.float16).astype(np.float32)
    rel = rel - rel[:, :, :1]
    root = uniform_filter1d(frozen_root.astype(np.float32), WINDOW, axis=1, mode='nearest')
    root = root + displacement * np.array([0, 1, 0], dtype=np.float32)
    for i in range(len(rel)):
        root[i, :, 1] += floor - lowest_foot(rel[i] + root[i][:, None])
    return rel.astype(np.float16).astype(np.float32), root.astype(np.float32)
