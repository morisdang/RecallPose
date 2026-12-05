"""Build the source memory, retrieve a teacher for every target recording, write work/<name>/teacher.npz.

Needs: the source model, the CSI caches (built here if missing) and, for the classifier route,
work/<name>/posteriors.npz from scripts/classify.py.
"""

import json

import numpy as np
import torch

from _common import parser, resolve, seed_everything, setup
from recallpose.data.csi_cache import build_cache, load_cache
from recallpose.data.mmfi import opaque_recording_id, split_dataset
from recallpose.eval.predict import frozen_outputs
from recallpose.models.pose_net import load_source_model
from recallpose.models.retrieval_encoder import train_encoders
from recallpose.retrieval import bank
from recallpose.retrieval.motion import fit_action_axes, half_period, pelvis_relative


def cache(cfg, out, split):
    path = out / f'csi_{split}.npz'
    if not path.exists():
        build_cache(cfg, split, path, cfg['num_workers'])
    return load_cache(path)


def load_gt(cfg, rids):
    roots = {'XRoom': cfg['data']['xroom_root']}
    return np.stack([np.load(f"{roots.get(r.split('/')[0], cfg['data']['mmfi_root'])}/{r}/ground_truth.npy")
                     for r in rids]).astype(np.float32)


def main():
    args = parser(__doc__).parse_args()
    cfg, out, device = setup(args)
    rcfg = cfg['retrieval']
    model = load_source_model(resolve(cfg['source_model']['checkpoint']), device)
    src, tgt = cache(cfg, out, 'source'), cache(cfg, out, 'target')
    src_rids, tgt_rids = [str(r) for r in src['rids']], [str(r) for r in tgt['rids']]
    posterior = None
    if rcfg['route'] == 'classifier':
        with np.load(out / 'posteriors.npz') as z:
            order = {str(r): i for i, r in enumerate(z['rids'])}
            posterior = torch.as_tensor(z['posterior'][[order[r] for r in tgt_rids]], device=device)

    seed_everything(rcfg['seed'])
    gt = load_gt(cfg, src_rids)
    actions = src['action'].astype(int)
    mean_pose, axis = fit_action_axes(gt, actions)
    rel = pelvis_relative(gt)
    prior = np.stack([mean_pose[a] for a in range(27)]).astype(np.float32)
    deviation = torch.as_tensor((rel - prior[actions][:, None]).reshape(len(rel), rel.shape[1], 51), device=device)
    halves = torch.tensor([half_period(rel[i], int(actions[i]), mean_pose, axis) for i in range(len(rel))], device=device)
    src_levels = torch.as_tensor(bank.band_levels(src['series']), device=device)
    enc_c, enc_p = train_encoders(src_levels, deviation, halves)
    torch.save({'csi': enc_c.state_dict(), 'pose': enc_p.state_dict()}, out / 'retrieval_encoders.pt')

    def source_features(rids):
        o = frozen_outputs(model, split_dataset(cfg, 'source', recordings=rids), device, cfg['batch_size'],
                           cfg['num_workers'], features=True)
        return dict(zip(o['rids'], o['features'].astype(np.float32)))

    memory = bank.build_memory(gt, actions, deviation, enc_p, source_features, src_rids)
    np.savez_compressed(out / 'source_memory.npz', rids=np.array(memory['rids']), segment_starts=memory['segment_starts'],
                        **{k: memory[k].cpu().numpy() for k in ('actions', 'embeddings', 'relative', 'root', 'features')})
    pose, displacement, features, trace = bank.retrieve(
        torch.as_tensor(bank.band_levels(tgt['series']), device=device), enc_c, memory, rcfg['route'],
        posterior, rcfg['topk'], tgt['action'])

    frozen = frozen_outputs(model, split_dataset(cfg, 'target', labels=False), device, cfg['batch_size'],
                            cfg['num_workers'])
    frozen_root = dict(zip(frozen['rids'], frozen['root']))
    frozen_root = np.stack([frozen_root[opaque_recording_id(r)] for r in tgt_rids]).astype(np.float32)
    floor = bank.source_floor(gt)
    teacher_pose, teacher_root = bank.make_teacher(pose, displacement, frozen_root, floor)
    np.savez(out / 'teacher.npz', rids=np.array(tgt_rids), pose=teacher_pose, root=teacher_root,
             features=features.astype(np.float32), frozen_root=frozen_root,
             posterior=(posterior.cpu().numpy() if posterior is not None else np.zeros((len(tgt_rids), 27))))
    width = max(len(t['medoids']) for t in trace)
    index = np.full((len(trace), width), -1)
    weights = np.zeros((len(trace), width), np.float32)
    offsets = np.zeros((len(trace), width, trace[0]['offsets'].shape[1]), np.int64)
    for n, t in enumerate(trace):
        k = len(t['medoids'])
        index[n, :k], weights[n, :k], offsets[n, :k] = t['medoids'], t['weights'], t['offsets']
    np.savez_compressed(out / 'retrieval_trace.npz', target_rids=np.array(tgt_rids),
                        medoid_rids=np.array(memory['rids']), medoid_starts=memory['starts'],
                        segment_starts=memory['segment_starts'], medoid_index=index, weights=weights,
                        offsets=offsets)
    (out / 'retrieval.json').write_text(json.dumps({'route': rcfg['route'], 'topk': rcfg['topk'],
                                                    'medoids': len(memory['rids']), 'floor_m': floor}, indent=1))
    print(f'teacher for {len(tgt_rids)} recordings -> {out / "teacher.npz"}')


if __name__ == '__main__':
    main()
