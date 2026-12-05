"""Train the source estimator on labelled source scenes.

    python scripts/train_source.py --config configs/source/e01e03.yaml
writes work/<name>/pose.pt (use it as source_model.checkpoint) and history.json.
The checkpoint after the last epoch is kept unless the config defines a ``val`` split.
"""

import json

from _common import parser, seed_everything, setup
from recallpose.data.mmfi import make_loader, split_dataset
from recallpose.models.pose_net import PoseNet
from recallpose.source.trainer import init_weights, pelvis_statistics, train


def main():
    args = parser(__doc__).parse_args()
    cfg, out, device = setup(args)
    seed_everything(int(cfg['seed']))
    t = cfg['train']
    train_set = split_dataset(cfg, 'train')
    kw = dict(batch_size=t['micro_batch_size'], seed=int(cfg['loader_seed']), num_workers=cfg['num_workers'])
    train_loader = make_loader(train_set, train=True, **kw)
    val_loader = make_loader(split_dataset(cfg, 'val'), **kw) if 'val' in cfg['data']['splits'] else None
    model = PoseNet()
    init_weights(model)
    mean, std = pelvis_statistics(train_set)
    model.root_localizer.root_mean.copy_(mean)
    model.root_localizer.root_std.copy_(std)
    model.to(device)
    print(f'train windows {len(train_set)}, pelvis mean {mean.tolist()}')
    last = train(model, train_loader, val_loader, t, out, device)
    print(f'{json.dumps(last)} -> {out / "pose.pt"}')


if __name__ == '__main__':
    main()
