"""Train the source estimator on labelled source scenes.

    python scripts/train_source.py --config configs/source/e01e03.yaml
writes work/<name>/pose_mpjpe.pt (use it as source_model.checkpoint) and history.json
"""

from _common import parser, seed_everything, setup
from recallpose.data.mmfi import make_loader, split_dataset
from recallpose.models.pose_net import PoseNet
from recallpose.source.trainer import init_weights, pelvis_statistics, train


def main():
    args = parser(__doc__).parse_args()
    cfg, out, device = setup(args)
    seed_everything(int(cfg['seed']))
    t = cfg['train']
    train_set, val_set = split_dataset(cfg, 'train'), split_dataset(cfg, 'val')
    kw = dict(batch_size=t['micro_batch_size'], seed=int(cfg['loader_seed']), num_workers=cfg['num_workers'])
    train_loader, val_loader = make_loader(train_set, train=True, **kw), make_loader(val_set, **kw)
    model = PoseNet()
    init_weights(model)
    mean, std = pelvis_statistics(train_set)
    model.root_localizer.root_mean.copy_(mean)
    model.root_localizer.root_std.copy_(std)
    model.to(device)
    print(f'train windows {len(train_set)}, val windows {len(val_set)}, pelvis mean {mean.tolist()}')
    best = train(model, train_loader, val_loader, t, out, device)
    print(f'best validation MPJPE {best:.2f} mm -> {out / "pose_mpjpe.pt"}')


if __name__ == '__main__':
    main()
