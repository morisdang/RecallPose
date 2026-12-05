"""Stage 2: train the RecallPose adapter on unlabeled target CSI (needs work/<name>/teacher.npz).

    python scripts/adapt.py --config configs/recallpose/e04.yaml --set seed=43
writes work/<name>/seed<seed>/adapter.pt and history.json.
"""

from _common import parser, resolve, seed_everything, setup
from recallpose.adapt.teacher import TeacherBank
from recallpose.adapt.trainer import train
from recallpose.data.mmfi import load_ground_truth, make_loader, split_dataset
from recallpose.models.pose_net import load_source_model
from recallpose.models.recallpose import RecallPose


def build_model(cfg, device):
    a = cfg['adapter']
    backbone = load_source_model(resolve(cfg['source_model']['checkpoint']), device)
    return RecallPose(backbone, hidden_dim=a['hidden_dim'], dropout=a['dropout'],
                      environment_scale=a['environment_scale'], pose_residual_max_m=a['pose_residual_max_m'],
                      root_residual_max_m=a['root_residual_max_m'],
                      teacher_input=a.get('teacher_input', True),
                      root_teacher_input=a.get('root_teacher_input', True)).to(device)


def main():
    ap = parser(__doc__)
    ap.add_argument('--teacher', help='teacher.npz (default work/<name>/teacher.npz)')
    args = ap.parse_args()
    cfg, out, device = setup(args)
    seed = int(cfg['seed'])
    seed_everything(seed)
    model = build_model(cfg, device)
    bank = TeacherBank(resolve(args.teacher) if args.teacher else out / 'teacher.npz')
    loader_seed = cfg.get('loader_seed')
    loader_seed = seed - 41 if loader_seed is None else loader_seed
    train_loader = make_loader(split_dataset(cfg, 'adapt'), cfg['batch_size'], train=True, seed=loader_seed,
                               num_workers=cfg['num_workers'])
    val_loader = None
    if cfg['adapt'].get('select', 'last') == 'val':
        val_loader = make_loader(split_dataset(cfg, 'val'), cfg['batch_size'], num_workers=cfg['num_workers'])
    train(model, train_loader, val_loader, bank, lambda r: load_ground_truth(cfg, r), cfg['adapt'], out / f'seed{seed}', device)


if __name__ == '__main__':
    main()
