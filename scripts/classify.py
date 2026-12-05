"""A-DC action posteriors of every target recording -> work/<name>/posteriors.npz.

posterior = softmax of the window logits averaged over the 33-frame windows (stride 33) of a recording.
"""

import json

import numpy as np
import torch

from _common import parser, resolve, setup
from recallpose.data.csi_cache import build_cache, load_cache
from recallpose.data.mmfi import ACTIONS
from recallpose.models.classifier import ADCClassifier, recording_posteriors


def load_classifier(path, device, double_center=True):
    state = torch.load(path, map_location='cpu', weights_only=False)
    model = ADCClassifier(double_center=double_center)
    model.load_state_dict(state.get('model_state_dict', state))
    return model.to(device).eval()


def main():
    ap = parser(__doc__)
    ap.add_argument('--checkpoint', help='classifier checkpoint (default: classifier.checkpoint of the config)')
    args = ap.parse_args()
    cfg, out, device = setup(args)
    path = out / 'csi_target.npz'
    if not path.exists():
        build_cache(cfg, 'target', path, cfg['num_workers'])
    tgt = load_cache(path)
    model = load_classifier(resolve(args.checkpoint or cfg['classifier']['checkpoint']), device,
                            cfg['classifier'].get('double_center', True))
    allowed = [ACTIONS.index(a) for a in cfg['actions']] if cfg.get('actions') else None
    posterior = recording_posteriors(model, torch.as_tensor(tgt['series'], device=device),
                                     allowed=allowed).cpu().numpy()
    np.savez(out / 'posteriors.npz', rids=tgt['rids'], posterior=posterior)
    ranked = np.argsort(-posterior, 1)
    hit = {f'top{k}': float((ranked[:, :k] == tgt['action'][:, None]).any(1).mean()) for k in (1, 3, 5)}
    print(json.dumps({'recordings': len(posterior), **hit}))


if __name__ == '__main__':
    main()
