# RecallPose

Code for **RecallPose: Label-Free Wi-Fi 3D Pose Adaptation via Action-Guided CSI–Pose Retrieval**.

RecallPose adapts a frozen Wi-Fi 3D pose estimator to a new environment without target pose labels. An action
classifier (A-DC) predicts the Top-K actions of each unlabeled target recording. RecallPose retrieves paired
source CSI–pose segments of those actions from a source memory and uses them as a pose and root teacher. A light
adapter with residual heads then corrects the frozen predictions.

[Project page](https://morisdang.github.io/RecallPose/) ·
[XRoom dataset](https://github.com/morisdang/wifi-csi-3d-pose-dataset) · Paper (coming soon)

<p align="center">
  <a href="https://morisdang.github.io/RecallPose/"><img src="docs/static/images/recallpose.gif" alt="Depth image, Wi-Fi CSI and the 3D pose estimated by RecallPose for a held-out MM-Fi E04 squat recording" width="640"></a>
  <br><em>A held-out MM-Fi E04 squat recording: depth image (reference only), Wi-Fi CSI, and the 3D pose estimated from Wi-Fi by RecallPose (green: ground truth; red: prediction). Full video on the <a href="https://morisdang.github.io/RecallPose/">project page</a>.</em>
</p>

## Install

The environment is managed with [pixi](https://pixi.sh) (Linux, CUDA 12.8 wheels of PyTorch 2.10):

```bash
pixi install                    # core environment
pixi install -e backbones       # extra packages for the six other backbones
```

## Data and weights

Paths are relative to the repository root and set in `configs/paths.yaml`. Any of them can be overridden on
the command line, for example `--set paths.mmfi_root=/data/MMFi_Dataset`.

```
data/MMFi_Dataset/E01 ... E04/S../A../{wifi-csi, ground_truth.npy}   # MM-Fi, https://ntu-aiot-lab.github.io/mm-fi
data/XRoom/...                                                       # XRoom, see the dataset repository
weights/source/pose_e01e03{,_p1,_p2}.pt                              # source estimators (E01-E03)
weights/classifier/adc_e01e03{,_p1,_p2}_seed4x.pt                   # A-DC classifiers
weights/backbones/<family>.pt                                        # six other backbones (E01-E03)
```

The released checkpoints will be linked here. They can also be trained from scratch (Step 0).

## Pipeline

Every experiment is one config in `configs/recallpose/`. A run writes to `work/<name>/`.

```bash
CFG=configs/recallpose/e04.yaml

# 0. (optional) train the source estimator and the A-DC classifier on E01-E03
pixi run python scripts/train_source.py --config configs/source/e01e03.yaml
pixi run python scripts/train_classifier.py --config $CFG --set classifier.seed=43

# 1. action posteriors of every target recording
pixi run python scripts/classify.py --config $CFG
# 2. source memory, retrieval encoders, Viterbi retrieval and pose/root teacher -> work/e04/teacher.npz
pixi run retrieve --config $CFG
# 3. adapter training on unlabeled target CSI, three seeds
for s in 42 43 44; do pixi run adapt --config $CFG --set seed=$s; done
# 4. predictions and metrics of each seed
for s in 42 43 44; do pixi run evaluate --config $CFG --set seed=$s; done
# 5. seed means, subject subsets, per-action errors, bootstrap intervals
pixi run score --config $CFG \
    --row RecallPose=work/e04/seed42/pred.npz,work/e04/seed43/pred.npz,work/e04/seed44/pred.npz \
    --row Frozen=work/e04/seed42/pred.npz:frozen --pair RecallPose:Frozen --bootstrap 10000 --per-action
```

## Paper results

| Paper item | Configs | Commands |
|---|---|---|
| Results on all E04 subjects by protocol (P1, P2, P3) | `mmfi_p1.yaml`, `mmfi_p2.yaml`, `e04.yaml` | Steps 1–5 per config, subset `S31-S40` |
| Pose adaptation on E04 and XRoom (RecallPose, Frozen) | `e04.yaml`, `xroom.yaml` | Steps 1–5 |
| Same table, AdaBN / TTT-CSI / SFDA-HPE | `e04.yaml`, `xroom.yaml` + `configs/baselines/comparators.yaml` | `baselines/comparators/run.py` (below) |
| Same table, pose teacher | `e04.yaml`, `xroom.yaml` | `score.py --row Teacher=work/<name>/teacher.npz` |
| Same table, w/o teacher input | `e04.yaml`, `xroom.yaml` | Steps 3–4 with `--set name=<name>_blind adapter.teacher_input=false adapter.root_teacher_input=false --teacher work/<name>/teacher.npz` |
| Number of action candidates (K = 1, 3, 27) | `e04_k1.yaml`, `e04_k3.yaml`, `e04_k27.yaml` | Steps 1–5 |
| Ground-truth-action setting | `e04_gt_action.yaml` | `retrieve`, then `evaluate --adapter work/e04/seed<s>/adapter.pt` (Top-5 adapter, unchanged) |
| Relative MPJPE vs. Top-5 accuracy of the candidates | `e04.yaml` | `scripts/candidate_accuracy.py`, then `retrieve` and `evaluate --adapter work/e04/seed<s>/adapter.pt` per variant |
| A-DC preprocessing (appendix) | `e04.yaml` | `train_classifier.py --set classifier.seed=<s> classifier.double_center=false` (and `true`), seeds 42–44 |
| Per-action change against the frozen model | `e04.yaml` | Step 5 with `--per-action` |
| Backbone portability on XRoom | `xroom.yaml` | `baselines/backbones/adapt_backbone.py` (below) |
| Runtime on Jetson Orin NX | `e04.yaml` | `deploy/jetson/` |

E04 numbers are means over adapter seeds 42, 43 and 44. On E04, S31–S34 provide the unlabeled adaptation
CSI and S38–S40 are held out. Every stage trains for a fixed number of epochs and keeps the last checkpoint. On XRoom, all recordings are used for adaptation and scoring.

### Comparators

```bash
# source preparation of TTT-CSI and SFDA-HPE on labelled E01-E03 (once)
pixi run python baselines/comparators/run.py prepare --method ttt_csi  --config configs/recallpose/e04.yaml
pixi run python baselines/comparators/run.py prepare --method sfda_hpe --config configs/recallpose/e04.yaml
# adaptation on the unlabeled target CSI, then prediction. AdaBN pools BatchNorm statistics in one pass;
# TTT-CSI and SFDA-HPE train for 20 epochs on E04 and 7 on XRoom (configs/baselines/comparators.yaml)
# and keep the last epoch
for m in adabn ttt_csi sfda_hpe; do
  pixi run python baselines/comparators/run.py adapt --method $m --config configs/recallpose/e04.yaml
done
```

### Other backbones

The six backbones (GraphPose-Fi, DT-Pose, HPE-Li, MetaFi++, RePos, C-MambaPose) use their authors' public code,
cloned at fixed commits by `baselines/backbones/setup.sh` (details in `baselines/backbones/README.md`).

```bash
bash baselines/backbones/setup.sh
pixi run retrieve --config configs/recallpose/xroom.yaml
for f in graphposefi dtpose hpeli metafi repos cmambapose; do
  pixi run -e backbones python baselines/backbones/adapt_backbone.py --config configs/recallpose/xroom.yaml --family $f
done
```

## Repository layout

```
configs/     paths, source training, RecallPose experiments, comparators
recallpose/  data loading, models, retrieval, adaptation, evaluation, online pipeline
scripts/     command-line entry points (steps 0-5)
baselines/   comparators (AdaBN, TTT-CSI, SFDA-HPE) and the backbone-portability wrapper
deploy/      Jetson timing benchmark and container
docs/        project page
```

## Citation

```bibtex
@inproceedings{dam2027recallpose,
  title     = {RecallPose: Label-Free Wi-Fi 3D Pose Adaptation via Action-Guided CSI--Pose Retrieval},
  author    = {Dam, Quynh-Hoa N. and Nguyen, Phuc H. and Do, Cuong D. and Nguyen, Van Dinh},
  year      = {2027}
}
```

## License

MIT, see `LICENSE`. `recallpose/models/tinynext_modules.py` comes from TinyNeXt and keeps its MIT notice.
