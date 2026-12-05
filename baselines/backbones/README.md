# Other Wi-Fi pose backbones

`adapt_backbone.py` runs the RecallPose adapter on top of six frozen backbones trained on MM-Fi E01–E03
(Protocol 3). The wrapper reads the input of each backbone's final pose head as the native feature
(`zoo.NativeBoundary`), takes the pose teacher, medoid assignments and Viterbi offsets from the RecallPose
retrieval of the same config, and trains the adapter for `backbone_epochs` epochs.

The backbone code comes from the authors' public repositories. `setup.sh` clones them into `third_party/` at
the commits we used and applies two small patches:

| Backbone | Repository | Patch |
|---|---|---|
| GraphPose-Fi | [Cirrick/GraphPose-Fi](https://github.com/Cirrick/GraphPose-Fi) | none |
| DT-Pose, HPE-Li, MetaFi++ | [cseeyangchen/DT-Pose](https://github.com/cseeyangchen/DT-Pose) | `patches/DT-Pose.patch`: `freeze_encoder` option, `feature` → `features` fix |
| RePos | [HouV001/RePos](https://github.com/HouV001/RePos) | none |
| C-MambaPose | [phucngvinuni/cmampose](https://github.com/phucngvinuni/cmampose) | `patches/cmampose.patch`: missing `init` import, GraFormer layer norm of the trained model |

```bash
bash baselines/backbones/setup.sh
pixi run -e backbones python baselines/backbones/adapt_backbone.py \
    --config configs/recallpose/xroom.yaml --family metafi        # checkpoints: weights/backbones/<family>.pt
```

Input preprocessing per backbone is in `zoo.py` (`FAMILIES`, `PREP`). `shim/mamba_ssm` is a pure-PyTorch
selective scan so that C-MambaPose runs without the CUDA `mamba_ssm` extension. We thank the authors of these
backbones for releasing their code.
