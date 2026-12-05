# Edge timing on Jetson

The paper's deployment numbers were measured on an NVIDIA Jetson Orin NX 16 GB (nvpmodel MAXN) with
`online_bench.py`. The script runs the causal per-window pipeline of `recallpose/online.py` (A-DC action
evidence, source model, retrieval step, teacher, adapted model) at batch 1 and records the compute time of
each stage. Window inputs are read before timing, so the times cover compute only.

```bash
# on the workstation: train/retrieve the E04 row once (see the top-level README), then copy the repository,
# data/MMFi_Dataset/E04/S38-S40 and weights/ to the device
docker build -t recallpose-jetson deploy/jetson
docker run --rm --runtime nvidia --ipc=host -v "$PWD":/workspace/RecallPose recallpose-jetson \
    python3 deploy/jetson/online_bench.py --config configs/recallpose/e04.yaml --set seed=42 \
        --stride 2 --history 5 --out work/e04/online_s2_h5.json

# power and memory: run tegrastats on the host during the benchmark
tegrastats --interval 200 --logfile work/e04/tegrastats_s2_h5.log
```

`--stride` is the number of frames between consecutive windows (one window every stride x 0.1 s at 10 frames/s)
and `--history` the number of 33-frame A-DC windows averaged for the action evidence. The reported latency is
the window period plus a 0.1 s transfer allowance plus the 95th-percentile compute time.
