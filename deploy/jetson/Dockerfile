# RecallPose online inference on NVIDIA Jetson (JetPack 6 / L4T r36). Choose the l4t-pytorch tag that matches
# the device's L4T release (cat /etc/nv_tegra_release).
FROM dustynv/l4t-pytorch:r36.4.0
RUN pip3 install --no-cache-dir numpy scipy pyyaml einops
WORKDIR /workspace/RecallPose
