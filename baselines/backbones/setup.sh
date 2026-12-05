#!/usr/bin/env bash
# Clone the six backbones' public code at the commits used in the paper and apply the small patches in patches/.
#   bash baselines/backbones/setup.sh            # -> baselines/backbones/third_party/
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="${1:-$HERE/third_party}"
mkdir -p "$DEST"

fetch() {   # name url commit
    local dir="$DEST/$1"
    [ -d "$dir/.git" ] || git clone -q "$2" "$dir"
    git -C "$dir" checkout -q "$3"
    local patch="$HERE/patches/$1.patch"
    if [ -f "$patch" ] && ! git -C "$dir" apply --reverse --check "$patch" 2>/dev/null; then
        git -C "$dir" apply "$patch"   # fails loudly if the patch does not apply
    fi
    echo "$1 @ $3"
}

fetch GraphPose-Fi https://github.com/Cirrick/GraphPose-Fi.git    c6c937eca88945daa5ff06985789b639ce2d9f44  # GraphPose-Fi
fetch DT-Pose      https://github.com/cseeyangchen/DT-Pose.git     2fbbef271454e6fbb95b1a0163b8cdbb96163838  # DT-Pose, HPE-Li, MetaFi++
fetch RePos        https://github.com/HouV001/RePos.git            3728ceec96b06fec4aa21739c8252272dd681b83  # RePos
fetch cmampose     https://github.com/phucngvinuni/cmampose.git    24482ce25f04a66553f45f1b06ba5edbc2980c0f  # C-MambaPose
