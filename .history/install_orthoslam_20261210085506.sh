#!/usr/bin/env bash
set -euo pipefail
trap 'echo "安装在第 $LINENO 行停止，请保留报错信息。" >&2' ERR

CONDA_EXE=/opt/anaconda3/bin/conda
ENV_DIR=/opt/anaconda3/envs/orthoslam
SOURCE_DIR=/home/amax/Documents/code/OrthoSLAM-main

# 这些设置只影响脚本及其子进程，不修改全局配置。
export CONDA_AUTO_UPDATE_CONDA=false
export CONDA_PKGS_DIRS=/home/amax/.cache/orthoslam-conda
export PYTHONNOUSERSITE=1
export PIP_CONFIG_FILE=/dev/null
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_NO_CACHE_DIR=1

unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH LD_PRELOAD \
    PIP_TARGET PIP_PREFIX PIP_USER PIP_REQUIRE_VIRTUALENV \
    PIP_EXTRA_INDEX_URL PIP_INDEX_URL || true

if [[ -e "$ENV_DIR" ]]; then
    echo "$ENV_DIR 已存在；为避免覆盖，停止安装。" >&2
    exit 1
fi

test -f "$SOURCE_DIR/pyproject.toml"
test -f /usr/lib/x86_64-linux-gnu/cmake/opencv4/OpenCVConfig.cmake
test -f /usr/lib/x86_64-linux-gnu/cmake/TBB/TBBConfig.cmake
test -x /usr/bin/g++
test -x /usr/bin/git

# 只创建新环境，不更新已有环境。
"$CONDA_EXE" create -y --prefix "$ENV_DIR" \
    --override-channels -c conda-forge \
    python=3.10.20 pip=25.0.1 setuptools=75.8.0 wheel=0.45.1 \
    eigen=3.4.0 'cmake=3.31'

source /opt/anaconda3/etc/profile.d/conda.sh
conda activate "$ENV_DIR"
test "$CONDA_PREFIX" = "$ENV_DIR"

export TORCH_HOME="$ENV_DIR/cache/torch"
export PIP_INDEX_URL=https://pypi.org/simple

# 原项目只读，安装和构建均使用副本。
mkdir -p "$ENV_DIR/src"
cp -a "$SOURCE_DIR" "$ENV_DIR/src/OrthoSLAM"
cd "$ENV_DIR/src/OrthoSLAM"

# 固定关键依赖，后续安装也受此文件约束。
cat > "$ENV_DIR/constraints.txt" <<'PINS'
torch==2.7.1+cu128
torchvision==0.22.1+cu128
numpy==1.26.4
scipy==1.15.3
opencv-python==4.11.0.86
pybind11==2.13.6
rasterio==1.4.3
faiss-cpu==1.10.0
Pillow==12.0.0
rosbags>=0.10,<0.11
PINS

export PIP_CONSTRAINT="$ENV_DIR/constraints.txt"

python -m pip install \
    torch==2.7.1+cu128 torchvision==0.22.1+cu128 \
    --index-url https://download.pytorch.org/whl/cu128

python -m pip install -e '.[build,maps,dji,retrieval]'

python -m pip install \
    'flexglue @ git+https://github.com/cvg/FlexGlue.git@c6cbc7a933bb70ab58608e8835d99b6cc4adca1a'

python scripts/install_roma.py

# 使用新环境的 Eigen，复用系统 GCC、OpenCV、TBB。
export PYTHON="$ENV_DIR/bin/python"
export BUILD_JOBS=2

bash scripts/build_cpp.sh \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
    -DEigen3_DIR="$ENV_DIR/share/eigen3/cmake" \
    -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4 \
    -DTBB_DIR=/usr/lib/x86_64-linux-gnu/cmake/TBB

# 构建脚本会运行项目自带的三个 C++ 测试。
python -m pip check

python - <<'PY'
import torch
import torchvision
import cv2
import rasterio
import faiss
import rosbags
from flexglue import FlexGlue
from romav2 import RoMaV2
from orthoslam import orthoslam_system, _delayed_system

assert torch.cuda.is_available(), "CUDA 不可用"
print("torch:", torch.__version__, "CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))
print("compute capability:", torch.cuda.get_device_capability(0))

a = torch.randn(256, 256, device="cuda")
assert torch.isfinite(a @ a).all().item()

image = torch.randn(1, 3, 32, 32, device="cuda")
conv = torch.nn.Conv2d(3, 8, 3).cuda()
assert torch.isfinite(conv(image)).all().item()

boxes = torch.tensor([[0., 0., 10., 10.]], device="cuda")
scores = torch.ones(1, device="cuda")
assert torchvision.ops.nms(boxes, scores, 0.5).numel() == 1

torch.cuda.synchronize()
print("CUDA、torchvision 和原生模块检查通过")
PY

# 下载至新环境内部，并按项目清单校验权重。
python checkpoints/fetch.py flexglue dinov2 roma

python scripts/inference/run.py --help

# 保存实际安装版本，方便后续复现。
python -m pip freeze > "$ENV_DIR/requirements-installed.txt"
conda list --explicit > "$ENV_DIR/conda-explicit.txt"

echo "安装及检查完成：$ENV_DIR"