set -o pipefail
export ORTHOSLAM_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
bash <<'SH' 2>&1 | tee "$ORTHOSLAM_PROJECT_DIR/install_orthoslam-resume.log"
set -eo pipefail
trap 'echo "续装失败，停止在第 $LINENO 行。" >&2' ERR

ENV_DIR=/opt/anaconda3/envs/orthoslam
PROJECT_DIR="$ORTHOSLAM_PROJECT_DIR"

unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH LD_PRELOAD \
    PIP_TARGET PIP_PREFIX PIP_USER PIP_REQUIRE_VIRTUALENV \
    PIP_EXTRA_INDEX_URL PIP_INDEX_URL

source /opt/anaconda3/etc/profile.d/conda.sh
conda activate "$ENV_DIR"
test "$CONDA_PREFIX" = "$ENV_DIR"

export PYTHONNOUSERSITE=1
export PIP_CONFIG_FILE=/dev/null
export PIP_NO_CACHE_DIR=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_INDEX_URL=https://pypi.org/simple
export PIP_CONSTRAINT="$ENV_DIR/constraints.txt"
export TORCH_HOME="$PROJECT_DIR/.cache/torch"

test -f "$PIP_CONSTRAINT"
cd "$PROJECT_DIR"


# 先验证显卡能实际执行运算。
python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA 不可用"
print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
a = torch.randn(256, 256, device="cuda")
assert torch.isfinite(a @ a).all().item()
torch.cuda.synchronize()
print("GPU 运算通过")
PY

python -m pip install -e '.[build,maps,dji,retrieval]'

python -m pip install \
    'flexglue @ git+https://github.com/cvg/FlexGlue.git@c6cbc7a933bb70ab58608e8835d99b6cc4adca1a'

python scripts/install_roma.py

export PYTHON="$ENV_DIR/bin/python"
export BUILD_JOBS=2

bash scripts/build_cpp.sh \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
    -DCMAKE_CXX_FLAGS=-pthread \
    -DEigen3_DIR="$ENV_DIR/share/eigen3/cmake" \
    -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4 \
    -DTBB_DIR=/usr/lib/x86_64-linux-gnu/cmake/TBB

python -m pip check

python - <<'PY'
from flexglue import FlexGlue
from romav2 import RoMaV2
from orthoslam import orthoslam_system, _delayed_system
import rasterio
import faiss
import rosbags
print("依赖及原生模块导入通过")
PY

python checkpoints/fetch.py flexglue dinov2 roma
python scripts/inference/run.py --help

echo "OrthoSLAM 安装和上述检查全部完成"
SH
