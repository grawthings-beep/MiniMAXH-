#!/usr/bin/env bash
# Dependencies for the isolated YOLO11 + SAM 3.1 worker, not the ComfyUI process.
set -Eeuo pipefail

target=/opt/fox-mosaic
repo=/tmp/foxhunter-git/sam3
revision=8a0d491a3db545df8ef4a72893a01dbb5de8a33d
mkdir -p "$target"
git init -q --bare "$repo"
git -C "$repo" fetch -q --depth=1 https://github.com/facebookresearch/sam3.git "$revision"
test "$(git -C "$repo" rev-parse FETCH_HEAD)" = "$revision"
git -C "$repo" --work-tree="$target" checkout -q FETCH_HEAD -- sam3 LICENSE
test -s "$target/sam3/assets/bpe_simple_vocab_16e6.txt.gz"

# --target alone can pull a second Torch/CUDA stack. Reuse the image's
# torch, torchvision, Triton and ComfyUI's common Python dependencies.
# NumPy 1.x has no wheels for Python >=3.13. Keep SciPy and OpenCV compatible
# with both NumPy ABIs, and pkg_resources available for SAM's model builder.
python -m pip install --target "$target" --no-deps --no-cache-dir --no-compile \
    'numpy==1.26.4; python_version < "3.13"' \
    'numpy==2.2.6; python_version >= "3.13"' \
    scipy==1.15.3 opencv-python-headless==4.11.0.86 setuptools==80.9.0 \
    timm==1.0.19 iopath==0.1.10 portalocker==3.1.1 ftfy==6.1.1 wcwidth==0.2.13 \
    pycocotools==2.0.10 ultralytics==8.4.104 ultralytics-thop==2.2.2 \
    nvidia-ml-py==13.615.71 polars==1.31.0 matplotlib==3.10.3 \
    contourpy==1.3.2 cycler==0.12.1 fonttools==4.58.0 kiwisolver==1.4.8 \
    pyparsing==3.2.3 python-dateutil==2.9.0.post0 six==1.17.0

# Docker builds have no GPU. Import the public builder, not the internal
# multiplex module (which queries CUDA device 0 on import). No model weights.
PYTHONPATH="$target" YOLO_CONFIG_DIR=/tmp/foxhunter-git/yolo YOLO_OFFLINE=1 \
YOLO_AUTOINSTALL=0 HF_HUB_OFFLINE=1 python -B - <<'PY'
from pathlib import Path

import cv2
import pkg_resources
import torch
import torchvision
import triton
import ultralytics
from sam3.model.tokenizer_ve import SimpleTokenizer
from sam3.model_builder import build_sam3_multiplex_video_predictor
from ultralytics import YOLO

assert ultralytics.__version__ == "8.4.104"
assert callable(YOLO) and callable(build_sam3_multiplex_video_predictor)
assert not Path(torch.__file__).is_relative_to("/opt/fox-mosaic")
SimpleTokenizer(pkg_resources.resource_filename("sam3", "assets/bpe_simple_vocab_16e6.txt.gz"))
PY
