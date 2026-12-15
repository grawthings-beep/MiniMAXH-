#!/usr/bin/env bash
# Fetch only runtime sources, not example videos, optional servers or model files.
set -Eeuo pipefail
root="${COMFYUI_ROOT:?}/custom_nodes"
fetch() {
  local dest="$root/$1" base="https://raw.githubusercontent.com/$2/$3" file
  shift 3
  mkdir -p "$dest"
  for file in "$@" LICENSE; do
    curl -fsSL --retry 4 --retry-all-errors "$base/$file" -o "$dest/$file"
  done
}
fetch foxhunter_anime tazmannner/ComfyUI-H3-AnimeCadence \
  2973202d2039a4165414146e1d8b2c4ce7d17eaf cadence.py camera.py satsuei.py
fetch foxhunter_motion matlowai/ComfyUI-MAINodes \
  e019112ad20cdec3b1483c68fc1aefff401d2452 motion.py model_profiles.py h3_capabilities.py
fetch ComfyUI-H3-FastDerope tazmannner/ComfyUI-H3-FastDerope \
  229aee77f41114a827b1507103d5a562b3ff2d51 __init__.py color_anchor.py drawing.py \
  motion_gate.py prompt_retime.py tae_loader.py window_attention.py
