#!/usr/bin/env bash
set -Eeuo pipefail

COMFYUI_ROOT="${COMFYUI_ROOT:-/opt/ComfyUI}"
CUSTOM="${COMFYUI_ROOT}/custom_nodes"
mkdir -p "${CUSTOM}"

install_pinned() {
  local repository="$1" revision="$2" directory="$3"
  shift 3
  if [[ "$#" == 0 ]]; then set -- .; fi
  local target="${CUSTOM}/${directory}"
  # Keep Git objects on the build-only tmpfs, not inside each shipped node.
  local repo="/tmp/foxhunter-git/${directory}"
  git init -q --bare "${repo}"
  git -C "${repo}" fetch -q --depth 1 "https://github.com/${repository}.git" "${revision}"
  test "$(git -C "${repo}" rev-parse FETCH_HEAD)" = "${revision}"
  mkdir -p "${target}"
  git -C "${repo}" --work-tree="${target}" checkout -q FETCH_HEAD -- "$@"
  echo "[foxhunter] pinned ${repository}@${revision}"
}

install_pinned tazmannner/ComfyUI-H3-AnimeCadence bfc249ed2e356c7354869d1a8a23885345f6794f ComfyUI-H3-AnimeCadence
install_pinned Adudeguyman/ComfyUI-Fantastic-MiniMaxH3-PromptBuilder 22e719fe89336c628383363182a4da3cb58d4f9b ComfyUI-Fantastic-MiniMaxH3-PromptBuilder
install_pinned pixaroma/ComfyUI-Pixaroma a350978508b2105b3107ae735c78b389701e16e1 ComfyUI-Pixaroma
install_pinned ethanfel/ComfyUI-H3-Prompt-IDE c1667471203bc3afd0385e0711230ec968ff3dae ComfyUI-H3-Prompt-IDE
install_pinned Luisacaotica/ComfyUI-MiniMaxH3Mod 517e8c419a8584fbf69fceb487bc39d83e6a6ec8 ComfyUI-MiniMaxH3Mod
install_pinned chrisgoringe/cg-use-everywhere ffc99037eea8eac4d4ad20bb72a12a87740279a9 cg-use-everywhere
install_pinned Kosinkadink/ComfyUI-VideoHelperSuite 4d907bee61e92c2e65af3bd6383a4e4d356126d1 ComfyUI-VideoHelperSuite
install_pinned rgthree/rgthree-comfy bc48c6aaeca87bedbc14245d89f9bc6be37a630e rgthree-comfy
install_pinned kijai/ComfyUI-KJNodes ab72eda7ffad6280422d71ab7d54d3fb87c0ba18 ComfyUI-KJNodes
install_pinned GACLove/ComfyUI-VFI 6176a430f12cd16003f4664c1e3c6af8e96cc3c6 ComfyUI-VFI
# 04B: circular sampling and AV decode only need ComfyUI + Torch. Do not
# ship the example templates/GIFs or install the optional FILM/RIFE backend.
install_pinned pxl-pshr/ComfyUI-MiniMaxH3-Loop e18b1de3d41f5dd8f4ad5fcdc50a72264d2746e6 ComfyUI-MiniMaxH3-Loop __init__.py LICENSE pyproject.toml
# 04C has the same public decoder ID as 04B. Import only the implementation
# through our adapter, outside custom_nodes, without its registration module.
CUSTOM="${COMFYUI_ROOT}" install_pinned darkshark9/ComfyUI-H3-Circular-Loop 2dafeae1ad0761247ba8ff5c422f32c6ece7eebe foxhunter_time comfyui_h3_loop_time.py LICENSE

# Full KJNodes requires these non-Torch packages. Headless OpenCV also serves
# VideoHelperSuite without replacing the container's working PyTorch stack.
pip install --no-cache-dir -r "${CUSTOM}/ComfyUI-KJNodes/requirements.txt" \
  imageio-ffmpeg
python -m pip check
