#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="/opt/minimax-h3"
COMFYUI_ROOT="${COMFYUI_ROOT:-/opt/ComfyUI}"
MODEL_DIR="${COMFYUI_MODEL_DIR:-${COMFYUI_ROOT}/models}"
MANIFEST="${ROOT}/manifests/foxhunter_models.json"
WORKFLOW="${ROOT}/workflows/foxhunter_seed_hunter_v3.json"

if [[ "${H3_PROFILE:-foxhunter}" != "foxhunter" ]]; then
  echo "[foxhunter] this image only supports H3_PROFILE=foxhunter" >&2
  exit 79
fi
if [[ "${ACCEPT_MINIMAX_H3_LICENSE:-0}" != "1" ]]; then
  echo "[license] Review https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE and set ACCEPT_MINIMAX_H3_LICENSE=1" >&2
  exit 64
fi
if [[ "${MINIMAX_H3_SEPARATE_LICENSE:-0}" != "1" && "${MINIMAX_H3_LICENSEE_IN_APPLICABLE_TERRITORY:-0}" != "1" ]]; then
  echo "[license] Confirm the licensee's applicable territory or separate authorization" >&2
  exit 65
fi

for node_dir in ComfyUI-H3-AnimeCadence ComfyUI-Fantastic-MiniMaxH3-PromptBuilder \
  ComfyUI-Pixaroma ComfyUI-H3-Prompt-IDE ComfyUI-MiniMaxH3Mod cg-use-everywhere \
  ComfyUI-VideoHelperSuite rgthree-comfy ComfyUI-KJNodes ComfyUI-VFI foxhunter_compat \
  ComfyUI-H3-FastDerope foxhunter_anime foxhunter_motion; do
  test -f "${COMFYUI_ROOT}/custom_nodes/${node_dir}/__init__.py" || {
    echo "[foxhunter] required node pack missing: ${node_dir}" >&2
    exit 77
  }
done
command -v ffmpeg >/dev/null
command -v ffprobe >/dev/null
test -f "${COMFYUI_ROOT}/custom_nodes/foxhunter_compat/extend.py"
test -f "${COMFYUI_ROOT}/custom_nodes/foxhunter_compat/swap.py"
test -f "${COMFYUI_ROOT}/custom_nodes/foxhunter_compat/loop_guide.py"
test -f "${COMFYUI_ROOT}/custom_nodes/foxhunter_compat/loop_finish.py"
for part in mosaic mosaic_video mosaic_worker mosaic_detect mosaic_track mosaic_sam; do
  test -s "${COMFYUI_ROOT}/custom_nodes/foxhunter_compat/${part}.py"
done
export COMFYUI_MODEL_DIR="${MODEL_DIR}"
mkdir -p "${MODEL_DIR}/auto_mosaic" "${COMFYUI_ROOT}/input" "${COMFYUI_ROOT}/output" \
  "${COMFYUI_ROOT}/temp" "${COMFYUI_ROOT}/user/default/workflows"
python "${ROOT}/scripts/verify_foxhunter.py" --workflow "${WORKFLOW}" --manifest "${MANIFEST}"
MODE="${H3_FOXHUNTER_MODE:-all}"
PRELOAD="${H3_FOXHUNTER_MOSAIC_PRELOAD:-OFF}"
case "${PRELOAD}" in
  OFF|Fast|Precision|Ultra) ;;
  *) echo "[mosaic] H3_FOXHUNTER_MOSAIC_PRELOAD: OFF, Fast, Precision or Ultra" >&2; exit 64 ;;
esac
CHECKPOINT="${H3_FOXHUNTER_MODEL:-eros-beta5}"
WF_DIR="${COMFYUI_ROOT}/user/default/workflows"
MANIFEST="$(mktemp /tmp/foxhunter-selected.XXXXXXXX)"
READY_LORAS="$(mktemp /tmp/foxhunter-ready.XXXXXXXX)"
trap 'rm -f -- "${MANIFEST}" "${READY_LORAS}"' EXIT
PROFILE_ARGS=(--mode "${MODE}" --anime "${H3_ANIME_MODEL:-}")
EXTRA_LORAS="${H3_FOXHUNTER_EXTRA_LORAS:-0}"
SEED_ARGS=("${PROFILE_ARGS[@]}" --model "${CHECKPOINT}" --extra-loras "${EXTRA_LORAS}")
if [[ "${MODE}" != mosaic ]]; then
  python "${ROOT}/scripts/foxhunter_profiles.py" "${SEED_ARGS[@]}" \
    --models "${MODEL_DIR}" --output "${MANIFEST}"
fi
if [[ "${MODE}" == anime ]]; then
  export H3_LICKING_LIPS=0
fi
if [[ "${MODE}" == base || "${MODE}" == all ]]; then
  test -s "${COMFYUI_ROOT}/custom_nodes/ComfyUI-MiniMaxH3-Loop/__init__.py"
  test -s "${COMFYUI_ROOT}/custom_nodes/ComfyUI-MiniMaxH3Mod/__init__.py"
  test -s "${COMFYUI_ROOT}/foxhunter_time/comfyui_h3_loop_time.py"
  for part in perfect_bridge perfect_finish perfect_loop perfect_reference perfect_detail perfect_speed perfect_attention \
    perfect_time perfect_quality perfect_save perfect_accel perfect_vae perfect_sol2; do
    test -s "${COMFYUI_ROOT}/custom_nodes/foxhunter_compat/${part}.py"
  done
fi

install_workflows() {
  python "${ROOT}/scripts/build_foxhunter_mosaic.py" --output-dir "${WF_DIR}"
  if [[ "${MODE}" == mosaic ]]; then return 0; fi
  local ready_args=()
  if [[ "${MINIMAX_H3_ENTRYPOINT_SMOKE:-0}" != 1 ]]; then
    ready_args=(--ready-loras "${READY_LORAS}")
  fi
  if [[ "${MODE}" == base || "${MODE}" == all ]]; then
    echo "[foxhunter] 00/01 model=${CHECKPOINT}"
    python "${ROOT}/scripts/foxhunter_profiles.py" "${SEED_ARGS[@]}" \
      "${ready_args[@]}" --seed-workflow "${WF_DIR}/00_FoxFur_Seed_Hunter_v3.json"
    python "${ROOT}/scripts/build_foxhunter_extend.py" --model "${CHECKPOINT}" --output-dir "${WF_DIR}"
    python "${ROOT}/scripts/build_foxhunter_perfect.py" --model "${CHECKPOINT}" --output-dir "${WF_DIR}" \
      --extra-loras "${EXTRA_LORAS}" "${ready_args[@]}"
  fi
  if [[ "${MODE}" == swap || "${MODE}" == all ]]; then
    python "${ROOT}/scripts/build_foxhunter_swap.py" --output-dir "${WF_DIR}" --models "${MODEL_DIR}" "${ready_args[@]}"
  fi
  python "${ROOT}/scripts/build_foxhunter_anime.py" --output-dir "${WF_DIR}" "${PROFILE_ARGS[@]}"
}

if [[ "${MINIMAX_H3_ENTRYPOINT_SMOKE:-0}" == "1" ]]; then
  install_workflows
  echo "[smoke] FoxFur entrypoint contract passed; no model download started"
  exit 0
fi

prepare_generation() {
  if [[ "${MODE}" == mosaic ]]; then
    echo "[foxhunter] 05 only; skipping H3 model downloads"
    return 0
  fi
  local PREFLIGHT=(--manifest "${MANIFEST}" --model-dir "${MODEL_DIR}"
    --json-out "${COMFYUI_ROOT}/user/default/foxhunter_runtime_profile.json")
  if [[ "${REQUIRE_COMFY_KITCHEN_CUDA:-0}" == "1" ]]; then
    PREFLIGHT+=(--require-comfy-kitchen-cuda)
  fi
  python "${ROOT}/scripts/preflight.py" "${PREFLIGHT[@]}"
  python "${ROOT}/scripts/download_foxhunter_models.py" --manifest "${MANIFEST}" --root "${MODEL_DIR}" \
    --ready-loras "${READY_LORAS}"
  if [[ "${MODE}" == base || "${MODE}" == all ]]; then
    python "${ROOT}/scripts/extract_foxhunter_rife.py" \
      --archive "${MODEL_DIR}/rife/RIFEv4.26_0921.zip" \
      --target "${MODEL_DIR}/rife/flownet.pkl"
  fi
}
if [[ "${PRELOAD}" != OFF ]]; then
  python "${ROOT}/scripts/foxhunter_mosaic_models.py" "${PRELOAD}"
fi
prepare_generation
install_workflows
rm -f -- "${MANIFEST}" "${READY_LORAS}"
trap - EXIT

read -r -a EXTRA_ARGS <<< "${COMFYUI_ARGS:---lowvram --vram-headroom 2}"
if [[ " ${EXTRA_ARGS[*]} " != *" --fast-disk "* && " ${EXTRA_ARGS[*]} " != *" --disable-fast-disk "* ]]; then
  EXTRA_ARGS+=(--disable-fast-disk)
fi
cd "${COMFYUI_ROOT}"
echo "[foxhunter] setup ${SECONDS}s; starting ComfyUI at :${COMFYUI_PORT:-8188}; workflows=${MODE}"
exec python main.py --listen 0.0.0.0 --port "${COMFYUI_PORT:-8188}" "${EXTRA_ARGS[@]}"
