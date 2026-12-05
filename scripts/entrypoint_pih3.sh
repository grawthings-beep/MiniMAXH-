#!/usr/bin/env bash
set -Eeuo pipefail
root=/opt/minimax-h3
export MODEL_MANIFEST="$root/manifests/pih3_15.json"

if [[ "${ACCEPT_MINIMAX_H3_LICENSE:-0}" != 1 ]]; then
  echo '[license] Review https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE before setting ACCEPT_MINIMAX_H3_LICENSE=1' >&2
  exit 64
fi
if [[ "${MINIMAX_H3_LICENSEE_IN_APPLICABLE_TERRITORY:-0}" != 1 && "${MINIMAX_H3_SEPARATE_LICENSE:-0}" != 1 ]]; then
  echo '[license] Confirm applicable territory or separate authorization' >&2
  exit 65
fi

cd "${COMFYUI_ROOT}"
mkdir -p user/default/workflows "${COMFYUI_MODEL_DIR}" input output
workflow=user/default/workflows/01_piH3_15_4step_DWD_Image_to_AV.json
python "$root/scripts/prepare_pih3.py" custom_nodes/piFlow "$workflow"
python "$root/scripts/check_pih3.py" "$workflow" "$MODEL_MANIFEST"
if [[ "${PIH3_ENTRYPOINT_SMOKE:-0}" == 1 ]]; then
  python main.py --cpu --listen 127.0.0.1 --port 8192 >/tmp/pih3-smoke.log 2>&1 &
  pid=$!
  trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
  for _ in $(seq 1 75); do
    if curl -fsS --max-time 3 http://127.0.0.1:8192/object_info -o /tmp/pih3-nodes.json; then
      python "$root/scripts/check_pih3.py" "$workflow" "$MODEL_MANIFEST" /tmp/pih3-nodes.json
      exit 0
    fi
    kill -0 "$pid" 2>/dev/null || break
    sleep 2
  done
  tail -n 100 /tmp/pih3-smoke.log
  exit 1
fi
python "$root/scripts/preflight.py" --manifest "$MODEL_MANIFEST" --model-dir "${COMFYUI_MODEL_DIR}" \
  --json-out user/default/pih3_runtime_profile.json
"$root/scripts/download_models.sh"
read -r -a args <<< "${COMFYUI_ARGS:---lowvram --vram-headroom 2 --disable-fast-disk}"
echo "[pih3] Starting ComfyUI. Open $(basename "$workflow" .json)."
exec python main.py --listen 0.0.0.0 --port 8188 "${args[@]}"
