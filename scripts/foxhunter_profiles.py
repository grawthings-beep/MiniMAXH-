"""Select only the FoxHunter assets needed by this disposable Pod."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
VAE = "minimax_h3_video_vae_fp16.safetensors"
AUDIO = "minimax_h3_audio_vae_fp32.safetensors"
CLIP = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
BFS = "MINIMAX/minimax_h3_character_swap_v1.1_ref2va_fro.safetensors"
DMD = "MINIMAX/minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors"
LIPS = "MINIMAX/LickingLips_V1_H3.safetensors"

ADAPTERS = [
    {"path": "loras/" + BFS, "size": 80673112, "verify_sha256": True,
     "sha256": "ab21167bed71db99ac09527ad1f26f5f3517687ebf2e1f1bd5e91cc0bdf9b9c3",
     "source_url": "https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/resolve/"
                   "5a2770de134c2f006790dddcb9ecaad3d88836f2/loras/" + Path(BFS).name},
    {"path": "loras/" + DMD, "size": 2285989092, "verify_sha256": True,
     "sha256": "693f41129785f31a820d32100b698cdcc42182c27c291f37f47d1ca5f38f5c20",
     "source_url": "https://huggingface.co/drbaph/MiniMax-H3-Turbo-Lora-ComfyUI/resolve/"
                   "bb2bc497cbaca89dadd0bcf1856eed4f8275be20/experimental/" + Path(DMD).name},
]


def select(mode):
    if mode not in ("base", "swap", "all"):
        raise ValueError("H3_FOXHUNTER_MODE must be base, swap or all")
    base = json.loads((ROOT/"manifests/foxhunter_models.json").read_text(encoding="utf-8"))
    if mode == "base":
        return base
    official = json.loads((ROOT/"manifests/minimax_h3_r2v.json").read_text(encoding="utf-8"))
    # All four official files were checked against the FoxHunter Comfy-Org revision.
    files = {f["path"]: f for f in base["files"]} if mode == "all" else {}
    for item in official["files"] + ADAPTERS:
        if item["path"] in files and files[item["path"]]["sha256"] != item["sha256"]:
            raise ValueError("Conflicting shared FoxHunter model: " + item["path"])
        files[item["path"]] = item
    return dict(base, files=list(files.values()), total_bytes=sum(f["size"] for f in files.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = select(args.mode)
    args.output.write_text(json.dumps(manifest), encoding="utf-8")
    print(f"[foxhunter] {args.mode}: {manifest['total_bytes']/1e9:.2f} GB + optional LoRA")
