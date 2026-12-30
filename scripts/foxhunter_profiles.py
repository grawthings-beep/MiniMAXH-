"""Select only the FoxHunter assets needed by this disposable Pod."""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from foxhunter_checkpoints import CHECKPOINTS, DEFAULT_MODEL, select_checkpoint
from verify_models import verify_one

ROOT = Path(__file__).resolve().parents[1]
REF = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
FL = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
DMAD = "minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors"
TAE = "taeh3_full.safetensors"
DEROPE = [
    {"path": "vae_approx/" + TAE, "size": 22709752, "verify_sha256": True,
     "sha256": "4fd022bfcab08772fe0536b17ea1a3bbb5625be11e397868d1c5d891863d4c13",
     "source_url": "https://raw.githubusercontent.com/madebyollin/taehv/"
                   "9055eee0391548d1787938d040a161cbe396bf98/safetensors/taeh3.safetensors"},
    {"path": "loras/" + DMAD, "size": 366647000, "verify_sha256": True,
     "sha256": "ddfdd94f4c9a0f32bf3649bb8e98ca20db572e4db6bcd9cca546a5b33ea32d11",
     "source_url": "https://huggingface.co/Kijai/MiniMax-H3-experimental/resolve/"
                   "43680538b2fc75274b1852b41b1e9cc7956b5dfb/loras/" + DMAD},
]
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


def anime_variants(mode, variant=None):
    if mode not in ("base", "swap", "all", "anime"):
        raise ValueError("H3_FOXHUNTER_MODE must be base, swap, all or anime")
    variant = variant or ("i2v" if mode == "anime" else "off")
    if variant == "off" and mode != "anime":
        return ()
    if variant not in ("i2v", "r2v", "both"):
        raise ValueError("H3_ANIME_MODEL must be i2v, r2v or both (off only outside anime mode)")
    return ("i2v", "r2v") if variant == "both" else (variant,)


def select(mode, anime=None, extra_loras="0", model=DEFAULT_MODEL):
    variants = anime_variants(mode, anime)
    if extra_loras not in ("0", "1"):
        raise ValueError("H3_FOXHUNTER_EXTRA_LORAS must be 0 or 1")
    base = json.loads((ROOT/"manifests/foxhunter_models.json").read_text(encoding="utf-8"))
    if mode in ("base", "all"):
        select_checkpoint(base, model)
    if extra_loras == "1" and mode in ("base", "all"):
        extras = json.loads((ROOT/"manifests/foxhunter_extra_loras.json").read_text(encoding="utf-8"))
        base["optional_loras"] = [dict(item, verify_sha256=True) for item in extras]
    if mode == "base" and not variants:
        return base
    assets = list(base["files"]) if mode in ("all", "base") else []
    # Official weights share the FoxHunter Comfy-Org revision, including the
    # text encoder and both VAEs. Never download a second copy for comparison.
    for branch in ("r2v", "i2v"):
        if branch in variants or (branch == "r2v" and mode in ("all", "swap")):
            path = ROOT / f"manifests/minimax_h3_{branch}.json"
            assets.extend(json.loads(path.read_text(encoding="utf-8"))["files"])
    if mode in ("all", "swap"):
        assets.extend(ADAPTERS)
    if "i2v" in variants:
        assets.extend(DEROPE)
    files = {}
    for item in assets:
        if item["path"] in files and files[item["path"]]["sha256"] != item["sha256"]:
            raise ValueError("Conflicting shared FoxHunter model: " + item["path"])
        files[item["path"]] = item
    return dict(base, files=list(files.values()), total_bytes=sum(f["size"] for f in files.values()))


def plan_downloads(manifest, root, verify):
    """Use the same remaining-file list for disk preflight and transfer."""
    if verify not in ("size", "sha256"):
        raise ValueError("MODEL_VERIFY must be size or sha256")

    def cached(item):
        path = root / item["path"]
        # A preallocated, incomplete aria2 target may already have full size.
        if path.with_name(path.name + ".aria2").exists():
            return False
        return verify_one(root, item, verify)[1] == "ok"

    with ThreadPoolExecutor(max_workers=4) as pool:
        files = manifest["files"]
        ready = list(pool.map(cached, files))
    pending = [f for f, ok in zip(files, ready) if not ok]
    return dict(manifest, files=pending, cached=[f for f, ok in zip(files, ready) if ok],
                total_bytes=sum(f["size"] for f in pending))


def seed_workflow(manifest, ready_loras=None, *, for_loop=False):
    """Keep the exposed widgets, nested loaders and live Pixaroma controls in sync."""
    workflow = json.loads((ROOT/"workflows/foxhunter_seed_hunter_v3.json").read_text(encoding="utf-8"))
    model = manifest.get("foxhunter_model", DEFAULT_MODEL)
    preset = CHECKPOINTS[model]
    nodes = {n["id"]: n for n in workflow["nodes"]}
    graphs = {g["id"]: g["nodes"] for g in workflow["definitions"]["subgraphs"]}
    unet = next(n for n in graphs[nodes[171]["type"]] if n["type"] == "UNETLoader")
    for node in (nodes[171], unet):
        node["widgets_values"][0] = preset.filename
        node["widgets_values_named"]["unet_name"] = preset.filename
    if model != DEFAULT_MODEL:
        nodes[171]["title"] = preset.title
        workflow["extra"]["minimax_h3_foxhunter_import"]["model_profile"] = model
    nodes[195]["widgets_values"] = [12, preset.audio_shift]
    nodes[195]["widgets_values_named"].update(shift_video=12, shift_audio=preset.audio_shift)
    settings = nodes[22]
    values = ["euler", "simple", preset.steps]
    settings["widgets_values"][:3] = values
    settings["widgets_values_named"].update(sampler_name="euler", scheduler="simple", value_1=preset.steps)
    sliders = nodes[597]["properties"]["slidersState"]["sliders"]
    for slider, value in zip(sliders[:3], values, strict=True):
        slider["value"] = value
    inner = {n["type"]: n for n in graphs[settings["type"]]}
    for kind, fields in (("KSamplerSelect", {"sampler_name": "euler"}),
                         ("BasicScheduler", {"scheduler": "simple", "steps": preset.steps}),
                         ("INTConstant", {"value": preset.steps})):
        inner[kind]["widgets_values"][:len(fields)] = fields.values()
        inner[kind]["widgets_values_named"].update(fields)
    loader = next(n for n in workflow["nodes"] if n["id"] == 554 and n["type"] == "PixaromaLoraLoader")
    state = loader["widgets_values"][0]
    if for_loop:
        # 04 reads 00's picker. Preserve its original independent default.
        state["loras"][0]["on"] = True
    for item in manifest.get("optional_loras", []):
        if ready_loras is not None and item["path"] not in ready_loras:
            continue
        state["loras"].append(dict(
            id="l" + item["sha256"][:8], name=item["path"].removeprefix("loras/"),
            on=False, sm=item["strength"], sc=item["strength"], triggers=[], custom=[], at=True,
        ))
    loader["widgets_values_named"]["loras_ui"] = state
    loader["properties"]["loraLoaderState"] = json.dumps(state, separators=(",", ":"))
    loader["size"][1] = max(loader["size"][1], 96 + 40 * len(state["loras"]))
    return workflow


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=CHECKPOINTS)
    parser.add_argument("--anime")
    parser.add_argument("--extra-loras", default="0", choices=["0", "1"])
    parser.add_argument("--models", type=Path)
    parser.add_argument("--ready-loras", type=Path)
    parser.add_argument("--seed-workflow", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest = select(args.mode, args.anime, args.extra_loras, args.model)
    if not args.output and not args.seed_workflow:
        parser.error("specify --output or --seed-workflow")
    if args.seed_workflow:
        if args.mode not in ("base", "all"):
            parser.error("--seed-workflow requires base or all")
        ready = args.ready_loras.read_text(encoding="utf-8").splitlines() if args.ready_loras else None
        from verify_foxhunter import validate
        workflow = seed_workflow(manifest, ready)
        validate(workflow, select("base", model=args.model))
        args.seed_workflow.write_text(json.dumps(workflow, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    if args.output:
        if args.models:
            manifest = plan_downloads(manifest, args.models, os.environ.get("MODEL_VERIFY", "size"))
        args.output.write_text(json.dumps(manifest), encoding="utf-8")
        print(f"[foxhunter] {args.mode}: {len(manifest.get('cached', []))} cached; "
              f"{manifest['total_bytes']/1e9:.2f} GB remaining + optional LoRA")
