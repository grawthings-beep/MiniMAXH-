#!/usr/bin/env python3
"""Static contract for the imported FoxFur Seed Hunter workflow and models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foxhunter_checkpoints import CHECKPOINTS, DEFAULT_MODEL
from prepare_foxhunter_workflow import MOSAIC_DEFAULTS, MYSTIC, UPSCALE, SOURCE_SHA256


REQUIRED_CUSTOM_TYPES = {
    "AnimeCadence", "MiniMaxH3MediaLoader", "MiniMaxH3ReferenceSplitter",
    "H3PromptIDE", "H3PromptReferenceInputs", "PixaromaLoraLoader",
    "PixaromaGroupSwitch", "PixaromaSwitch", "PixaromaSliders", "PixaromaLabel",
    "PixaromaText", "MiniMaxH3RefModsLoader", "MiniMaxH3RefModApply",
    "RIFEInterpolation", "Anything Everywhere", "Any Switch (rgthree)",
    "VHS_VideoCombine", "VHS_LoadAudioUpload", "easy seed", "easy ifElse",
    "MiniMaxLowVRAMAttention", "MiniMaxChunkFeedForward",
    "ModelPreviewOverrideKJ", "FoxHunterUpscaleChoice", "FoxHunterUpscale",
    "FoxHunterRefineSigmas", "FoxHunterSaveTail",
    "FoxHunterLoopToggle", "FoxHunterLoopGuide", "FoxHunterLoopFinish",
    "FoxHunterLinearProfile", "FoxHunterLinearReference", "FoxHunterLinearFinish", "FoxHunterLinearDecode",
    "FoxHunterSeedAttention", "FoxHunterMosaicSettings", "FoxHunterMosaic",
}


def validate(workflow: dict, manifest: dict) -> None:
    key = manifest.get("foxhunter_model", DEFAULT_MODEL)
    preset = CHECKPOINTS[key]
    root = {n["id"]: n for n in workflow["nodes"]}
    definitions = {g["id"]: g for g in workflow["definitions"]["subgraphs"]}
    assert len(root) == 192 and len(definitions) == 6
    assert len(workflow["links"]) == 320
    assert all(link[1] in root and link[3] in root for link in workflow["links"])
    assert len({link[0] for link in workflow["links"]}) == len(workflow["links"])
    assert root[630]["widgets_values"] == [False]
    edges = {e[0]: e for e in workflow["links"]}
    assert root[641]["type"] == "FoxHunterSeedAttention" and root[641]["mode"] == 0
    assert root[641]["widgets_values"] == ["OFF", 1.35]
    assert root[402]["mode"] == 4
    for dest, slot, src in [(555, 1, 554), (402, 0, 106), (641, 0, 106), (641, 1, 402),
                            (125, 0, 641), (133, 0, 641), (143, 0, 641), (553, 0, 106)]:
        lid = root[dest]["inputs"][slot]["link"]
        assert edges[lid][1:] == [src, 0, dest, slot, "MODEL"]
        assert lid in root[src]["outputs"][0]["links"]
    assert root[637]["widgets_values"] == [True, 1., 2.6, True]
    assert root[638]["widgets_values"] == ["Picture 1"]
    assert root[189]["type"] == "FoxHunterLinearDecode"
    for key, name, origin in [(637, "loop", 630), (638, "positive", 459), (272, "positive", 638),
                              (639, "positive", 638), (639, "legacy", 135), (639, "baseline", 600),
                              (621, "samples", 639), (612, "on_true", 639), (189, "samples", 621)]:
        lid = next(p["link"] for p in root[key]["inputs"] if p["name"] == name)
        assert edges[lid][1:3] == [origin, 0] and lid in root[origin]["outputs"][0]["links"]
    for key, latent in ((631, 254), (632, 604)):
        assert root[key]["type"] == "FoxHunterLoopGuide"
        ports = {port["name"]: edges[port["link"]][1:3] for port in root[key]["inputs"]}
        assert ports == dict(positive=[459, 0], latent=[latent, 0], vae=[171, 0],
                             enabled=[630, 0], image=[417, 0],
                             **({"normal": [279, 0]} if key == 631 else {}))
    assert root[642]["type"] == "FoxHunterMosaicSettings" and root[642]["mode"] == 0
    assert root[642]["widgets_values"] == list(MOSAIC_DEFAULTS.values())
    assert root[642]["widgets_values_named"] == MOSAIC_DEFAULTS
    for key, source, sinks in ((643, 633, (34,)), (644, 634, (18,)), (645, 635, (134,)),
                               (646, 636, (144,)), (647, 611, (602, 603))):
        assert root[key]["type"] == "FoxHunterMosaic" and root[key]["mode"] == root[source]["mode"]
        ports = {port["name"]: edges[port["link"]][1:3] for port in root[key]["inputs"]}
        assert ports == dict(images=[source, 0], mosaic=[642, 0], loop=[630, 0])
        for sink in sinks:
            assert edges[root[sink]["inputs"][0]["link"]][1:3] == [key, 0]
            if source != 611:
                assert root[source]["type"] == "FoxHunterLoopFinish"
                assert edges[root[sink]["inputs"][1]["link"]][1:3] == [source, 1]
    assert root[649]["type"] == "PreviewAny"
    assert edges[root[649]["inputs"][0]["link"]][1:3] == [643, 1]
    assert root[171]["type"] in definitions
    assert root[171]["widgets_values"][0] == preset.filename
    assert root[171]["widgets_values_named"]["unet_name"] == preset.filename
    unet = next(n for n in definitions[root[171]["type"]]["nodes"] if n["type"] == "UNETLoader")
    assert unet["widgets_values"][0] == preset.filename
    assert unet["widgets_values_named"]["unet_name"] == preset.filename
    assert root[605]["widgets_values"] == ["LBH 2D", 1]
    assert root[135]["widgets_values"][1:] == ["euler", 4, 0.35]
    assert root[403]["mode"] == 4
    assert root[554]["widgets_values"][0]["loras"][0]["name"] == MYSTIC
    assert root[554]["widgets_values"][0]["loras"][0]["on"] is False
    assert root[554]["widgets_values"][0]["loras"][0]["sm"] == 0.5
    assert root[554]["widgets_values"][0]["loras"][0]["sc"] == 0.5
    assert root[554]["widgets_values_named"]["loras_ui"] == root[554]["widgets_values"][0]
    assert json.loads(root[554]["properties"]["loraLoaderState"]) == root[554]["widgets_values"][0]
    assert root[195]["mode"] == 0 and root[195]["widgets_values"] == [12, preset.audio_shift]
    assert root[195]["widgets_values_named"] == {"shift_video": 12, "shift_audio": preset.audio_shift}
    sliders = root[597]["properties"]["slidersState"]["sliders"]
    assert [slider["value"] for slider in sliders[:3]] == ["euler", "simple", preset.steps]
    assert root[22]["widgets_values"][:3] == ["euler", "simple", preset.steps]
    assert root[22]["widgets_values"][-1] == 5
    assert "Fox Fur Essence" not in root[365]["widgets_values"][0]
    assert workflow["extra"]["minimax_h3_foxhunter_import"]["source_sha256"] == SOURCE_SHA256
    all_types = {node["type"] for node in root.values()}
    for graph in definitions.values():
        all_types.update(node["type"] for node in graph["nodes"])
        node_ids = {node["id"] for node in graph["nodes"]}
        for link in graph["links"]:
            assert link["origin_id"] < 0 or link["origin_id"] in node_ids
            assert link["target_id"] < 0 or link["target_id"] in node_ids
    assert REQUIRED_CUSTOM_TYPES <= all_types, sorted(REQUIRED_CUSTOM_TYPES - all_types)
    files = {item["path"]: item for item in manifest["files"]}
    assert manifest["total_bytes"] == sum(item["size"] for item in files.values())
    assert len(files) == len(manifest["files"]) == 9
    for path in (
        "diffusion_models/" + preset.filename,
        "loras/" + MYSTIC,
        "latent_upscale_models/" + UPSCALE,
        "latent_upscale_models/" + UPSCALE.replace("_3d_", "_2d_"),
        "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "vae/minimax_h3_video_vae_int8_convrot.safetensors",
        "vae/minimax_h3_audio_vae_fp32.safetensors",
        "vae_approx/taeh3.safetensors",
        "rife/RIFEv4.26_0921.zip",
    ):
        assert path in files, path
    for item in files.values():
        assert len(item["sha256"]) == 64 and item["size"] > 0
        if "source_url" in item:
            assert item["source_url"].startswith("https://huggingface.co/")
            assert item.get("verify_sha256") is True
    model = files["diffusion_models/" + preset.filename]
    if key == DEFAULT_MODEL:
        assert model["civitai_file_url"] == "https://civitai.com/api/download/models/3294059?fileId=3185144"
    assert model["size"] == preset.size
    assert model["sha256"] == preset.sha256
    lora = files["loras/" + MYSTIC]
    assert lora["auth"] == "hf"
    assert lora["source_repo_id"] == "uwgm/illustrious"
    assert lora["source_path"] == "MysticXXX_MMH3-V5-ref2va.safetensors"
    assert lora["size"] == 138_339_432
    assert lora["sha256"] == "f57c76e761f7a5113e541ad58e84c648a5fe4d3cfbc277d0c44ae9763da29afe"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    validate(json.loads(args.workflow.read_text(encoding="utf-8")),
             json.loads(args.manifest.read_text(encoding="utf-8")))
    print("[foxhunter] Seed template and nine model assets verified")


if __name__ == "__main__":
    main()
