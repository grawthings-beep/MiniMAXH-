#!/usr/bin/env python3
"""Import FoxFurEssence Seed Hunter v3 as a safe, portable RunPod preset.

The supplied JSON is data, not instructions. Keep the preview branches
and apply the local model, refinement and handoff defaults.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


SOURCE_SHA256 = "8c4df9a03003da0527a04ee915a00a65319aaa359b0e264edeaa6841264f4a94"
SOURCE_SINGULARITY = "Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors"
EROS = "10Eros_Max_h3_TURBO-hybrid_beta5_w4a8_14gb_optimized.safetensors"
UPSCALE = "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
SOURCE_SILVER = "minimax_h3_ref2v_turbo_silver_dareties_comfy_pruned_v2.safetensors"
MYSTIC = "MINIMAX/MysticXXX_MMH3-V5-ref2va.safetensors"
MOSAIC_DEFAULTS = dict(mode="OFF", coverage_preset="JUST", confidence=0.30,
                       iou_threshold=0.50, block_size=20, max_gap_frames=3, device="auto")
NEUTRAL_PROMPT = """subject_definitions:
<Subject 1> is the same character shown in <Picture 1>. Preserve the reference character's face, hairstyle, outfit, proportions, and original rendering style.

summary:
A short, continuous character scene using the supplied reference picture.

retention_analysis:
Keep the character recognizable in every visible frame.

detailed_description:
The character notices the viewer, makes one clear, purposeful movement, and ends in a stable close shot. Keep the camera motion and physical reactions coherent. No extra people or cuts.

overall_soundscape:
Natural location ambience and a soft sound synchronized with the visible movement. No spoken dialogue.

non_diegetic_music:
N/A"""


def import_workflow(source: Path) -> dict:
    raw = source.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != SOURCE_SHA256:
        raise ValueError(f"Unexpected source JSON SHA256: {actual}")
    workflow = json.loads(raw)
    nodes = {node["id"]: node for node in workflow["nodes"]}
    expected = {22: "b240b117-e18a-4bbf-bc5e-580a3284e8ac", 171: "fc72fed4-8bc4-4873-9164-c09cc633cce6", 195: "MiniMaxH3SigmaShift", 365: "H3PromptIDE", 554: "PixaromaLoraLoader", 597: "PixaromaSliders", 605: "LatentUpscaleModelLoader"}
    if any(nodes[node_id]["type"] != kind for node_id, kind in expected.items()):
        raise ValueError("Source graph layout changed; refusing to patch unknown nodes")
    if nodes[171]["widgets_values"][0] != SOURCE_SINGULARITY:
        raise ValueError("Source does not select the expected Singularity v1.3 model")
    nodes[171]["widgets_values"][0] = EROS
    nodes[171]["widgets_values_named"]["unet_name"] = EROS
    nodes[22]["widgets_values"][:3] = ["euler", "simple", 8]
    nodes[22]["widgets_values"][-1] = 5
    sliders = nodes[597]["properties"]["slidersState"]["sliders"]
    if [slider["name"] for slider in sliders[:3]] != [
        "sampler name", "scheduler", "steps - 1st stage"
    ]:
        raise ValueError("Source first-pass controls changed")
    for slider, value in zip(sliders[:3], ("euler", "simple", 8)):
        slider["value"] = value
    # Eros beta5 Turbo's creator recommends 12 video / 7+ audio shift with
    # Euler + simple at 8 steps. The source workflow bypasses this node.
    if nodes[195]["mode"] != 4:
        raise ValueError("Source sigma-shift node is no longer bypassed")
    nodes[195]["mode"] = 0
    nodes[195]["widgets_values"] = [12, 7]
    nodes[195]["widgets_values_named"].update(shift_video=12, shift_audio=7)
    nodes[365]["widgets_values"][0] = NEUTRAL_PROMPT
    nodes[605]["widgets_values"][0] = UPSCALE
    lora = nodes[554]["widgets_values"][0]["loras"]
    if len(lora) != 1 or not lora[0]["name"].replace("\\", "/").endswith(SOURCE_SILVER):
        raise ValueError("Source Silver LoRA selection changed")
    # Eros beta5 already contains a Turbo delta. Do not stack Silver Turbo.
    lora[0]["name"] = MYSTIC
    lora[0]["sm"] = 0.5
    lora[0]["sc"] = 0.5
    nodes[554]["widgets_values_named"]["loras_ui"] = nodes[554]["widgets_values"][0]
    nodes[554]["properties"]["loraLoaderState"] = json.dumps(
        nodes[554]["widgets_values"][0], ensure_ascii=False, separators=(",", ":")
    )
    for subgraph in workflow["definitions"]["subgraphs"]:
        if subgraph["id"] == nodes[171]["type"]:
            unet = next(node for node in subgraph["nodes"] if node["type"] == "UNETLoader")
            unet["widgets_values"][0] = EROS
            unet["widgets_values_named"]["unet_name"] = EROS
    for node in workflow["nodes"]:
        if node["type"] == "VHS_VideoCombine":
            node["widgets_values"]["videopreview"] = {"hidden": False, "paused": False, "params": {}}
    workflow.setdefault("extra", {})["minimax_h3_foxhunter_import"] = {
        "source_sha256": SOURCE_SHA256,
        "first_run_seconds": 5,
        "model_profile": "eros-beta5-w4a8-mystic-v5",
        "gpu_generation_verified": False,
    }
    return add_mosaic(add_generation_attention(add_quality_mode(add_loop(upgrade_quality(workflow)))))


def upgrade_quality(workflow):
    nodes = {node["id"]: node for node in workflow["nodes"]}
    edges = {edge[0]: edge for edge in workflow["links"]}

    def convert(node, kind, title):
        node.update(type=kind, title=title)
        props = node["properties"]
        props["Node name for S&R"] = kind
        props.pop("cnr_id", None)
        props.pop("ver", None)

    convert(nodes[605], "FoxHunterUpscaleChoice", "Upscaler  /  Sharpness only for 2D")
    nodes[605].update(size=[432, 78], widgets_values=["LBH 2D", 1],
                      widgets_values_named={"method": "LBH 2D", "sharpness_2d": 1})
    nodes[605]["outputs"][0].update(name="FOX_UPSCALE", type="FOX_UPSCALE")
    edges[80821][-1] = "FOX_UPSCALE"
    convert(nodes[604], "FoxHunterUpscale", "LBH")
    nodes[604]["inputs"][0]["type"] = "FOX_UPSCALE"
    nodes[403]["mode"] = 4  # bypass stage-two SLA, leave stage one alone
    stage = nodes[135]
    stage["size"][1] = 756
    stage["widgets_values"][1:] = ["euler", 4, 0.35]
    stage["widgets_values_named"].update(sampler_name="euler", steps=4, denoise=0.35)
    graph = next(g for g in workflow["definitions"]["subgraphs"] if g["id"] == stage["type"])
    for owner in (stage, graph):
        next(i for i in owner["inputs"] if i["name"] == "denoise")["label"] = "start sigma"
    inner = {n["id"]: n for n in graph["nodes"]}
    for n in inner.values():
        n["mode"] = 0  # toggle the parent, not the internals
    inner[30].update(widgets_values=["euler"], widgets_values_named={"sampler_name": "euler"})
    convert(inner[360], "FoxHunterRefineSigmas", "Direct start sigma → 0")
    inner[360].update(widgets_values=[4, 0.35], widgets_values_named={"steps": 4, "denoise": 0.35})
    label = json.loads(nodes[576]["widgets_values"][0])
    label["text"] = ("Stage 2: Euler / 4 steps / sigma 0.35\n"
                     "2D sharpness 1 = faithful, 6 = sharp\n"
                     "Noise? Lower sigma to 0.25.\n3D ignores sharpness.")
    text = json.dumps(label, separators=(",", ":"))
    nodes[576].update(widgets_values=[text], widgets_values_named={"label_json": text})

    # Inline passthroughs only run on evaluated paths. No additional output
    # node should force disabled previews or the upscale sampler to execute.
    for link, name, x, y in [(1263, "Preview1", 4284, 6192), (1484, "Preview2", 5136, 6192),
                             (1281, "Preview3", 5988, 6192), (6012, "Final", 6864, 6552),
                             (27481, "Single", 4284, 6372)]:
        edge = edges[link]
        _, origin, slot, _, _, typ = edge
        workflow["last_node_id"] += 1
        workflow["last_link_id"] += 1
        key, new = workflow["last_node_id"], workflow["last_link_id"]
        out = nodes[origin]["outputs"][slot]["links"]
        out[out.index(link)] = new
        workflow["links"].append([new, origin, slot, key, 0, typ])
        edge[1:3] = [key, 0]
        workflow["nodes"].append(dict(
            id=key, type="FoxHunterSaveTail", title="01 Handoff · " + name,
            pos=[x, y], size=[308, 106], order=len(workflow["nodes"]), flags={},
            mode=nodes[origin]["mode"], properties={"Node name for S&R": "FoxHunterSaveTail"},
            inputs=[dict(name="samples", type=typ, link=new)],
            outputs=[dict(name=typ, type=typ, links=[link])],
            widgets_values=[True, name], widgets_values_named=dict(enabled=True, label=name)))
    return workflow


def add_loop(workflow):
    """Add the two-stage loop to the 00 template, preserving user-facing switches."""
    nodes = {node["id"]: node for node in workflow["nodes"]}
    edges = {edge[0]: edge for edge in workflow["links"]}
    if workflow["last_node_id"] != 622:
        raise ValueError("Expected the FoxHunter 00 handoff layout before adding loop nodes")

    def add(key, kind, title, pos, size, outputs, *, collapsed=False, mode=0):
        node = dict(id=key, type=kind, title=title, pos=pos, size=size,
                    order=len(workflow["nodes"]), flags={"collapsed": collapsed}, mode=mode,
                    properties={"Node name for S&R": kind}, inputs=[],
                    outputs=[dict(name=name, type=typ, links=[]) for name, typ in outputs],
                    widgets_values=[])
        workflow["nodes"].append(node)
        nodes[key] = node
        workflow["last_node_id"] = key
        return node

    def connect(key, name, src, slot=0):
        output = nodes[src]["outputs"][slot]
        inputs = nodes[key]["inputs"]
        workflow["last_link_id"] += 1
        lid = workflow["last_link_id"]
        workflow["links"].append([lid, src, slot, key, len(inputs), output["type"]])
        output["links"].append(lid)
        inputs.append(dict(name=name, type=output["type"], link=lid))

    def redirect(lid, key, slot=0):
        edge = edges[lid]
        nodes[edge[1]]["outputs"][edge[2]]["links"].remove(lid)
        edge[1:3] = [key, slot]
        nodes[key]["outputs"][slot]["links"].append(lid)

    control = add(630, "FoxHunterLoopToggle", "Seamless Loop · 画像1枚 → 両端＋音声",
                  [2040, 6336], [372, 84], [("loop", "BOOLEAN")])
    control.update(widgets_values=[False], widgets_values_named={"enabled": False},
                   color="#16433b", bgcolor="#18332f")

    # #459 contains the reference information, but not the old manual guides.
    # Do not carry stage-one keyframes onto the refined spatial grid.
    for key, name, latent, pos in [(631, "Preview", 254, [3648, 6480]),
                                    (632, "Upscale", 604, [7332, 6756])]:
        add(key, "FoxHunterLoopGuide", "Loop · " + name, pos, [300, 162],
            [("positive", "CONDITIONING")])
        connect(key, "positive", 459)
        connect(key, "latent", latent)
        connect(key, "vae", 171)
        connect(key, "enabled", 630)
        connect(key, "image", 417)
    connect(631, "normal", 279)
    for lid in (44009, 44010, 44011):
        redirect(lid, 631)
    redirect(81554, 632)

    # Keep the raw AV latents available to the upscaler and handoff. Each
    # video encoder gets one independent trim, never a pre-trimmed input.
    for key, mux, pos in [(633, 34, [7656, 6756]), (634, 18, [4284, 6552]),
                          (635, 134, [5136, 6552]), (636, 144, [5988, 6552])]:
        final = mux == 34
        add(key, "FoxHunterLoopFinish", "Loop · " + ("Final" if final else f"Preview {key - 633}"),
            pos, [300, 124], [("IMAGE", "IMAGE"), ("AUDIO", "AUDIO")],
            collapsed=not final, mode=nodes[mux]["mode"])
        image, audio = (port["link"] for port in nodes[mux]["inputs"][:2])
        connect(key, "images", *edges[image][1:3])
        connect(key, "fps", 170 if final else 169)
        connect(key, "enabled", 630)
        connect(key, "audio", *edges[audio][1:3])
        redirect(image, key)
        redirect(audio, key, 1)
        # VHS otherwise pads audio with silence before "-shortest", which
        # can leave an extra AAC packet at the end of a loop.
        connect(mux, "trim_to_audio", 630)
        nodes[mux]["inputs"][-1]["widget"] = {"name": "trim_to_audio"}
    return workflow


def add_quality_mode(workflow):
    """Add a lazy HQ alternative inside 00's existing Final Upscale Pass."""
    nodes = {n["id"]: n for n in workflow["nodes"]}
    links = {e[0]: e for e in workflow["links"]}
    if max(nodes) != 636:
        raise ValueError("Expected the 00 loop/handoff template")

    def add(key, kind, title, pos, size, out, values, *, collapsed=False, mode=0):
        node = dict(id=key, type=kind, title=title, pos=pos, size=size,
                    order=len(workflow["nodes"]), flags={"collapsed": collapsed}, mode=mode,
                    properties={"Node name for S&R": kind}, inputs=[],
                    outputs=[dict(name=out, type=out, links=[])], widgets_values=values)
        workflow["nodes"].append(node)
        nodes[key] = node
        workflow["last_node_id"] = key
        return node

    def connect(key, name, src, slot=0, widget=False):
        output = nodes[src]["outputs"][slot]
        ports = nodes[key]["inputs"]
        port = next((p for p in ports if p["name"] == name), None)
        if port is None:
            port = dict(name=name, type=output["type"], link=None)
            ports.append(port)
        assert port["link"] is None and port["type"] == output["type"]
        workflow["last_link_id"] += 1
        lid = workflow["last_link_id"]
        port["link"] = lid
        if widget:
            port["widget"] = {"name": name}
        output["links"].append(lid)
        workflow["links"].append([lid, src, slot, key, ports.index(port), output["type"]])

    def replace_input(key, name, src):
        port = next(p for p in nodes[key]["inputs"] if p["name"] == name)
        lid = port["link"]
        edge = links[lid]
        nodes[edge[1]]["outputs"][edge[2]]["links"].remove(lid)
        edge[1:3] = [src, 0]
        nodes[src]["outputs"][0]["links"].append(lid)

    panel = add(637, "FoxHunterLinearProfile", "HQ / 自動RefMod ＋ 分割3D · 2step",
                [2040, 6468], [372, 142], "FOX_LINEAR", [True, 1., 2.6, True])
    panel.update(color="#16433b", bgcolor="#18332f")
    connect(637, "loop", 630)
    add(638, "FoxHunterLinearReference", "HQ · 自動RefMod", [3650, 6428],
        [294, 126], "CONDITIONING", ["Picture 1"], collapsed=True)
    connect(638, "positive", 459)
    connect(638, "profile", 637)
    replace_input(272, "positive", 638)
    # Keep the original, isolated LOOP guides. Normal stage 1 reaches #638
    # through #272 / #279 even when the two manual guides are bypassed.
    nodes[576]["pos"] = [7380, 4940]
    nodes[576]["mode"] = 0
    label = json.loads(nodes[576]["widgets_values"][0])
    label["text"] = ("HQ: LBH 3D ×2 / 2 steps σ0.25 / Preview audio\n"
                     "Legacy: use settings below (2D / 4 steps σ0.35)\n"
                     "HQ switch: below Video Settings (1st Pass)")
    encoded = json.dumps(label, separators=(",", ":"))
    nodes[576].update(widgets_values=[encoded], widgets_values_named={"label_json": encoded})
    add(639, "FoxHunterLinearFinish", "HQ / Legacy", [6864, 6880], [420, 280],
        "LATENT", [], collapsed=True, mode=nodes[135]["mode"])
    add(640, "RandomNoise", "HQ · Upscale seed", [7404, 5150],
        [294, 96], "NOISE", [444, "fixed"], collapsed=True)
    connect(640, "noise_seed", 103, widget=True)
    for name, src in (("profile", 637), ("legacy", 135), ("baseline", 600),
                      ("model", 553), ("positive", 638), ("vae", 171), ("noise", 640)):
        connect(639, name, src)
    replace_input(621, "samples", 639)
    replace_input(612, "on_true", 639)
    nodes[612]["inputs"][0]["type"] = "LATENT"  # specialize easy ifElse's wildcard
    nodes[189].update(type="FoxHunterLinearDecode", properties={"Node name for S&R": "FoxHunterLinearDecode"})
    connect(189, "vae", 171)
    # Match the reference run; retain the user's LoRA picker and weights.
    loader = nodes[554]
    state = loader["widgets_values"][0]
    state["loras"][0]["on"] = False
    loader["widgets_values_named"]["loras_ui"] = state
    loader["properties"]["loraLoaderState"] = json.dumps(state, separators=(",", ":"))
    nodes[597]["properties"]["slidersState"]["sliders"][3].update(step=.05, value=.65)
    nodes[22]["widgets_values"][3] = .65
    nodes[22]["widgets_values_named"]["megapixels"] = .65
    workflow["revision"] += 1
    return workflow


def add_generation_attention(workflow):
    """Split preview attention from the shared LoRA / finishing model in 00."""
    nodes = {n["id"]: n for n in workflow["nodes"]}
    links = {e[0]: e for e in workflow["links"]}
    if max(nodes) != 640 or max(links) != 82453:
        raise ValueError("Expected the 00 HQ template")

    kind = "FoxHunterSeedAttention"
    selector = dict(id=641, type=kind, title="生成用Sparse · 00 本生成 / 一括  (OFF = 旧設定)",
                    pos=[4260, 4740], size=[552, 138], order=len(nodes), flags={}, mode=0,
                    properties={"Node name for S&R": kind},
                    inputs=[dict(name="model", type="MODEL", link=82454),
                            dict(name="legacy", type="MODEL", link=82455)],
                    outputs=[dict(name="MODEL", type="MODEL", links=[])],
                    widgets_values=["OFF", 1.35], widgets_values_named={"method": "OFF", "beta": 1.35},
                    color="#16433b", bgcolor="#18332f")
    workflow["nodes"].append(selector)
    nodes[641] = selector

    def move(link, old, new):
        assert links[link][1:3] == [old, 0]
        nodes[old]["outputs"][0]["links"].remove(link)
        links[link][1] = new
        nodes[new]["outputs"][0]["links"].append(link)

    # Feed the unpatched model to the shared switch. Keep the original
    # BlockSparseAttention as a lazy alternative for just the three previews.
    move(63455, 402, 554)
    move(63860, 554, 106)
    for lid in (63863, 63864, 63866):
        move(lid, 106, 641)
    for slot, source in enumerate((106, 402)):
        lid = 82454 + slot
        workflow["links"].append([lid, source, 0, 641, slot, "MODEL"])
        nodes[source]["outputs"][0]["links"].append(lid)
    nodes[402]["title"] = "旧Sparse · 生成用Sparse が OFF のときのみ"
    workflow.update(last_node_id=641, last_link_id=82455, revision=workflow["revision"] + 1)
    return workflow


def add_mosaic(workflow):
    """Filter only finished RGB output, leaving generation and 01 handoff clean."""
    nodes = {n["id"]: n for n in workflow["nodes"]}
    links = {e[0]: e for e in workflow["links"]}
    if max(nodes) != 641 or max(links) != 82455:
        raise ValueError("Expected the 00 generation attention template")

    def add(key, kind, title, pos, size, outputs, *, mode=0, collapsed=False):
        node = dict(id=key, type=kind, title=title, pos=pos, size=size, order=len(nodes),
                    flags={"collapsed": collapsed}, mode=mode, properties={"Node name for S&R": kind},
                    inputs=[], outputs=[dict(name=name, type=typ, links=[]) for name, typ in outputs],
                    widgets_values=[])
        nodes[key] = node
        workflow["nodes"].append(node)
        workflow["last_node_id"] = key
        return node

    def connect(key, name, src, slot=0):
        output = nodes[src]["outputs"][slot]
        ports = nodes[key]["inputs"]
        workflow["last_link_id"] += 1
        lid = workflow["last_link_id"]
        workflow["links"].append([lid, src, slot, key, len(ports), output["type"]])
        output["links"].append(lid)
        ports.append(dict(name=name, type=output["type"], link=lid))

    settings = add(642, "FoxHunterMosaicSettings", "自動モザイク · 00 プレビュー / 完成版 / 一括",
                   [4908, 4668], [504, 254], [("mosaic", "FOX_MOSAIC")])
    settings.update(widgets_values=list(MOSAIC_DEFAULTS.values()), widgets_values_named=MOSAIC_DEFAULTS.copy(),
                    color="#16433b", bgcolor="#18332f")
    # Keep the final filter outside the upscale group (Single Pass uses it
    # too). Other filters belong to the groups that bypass their own savers.
    for key, src, sinks, label, pos in (
        (643, 633, (34,), "完成版", [8016, 5244]),
        (644, 634, (18,), "Preview 1", [4284, 6612]),
        (645, 635, (134,), "Preview 2", [5136, 6612]),
        (646, 636, (144,), "Preview 3", [5988, 6612]),
        # The optional stills have a different source selector. Track once
        # across its frames, not independently on the two extracted frames.
        (647, 611, (602, 603), "静止画", [7332, 7116]),
    ):
        node = add(key, "FoxHunterMosaic", "モザイク · " + label, pos, [300, 134],
                   [("images", "IMAGE"), ("report", "STRING")], mode=nodes[src]["mode"], collapsed=key != 643)
        connect(key, "images", src)
        connect(key, "mosaic", 642)
        connect(key, "loop", 630)
        node["inputs"][-1]["widget"] = {"name": "loop"}
        node.update(widgets_values=[False], widgets_values_named={"loop": False})
        for sink in sinks:
            lid = nodes[sink]["inputs"][0]["link"]
            assert links[lid][1:] == [src, 0, sink, 0, "IMAGE"]
            nodes[src]["outputs"][0]["links"].remove(lid)
            links[lid][1] = key
            node["outputs"][0]["links"].append(lid)
    add(649, "PreviewAny", "完成版 · モザイク検出結果 / 保存後に目視確認",
        [8016, 5448], [552, 310], [("STRING", "STRING")])
    connect(649, "source", 643, 1)
    workflow["revision"] += 1
    return workflow


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    workflow = import_workflow(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(workflow, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
