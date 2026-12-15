"""Build 03 from the same variant selection as the model manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_foxhunter_extend import graph_tools
from foxhunter_profiles import AUDIO, CLIP, DMAD, FL, REF, TAE, VAE, anime_variants

FILES = {"i2v": "03A_FoxHunter_Anime_Studio_I2V.json", "r2v": "03B_FoxHunter_Anime_Studio_R2V.json"}
PROMPT = """integrated_multimodal_description:
[Shot 1] The target video is 2D colored anime. One continuous shot. {subject} A gust lifts the loose hair first. The character braces against the wind, turns sharply toward the viewer and holds that pose as the hair settles. Clear silhouettes, consistent line weight and flat shadow shapes. A subtle camera push follows the turn.

overall_soundscape:
A brief gust and a soft rustle of fabric, then quiet air. No dialogue.

non_diegetic_music:
N/A"""


def build(variant):
    if variant not in FILES:
        raise ValueError(variant)
    first = variant == "i2v"
    nodes, links, groups, column, add, wire = graph_tools()

    def put(key, kind, title, height, values, outputs, ports=None):
        inputs = []
        for name, source in (ports or {}).items():
            origin, slot = source if isinstance(source, tuple) else (source, 0)
            inputs.append(name + ":" + nodes[origin]["outputs"][slot]["type"])
        add(key, kind, title, height, values, outputs.split(), inputs)
        for name, source in (ports or {}).items():
            wire(source, key, name.lstrip("@"))

    def condition(key, frame, vae, prompt, length):
        put(key, "MiniMaxH3ImageToVideo", "先頭フレーム固定", 315, ["", 512, 896, 124],
            "positive:CONDITIONING LATENT",
            {"clip": 2, "vae": vae, "@prompt": prompt, "@width": 46, "@height": (46, 1),
             "@length": length, "first_frame": frame})

    def sample(key, title, noise, guider, schedule, latent):
        put(key, "SamplerCustomAdvanced", title, 180, [], "output:LATENT denoised_output:LATENT",
            {"noise": noise, "guider": guider, "sampler": 11, "sigmas": schedule, "latent_image": latent})

    def save(key, label, source):
        put(key, "VHS_VideoCombine", label + "  ·  24 fps", 1360,
            dict(frame_rate=24, loop_count=0, filename_prefix=f"FoxHunter/Anime/{variant}_{label}",
                 format="video/h264-mp4", pix_fmt="yuv420p", crf=14, save_metadata=True,
                 trim_to_audio=False, pingpong=False, save_output=True,
                 videopreview=dict(hidden=False, paused=False, params={})),
            "Filenames:VHS_FILENAMES", {"images": source, "audio": 29})

    column("03A   /   I2V  ·  開始画" if first else "03B   /   R2V  ·  人物参照", 550, "#257778")
    put(45, "LoadImage", "最初の1枚" if first else "参照画像（構図は自由）", 490,
        ["", "image"], "IMAGE MASK")
    subject = ("Keep the character and scene from the opening frame." if first else
               "The character from <Picture 1> stands on a windswept hill in a medium close shot.")
    put(38, "PrimitiveStringMultiline", "映像・環境音・音楽", 360,
        [PROMPT.format(subject=subject)], "STRING")
    put(46, "FoxHunterAnimeCanvas", "元絵の比率  ·  MP / 秒（目安）", 150, [0.5, 5],
        "width:INT height:INT length:INT", {"image": 45})
    put(10, "RandomNoise", "Seed  ·  比較時は fixed", 112, [101, "fixed"], "NOISE")

    column("02   /   公式モデル", 445, "#3c5476")
    put(1, "UNETLoader", "非Turbo  ·  " + ("FL2VA" if first else "Ref2VA"), 124,
        [FL if first else REF, "default"], "MODEL")
    put(2, "CLIPLoader", "Qwen3-VL", 145, [CLIP, "minimax", "default"], "CLIP")
    put(3, "VAELoader", "映像  ·  FP16", 96, [VAE], "VAE")
    put(5, "VAELoader", "音声  ·  FP32", 96, [AUDIO], "VAE")
    put(7, "MiniMaxH3SigmaShift", "Shift  ·  映像 / 音声", 130, [12, 3], "MODEL", {"model": 1})

    column("03   /   原画生成", 415, "#6d5683")
    if first:
        condition(8, 45, 3, 38, (46, 2))
    else:
        put(8, "MiniMaxH3ReferenceToVideo", "人物参照  ·  Picture 1", 400, ["", 512, 896, 124, "match"],
            "positive:CONDITIONING LATENT",
            {"clip": 2, "vae": 3, "audio_vae": 5, "ref_images.ref_image_0": 45, "@prompt": 38,
             "@width": 46, "@height": (46, 1), "@length": (46, 2)})
    put(9, "BasicGuider", "Guidance", 95, [], "GUIDER", {"model": 7, "conditioning": 8})
    put(11, "KSamplerSelect", "Sampler", 90, ["euler"], "SAMPLER")
    put(12, "BasicScheduler", "本生成  ·  20 steps", 145, ["simple", 20, 1.0], "SIGMAS", {"model": 7})
    sample(13, "本生成  ·  映像＋音声", 10, 9, 12, (8, 1))
    put(33, "VAEDecode", "映像", 97, [], "IMAGE", {"samples": 13, "vae": 3})
    put(29, "VAEDecodeAudio", "両方の出力に同じ音声", 97, [], "AUDIO", {"samples": 13, "vae": 5})
    source = 33
    if first:
        column("04   /   高速動作の検出", 420, "#785240")
        put(6, "FastDeropeTAELoader", "補正解析専用  ·  TAE", 98, [TAE], "VAE")
        put(14, "H3JerkOracle", "急加速を検出", 485,
            [124, 0.75, 3, True, "custom", 8, "value |d3| (default)", 0., 24, 0., 18., 6.7, "minimax-h3", 0],
            "hold_map:STRING segments:STRING window_start:INT window_len:INT profile:STRING report:STRING",
            {"samples": 13, "@length": (46, 2)})
        put(15, "VAEDecode", "動き解析", 95, [], "IMAGE", {"samples": 13, "vae": 6})
        put(34, "FastDeropeMotionGate", "補正範囲を決定", 370, [0.09, 5, 4, 3, 12, 0.03, 8, 12],
            "segment_images:IMAGE hold_map:STRING splice_map:STRING segment_start:INT report:STRING",
            {"images": 15, "oracle_hold_map": 14, "static_images": 33})
        put(35, "ImageFromBatch", "補正開始画", 140, [0, 1], "IMAGE", {"image": 33, "@batch_index": (34, 3)})

        column("05   /   補正区間の準備", 420, "#785240")
        put(16, "H3TimeSmear", "区間を時間方向に拡張", 300, [3, "", False, 24, 0., 18., 6.7],
            "images:IMAGE hold_map_used:STRING length:INT report:STRING", {"images": 34, "@hold_map": (34, 1)})
        put(17, "VAEEncode", "補正区間のみ再エンコード", 110, [], "LATENT", {"pixels": 16, "vae": 6})
        put(37, "FastDeropeFreezeMask", "静止領域を保護", 160, [0.03], "MASK",
            {"images": 16, "map": (16, 1), "segment_images": 34})
        put(18, "H3V2VInit", "補正用潜在", 425,
            [0, 0., 2, 0, False, True, "custom (use audio_strength)", 1., 0, 0],
            "LATENT", {"samples": 17, "mask": 37})
        put(44, "FastDeropeRetimePrompt", "補正区間の時間指定", 200, ["", 24], "prompt:STRING report:STRING",
            {"@prompt": 38, "seg_map": (16, 1), "segment_start": (34, 3)})
        condition(19, 35, 6, 44, (16, 2))

        column("06   /   再描画  ·  ON時のみ", 450, "#785240")
        put(20, "LoraLoaderModelOnly", "DMAD  ·  補正専用", 130, [DMAD, 0.8], "MODEL", {"model": 1})
        put(21, "MiniMaxH3SigmaShift", "補正 Shift", 130, [12, 2], "MODEL", {"model": 20})
        put(22, "FastDeropeWindowAttention", "局所 Attention", 280,
            [4, 4, 8, 24, 0., 1., True], "MODEL", {"model": 21})
        put(23, "BasicGuider", "補正 Guidance", 98, [], "GUIDER", {"model": 22, "conditioning": 19})
        put(24, "H3InjectSchedule", "補正  ·  後半4 steps", 190,
            ["simple", 8, 0.5, "custom"], "SIGMAS", {"model": 22})
        put(25, "RandomNoise", "補正 Seed", 112, [108, "fixed"], "NOISE")
        sample(26, "高速動作の再描画", 25, 23, 24, 18)
        put(27, "VAEDecode", "補正映像  ·  FP16", 95, [], "IMAGE", {"samples": 26, "vae": 3})
        put(28, "H3ExactRecover", "元の時間に戻す", 130, [""], "IMAGE", {"images": 27, "@hold_map": (16, 1)})
        put(36, "FastDeropeSegmentSplice", "補正区間を合成", 255, [6, True, 0.03, True], "IMAGE",
            {"baseline": 33, "splice_map": (34, 2), "segment": 28})
        source = 36

    column("仕上げ   /   コマ打ち・撮影", 435, "#27715b")
    if first:
        put(47, "FoxHunterDeropeSwitch", "FastDerope  ·  高速動作補正（重い）", 140, [False],
            "IMAGE", {"baseline": 33, "enhanced": source})
        source = 47
    put(30, "FoxHunterAnimeCadenceV2", "Anime Cadence V2  ·  コマ打ち", 320,
        ["auto", "sharpest", 2, 4, 1., 0, "follow"], "images:IMAGE report:STRING drawing_starts:STRING",
        {"images": source})
    put(48, "AnimeSatsueiFinish", "撮影  ·  線 / 光 / 粒子", 270,
        [0.08, 0.14, 0.85, 14., 0.012, 42], "IMAGE", {"images": 30})
    column("A   /   仕上げ前", 540, "#485675")
    save(31, "RAW", 33)
    column("B   /   仕上げ後", 540, "#27715b")
    save(32, "FINAL", 48)
    return dict(id="40286491-6f11-49e1-bec3-00adf981030" + ("a" if first else "b"),
                revision=0, version=0.4, nodes=list(nodes.values()), links=links, groups=groups, config={},
                last_node_id=max(nodes), last_link_id=len(links), extra={"ds": {"scale": 0.76, "offset": [35, 45]}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--anime")
    args = parser.parse_args()
    for variant in anime_variants(args.mode, args.anime):
        path = args.output_dir / FILES[variant]
        path.write_text(json.dumps(build(variant), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[foxhunter] installed {path.name}")
