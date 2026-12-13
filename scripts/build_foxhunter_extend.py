"""Build a portable single-pass extension graph, using only the FoxHunter image."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from prepare_foxhunter_workflow import EROS, MYSTIC

ROOT = Path(__file__).resolve().parents[1]
FILENAME = "01_FoxHunter_Extend_AB.json"
PROMPT = """For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.

integrated_multimodal_description:
[Shot 1] One uninterrupted shot. Continue the existing movement and camera direction without restarting the action. The same character glances toward the viewer and relaxes into a small smile. Keep the same face, hair, outfit, lighting and rendering style.

overall_soundscape:
Quiet continuous ambience and subtle clothing movement. No speech.

non_diegetic_music:
N/A"""


def build():
    nodes, links, groups = {}, [], []

    def column(title, width, color):
        x = groups[-1]["bounding"][0] + groups[-1]["bounding"][2] + 48 if groups else 0
        groups.append(dict(id=len(groups)+1, title=title, bounding=[x, 0, width+56, 0],
                           color=color, font_size=24, flags={}))

    def add(key, kind, title, height, values, outputs=(), inputs=()):
        box = groups[-1]["bounding"]
        y = box[3] + 64 if box[3] else 92
        box[3] = y + height + 28
        node = dict(id=key, type=kind, title=title, pos=[box[0]+28, y], size=[box[2]-56, height],
                    flags={}, order=len(nodes), mode=0, properties={"Node name for S&R": kind},
                    inputs=[], outputs=[], widgets_values=values)
        for output in outputs:
            name, _, typ = output.partition(":")
            node["outputs"].append(dict(name=name, type=typ or name, links=[]))
        for spec in inputs:
            name, _, typ = spec.partition(":")
            inp = dict(name=name.lstrip("@"), type=typ, link=None)
            if name.startswith("@"):
                inp["widget"] = {"name": name[1:]}
            node["inputs"].append(inp)
        nodes[key] = node
        return node

    def wire(source, target, name):
        origin, slot = source if isinstance(source, tuple) else (source, 0)
        out = nodes[origin]["outputs"][slot]
        index = next(i for i, port in enumerate(nodes[target]["inputs"]) if port["name"] == name)
        inp = nodes[target]["inputs"][index]
        assert out["type"] in inp["type"].split(",") and inp["link"] is None
        inp["link"] = len(links)+1
        out["links"].append(inp["link"])
        links.append([inp["link"], origin, slot, target, index, out["type"]])

    def calc(key, title, expr, *args):
        ports = ["values." + c for c in "abcdef"[:len(args)]]
        add(key, "ComfyMathExpression", title, 146, [expr], ["FLOAT", "INT", "BOOL:BOOLEAN"],
            [name + ":FLOAT,INT,BOOLEAN" for name in ports])
        for name, source in zip(ports, args):
            wire(source, key, name)

    def trim(key, title, source, start, duration):
        add(key, "TrimAudioDuration", title, 116, [0, 60], ["AUDIO"],
            ["audio:AUDIO"] + (["@start_index:FLOAT"] if start else []) + ["@duration:FLOAT"])
        wire(source, key, "audio")
        if start:
            wire(start, key, "start_index")
        wire(duration, key, "duration")

    def concat(key, title, left, right):
        add(key, "AudioConcat", title, 110, ["after"], ["AUDIO"], ["audio1:AUDIO", "audio2:AUDIO"])
        wire(left, key, "audio1")
        wire(right, key, "audio2")

    column("01   /   前の動画  ＋  任意の元絵", 620, "#287962")
    add(1, "MiniMaxH3MediaLoader", "動画は1本だけ  ·  元絵の電源で A/B 切替", 570,
        ["[]", None, None, ""], ["references:H3_REFS"])
    add(2, "MarkdownNote", "A / B   比較方法", 320, [
        "### A　動画だけ → 末尾から続ける\n"
        "前の MP4 を上に追加。画像は空または OFF。\n\n"
        "### B　動画 ＋ 元のキャラ画像\n"
        "同じ欄に元絵を1枚追加して ON。開始位置は動画のまま。"
        "本文の Picture 1 は自動抽出したガイド先頭、Picture 2 は任意の元絵。\n\n"
        "**比較時は動画・Seed・本文・引継ぎ枚数を固定。** 1回の実行で1本。"
        " 元動画は音声付きなら paired のまま。ハサミで指定した範囲だけを出力に残します。"])
    add(3, "INTConstant", "引継ぎ枚数  ·  1＝最終画のみ / 5 / 22 / 39 / 56", 82, [1], ["value:INT"])
    add(4, "INTConstant", "追加したい秒数の目安  ·  4〜12秒", 82, [5], ["value:INT"])
    add(5, "RandomNoise", "比較用 Seed  ·  fixed のまま", 108, [42, "fixed"], ["NOISE"])

    column("02   /   続きの演出  ·  I2VA", 756, "#287962")
    editor = add(6, "H3PromptIDE", "次の動きを入力  ·  冒頭の位置指定は残す", 690,
                 [PROMPT], ["text:STRING"], ["references:H3_PROMPT_REFERENCES"])
    editor["properties"].update(h3_prompt_ide_mode="i2va", h3_prompt_ide_font_size=16,
                                h3_prompt_ide_rich_text=True, h3_prompt_ide_references_open=False)
    add(7, "PrimitiveFloat", "生成解像度の上限目安（MP）·  初回 0.5", 82, [0.5], ["FLOAT"])
    add(8, "MarkdownNote", "接続について", 230, [
        "### まず 1 枚で A/B → 動きが止まる場合は 22 枚\n"
        "末尾の重複分は映像・音声とも除いてから連結。24 fps、単一パス。"
        " サイズは生成時だけ 32px 単位で調整し、接続前に入力サイズへ戻します。"
        " AIアップスケールではありません。長い動画の読み込み・連結は CPU RAM を使います。"])
    add(9, "PreviewImage", "つなぎ位置の確認  ·  元動画の最終フレーム", 480, [], [], ["images:IMAGE"])

    column("03   /   末尾の抽出", 396, "#405876")
    add(10, "MiniMaxH3ReferenceSplitter", "映像・音声・任意の元絵", 450, [],
        [f"{name}_{i}:{typ}" for name, count, typ in
         [("picture", 9, "IMAGE"), ("video", 3, "IMAGE"), ("video_audio", 3, "AUDIO"),
          ("audio", 3, "AUDIO")] for i in range(1, count+1)], ["references:H3_REFS"])
    wire(1, 10, "references")
    video, audio = (10, 9), (10, 12)
    add(11, "GetImageSize", "元動画  ·  幅 / 高さ / 枚数", 116, [],
        ["width:INT", "height:INT", "batch_size:INT"], ["image:IMAGE"])
    wire(video, 11, "image")
    add(12, "ImageFromBatch", "末尾の確認用", 110, [-1, 1], ["IMAGE"], ["image:IMAGE"])
    wire(video, 12, "image")
    wire(12, 9, "images")
    # Both guide and trim must use the same *actual* temporal grid, even on short inputs.
    calc(13, "引継ぎ枚数を H3 の格子に合わせる",
         "max(1, 5 + 17 * floor((min(a, b, 56) - 5) / 17))", 3, (11, 2))
    n = (13, 1)
    calc(14, "ガイド開始位置", "a - b", (11, 2), n)
    add(15, "ImageFromBatch", "元動画の最後の N 枚", 120, [0, 1], ["IMAGE"],
        ["image:IMAGE", "@batch_index:INT", "@length:INT"])
    wire(video, 15, "image")
    wire((14, 1), 15, "batch_index")
    wire(n, 15, "length")
    add(16, "ImageFromBatch", "Picture 1  ·  ガイド先頭", 115, [0, 1], ["IMAGE"], ["image:IMAGE"])
    wire(15, 16, "image")
    add(17, "H3PromptReferenceInputs", "IDE と生成側で画像順を統一", 145, [],
        ["references:H3_PROMPT_REFERENCES"], ["pictures.<Picture 1>:IMAGE", "pictures.<Picture 2>:IMAGE"])
    wire(16, 17, "pictures.<Picture 1>")
    wire(10, 17, "pictures.<Picture 2>")
    wire(17, 6, "references")

    column("04   /   FoxHunter  ·  モデル", 482, "#405876")
    add(18, "UNETLoader", "Eros Max  ·  beta5", 110, [EROS, "default"], ["MODEL"])
    add(19, "LoraLoaderModelOnly", "Mystic V5  ·  強度 0 で OFF", 120, [MYSTIC, 0.5],
        ["MODEL"], ["model:MODEL"])
    wire(18, 19, "model")
    add(20, "MiniMaxH3SigmaShift", "Shift  ·  映像 / 音声", 120, [12, 7], ["MODEL"], ["model:MODEL"])
    wire(19, 20, "model")
    add(21, "CLIPLoader", "Qwen3-VL", 136,
        ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "minimax", "default"], ["CLIP"])
    add(22, "VAELoader", "Video VAE", 92, ["minimax_h3_video_vae_int8_convrot.safetensors"], ["VAE"])
    add(23, "VAELoader", "Audio VAE", 92, ["minimax_h3_audio_vae_fp32.safetensors"], ["VAE"])
    for key, title, axis in [(24, "生成幅", "a"), (25, "生成高さ", "b")]:
        calc(key, title, f"max(32, round({axis} * min(1, sqrt(max(0.1,min(2,c))*1000000/(a*b))) / 32) * 32)",
             11, (11, 1), 7)
    calc(26, "生成枚数（重複込み）", "5 + 17 * round((24 * min(12,max(4,a)) + b - 5) / 17)", 4, n)

    column("05   /   音声の時間合わせ", 365, "#43566b")
    calc(27, "元動画の秒数", "a / 24", (11, 2))
    calc(28, "重複秒数", "a / 24", n)
    # Appending silence then trimming also covers silent inputs and AAC padding.
    add(29, "EmptyAudio", "音声なし・不足時の補完", 134, [5, 48000, 2],
        ["AUDIO"], ["@duration:FLOAT"])
    wire(27, 29, "duration")
    concat(30, "元音声の不足分を補う", audio, 29)
    trim(31, "元映像と等尺にする", 30, None, 27)
    calc(32, "末尾音声の開始秒", "(a-b) / 24", (11, 2), n)
    trim(33, "末尾の音声", 31, 32, 28)
    # One frame is too short for an audio guide. Do not encode a 42 ms fragment.
    calc(34, "動画ガイド時だけ音声を渡す", "a > 1", n)
    add(35, "easy ifElse", "1枚なら音声ガイドなし", 120, [False], ["*:AUDIO"],
        ["on_true:AUDIO", "on_false:AUDIO", "@boolean:BOOLEAN"])
    wire(33, 35, "on_true")
    wire((34, 2), 35, "boolean")

    column("06   /   生成  ·  1パス", 422, "#674e82")
    add(36, "MiniMaxH3ReferenceToVideo", "1＝ガイド先頭  /  2＝元絵（任意）", 390,
        ["", 512, 896, 124, "match"], ["positive:CONDITIONING", "LATENT"],
        ["clip:CLIP", "vae:VAE", "audio_vae:VAE", "ref_images.ref_image_0:IMAGE",
         "ref_images.ref_image_1:IMAGE", "@prompt:STRING", "@width:INT", "@height:INT", "@length:INT"])
    for source, name in [(21, "clip"), (22, "vae"), (23, "audio_vae"), (16, "ref_images.ref_image_0"),
                         (10, "ref_images.ref_image_1"), (6, "prompt"), ((24, 1), "width"),
                         ((25, 1), "height"), ((26, 1), "length")]:
        wire(source, 36, name)
    add(37, "MiniMaxH3AddGuide", "開始位置は必ず元動画の末尾から", 204, [0],
        ["positive:CONDITIONING"], ["positive:CONDITIONING", "latent:LATENT", "vae:VAE",
                                    "audio_vae:VAE", "image:IMAGE", "audio:AUDIO"])
    for source, name in [(36, "positive"), ((36, 1), "latent"), (22, "vae"),
                         (23, "audio_vae"), (15, "image"), (35, "audio")]:
        wire(source, 37, name)
    add(38, "BasicGuider", "Guidance", 100, [], ["GUIDER"], ["model:MODEL", "conditioning:CONDITIONING"])
    wire(20, 38, "model")
    wire(37, 38, "conditioning")
    add(39, "KSamplerSelect", "Sampler", 90, ["euler"], ["SAMPLER"])
    add(40, "BasicScheduler", "Schedule", 146, ["simple", 8, 1.0], ["SIGMAS"], ["model:MODEL"])
    wire(20, 40, "model")
    add(41, "SamplerCustomAdvanced", "続きだけを生成", 176, [], ["output:LATENT", "denoised_output:LATENT"],
        ["noise:NOISE", "guider:GUIDER", "sampler:SAMPLER", "sigmas:SIGMAS", "latent_image:LATENT"])
    for source, name in [(5, "noise"), (38, "guider"), (39, "sampler"), (40, "sigmas"), ((36, 1), "latent_image")]:
        wire(source, 41, name)

    column("07   /   重複を除去して連結", 408, "#43566b")
    for key, kind, typ, vae in [(42, "VAEDecode", "IMAGE", 22), (43, "VAEDecodeAudio", "AUDIO", 23)]:
        add(key, kind, typ + " Decode", 91, [], [typ], ["samples:LATENT", "vae:VAE"])
        wire(41, key, "samples")
        wire(vae, key, "vae")
    add(44, "ImageFromBatch", "新しい部分だけ残す", 116, [1, 4096], ["IMAGE"],
        ["image:IMAGE", "@batch_index:INT"])
    wire(42, 44, "image")
    wire(n, 44, "batch_index")
    add(45, "ImageScale", "新規区間を元の縦横サイズに合わせる", 164, ["bicubic", 512, 896, "disabled"],
        ["IMAGE"], ["image:IMAGE", "@width:INT", "@height:INT"])
    wire(44, 45, "image")
    wire(11, 45, "width")
    wire((11, 1), 45, "height")
    add(46, "ImageBatch", "元動画 ＋ 続き", 94, [], ["IMAGE"], ["image1:IMAGE", "image2:IMAGE"])
    wire(video, 46, "image1")
    wire(45, 46, "image2")
    calc(47, "追加区間の秒数", "(a - b) / 24", (26, 1), n)
    add(48, "EmptyAudio", "音声VAEの端数補完", 134, [0.1, 48000, 2], ["AUDIO"])
    concat(49, "生成音声に余白を付ける", 43, 48)
    trim(50, "音声も同じ N 枚分だけカット", 49, 28, 47)
    concat(51, "元音声 ＋ 続き", 31, 50)
    column("08   /   完成動画", 540, "#287962")
    add(52, "VHS_VideoCombine", "連結済み MP4  ·  24 fps", 1460,
        dict(frame_rate=24, loop_count=0, filename_prefix="FoxHunter/Extend",
             format="video/h264-mp4", pix_fmt="yuv420p", crf=12, save_metadata=True,
             trim_to_audio=False, pingpong=False, save_output=True,
             videopreview=dict(hidden=False, paused=False, params={})),
        ["Filenames:VHS_FILENAMES"], ["images:IMAGE", "audio:AUDIO", "meta_batch:VHS_BatchManager", "vae:VAE"])
    wire(46, 52, "images")
    wire(51, 52, "audio")
    return dict(id="a89dc574-7278-49cf-8803-93f4c44528d3", revision=0, version=0.4,
                nodes=list(nodes.values()), links=links, groups=groups, config={},
                last_node_id=max(nodes), last_link_id=len(links), extra={"ds": {"scale": 0.76, "offset": [35, 45]}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    target = parser.parse_args().output_dir / FILENAME
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(build(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(target)
