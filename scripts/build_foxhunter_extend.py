"""Build FoxHunter continuation with an optional, source-matched LBH pass."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from foxhunter_checkpoints import CHECKPOINTS, DEFAULT_MODEL
from prepare_foxhunter_workflow import MOSAIC_DEFAULTS, MYSTIC

ROOT = Path(__file__).resolve().parents[1]
FILENAME = "01_FoxHunter_Extend_AB.json"
PROMPT = """For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.

integrated_multimodal_description:
[Shot 1] One uninterrupted shot. Continue the existing movement and camera direction without restarting the action. The same character glances toward the viewer and relaxes into a small smile. Keep the same face, hair, outfit, lighting and rendering style.

overall_soundscape:
Quiet continuous ambience and subtle clothing movement. No speech.

non_diegetic_music:
N/A"""


def graph_tools():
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

    return nodes, links, groups, column, add, wire


def add_mosaic_settings(add, key, title, mode="OFF"):
    values = dict(MOSAIC_DEFAULTS, mode=mode)
    node = add(key, "FoxHunterMosaicSettings", title, 262, list(values.values()), ["mosaic:FOX_MOSAIC"])
    node.update(widgets_values_named=values, color="#16433b", bgcolor="#18332f")


def build(model=DEFAULT_MODEL):
    preset = CHECKPOINTS[model]
    nodes, links, groups, column, add, wire = graph_tools()

    def calc(key, title, expr, *args):
        ports = ["values." + c for c in "abcdef"[:len(args)]]
        add(key, "ComfyMathExpression", title, 146, [expr], ["FLOAT", "INT", "BOOL:BOOLEAN"],
            [name + ":FLOAT,INT,BOOLEAN" for name in ports])
        for name, source in zip(ports, args):
            wire(source, key, name)

    column("01   /   前の動画（長尺対応）", 540, "#287962")
    add(1, "LoadVideo", "① 前の MP4  ·  20秒以上もここに入れる", 800, [], ["VIDEO"])
    add(63, "FoxHunterLinearProfile", "HQ  /  自動RefMod・仕上げ上限・分割3D", 184,
        [True, 1., 2.6, True], ["profile:FOX_LINEAR"])
    add(15, "FoxHunterVideoTail", "② 引継ぎ  /  AUTO＝前回の1段目に合わせる", 308,
        [22, 0.65, "MASK_39", "MP4", "AUTO", "Load Video"],
        ["source:FOX_SOURCE", "guide:IMAGE", "guide_audio:AUDIO", "overlap:INT"], ["video:VIDEO"])
    wire(1, 15, "video")
    add(54, "FoxHunterExtendPlan", "③ AI拡大 ON / OFF  ·  このmax_mpはLegacy専用", 195, [True, 1.6],
        ["width:INT", "height:INT", "run_refine:BOOLEAN"], ["source:FOX_SOURCE", "guide:IMAGE", "profile:FOX_LINEAR"])
    wire(63, 54, "profile")
    wire(15, 54, "source")
    wire((15, 1), 54, "guide")
    add(55, "FoxHunterUpscaleChoice", "Legacy専用  ·  シャープさは2Dのみ", 118,
        ["LBH 2D", 1], ["FOX_UPSCALE"])
    add_mosaic_settings(add, 68, "自動モザイク  ·  連結後の全編 / 既定 OFF")
    add(2, "MarkdownNote", "長尺の使い方", 675, [
        "### 動画は左上の Load Video だけに入れます。\n"
        "HQ：上のmax_mpまで分割3D＋2step・音声固定。元絵を④に入れると自動RefMod。"
        "Legacy：③のmax_mpと07の従来設定。LoRAは⑤で調整。\n\n"
        "MASK_39＝末尾39枚固定。handoff は MP4 または同じ動画の保存データ。\n"
        "GUIDE＝従来方式（MP4）。frames は GUIDE のみ有効（1 / 5 / 22 / 39 / 56）。\n"
        "size_mode=AUTO：00 / 01のMP4から1段目の寸法を復元。情報なし・上限超え・MP指定なら従来計算。\n\n"
        "megapixels＝1段目の上限、max_mp＝2段目の目安。完成動画は元の縦横サイズ・24 fps。\n\n"
        "③ ON：元動画のサイズまで続きだけを拡大。1段目が同じサイズなら自動省略。\n"
        "OFF：従来の1パス。OOMならmax_mpか追加秒数を下げます。\n\n"
        "重複分は自動除去、音は20msクロスフェード。モザイク OFF のときは次回も完成MP4を①に入れます。\n\n"
        "**モザイク ON**：全編を連結後に処理。検出漏れがないか完成版を確認してください。"
        "再延長は①を残して更新し、② private_source で右端のレポートにある加工前の原版を選択。"
        "原版は出力フォルダの隣の .foxhunter-private に残ります。共有に注意してください。"
        "別の動画に戻すときは Load Video を選択。\n\n"
        "右端 08 の seam_mode で継ぎ目補正を切り替えます（既定 AUTO）。"
        "check_join ONなら完成版と短い接続プレビューを表示します。"])
    column("02   /   元絵・声質参照（任意）と尺", 680, "#287962")
    add(3, "MiniMaxH3MediaLoader", "④ 元絵 1枚 / 声質参照 WAV・MP3  ·  動画は①へ", 720,
        ["[]", None, None, ""], ["references:H3_REFS"])
    add(8, "MarkdownNote", "④の使い方  ·  画像だけ / 声だけ / 両方 / 空でもOK", 350, [
        "### 元絵の比較：A 画像 OFF ／ B 元絵1枚 ON\n"
        "本文の `<Picture 1>` は動画の自動ガイド、`<Picture 2>` が④の元絵。"
        "元絵は開始位置を上書きしません。比較時は他の条件を固定。\n\n"
        "### 声質参照：00で使った声の見本を④に追加して ON\n"
        "有効な音声順に `<Audio 1>` ～ `<Audio 3>`。画像なしでも1から。"
        "前の動画の音は①から引き継ぎます。見本をそのまま再生する機能ではありません。\n\n"
        "**セリフ例**：右の [Shot 1] 内に追記し、overall_soundscape の `No speech.` を削除。\n\n"
        "`She (S1) speaks in the voice of <Audio 1>. <d>[Japanese] おかえり。</d>`\n\n"
        "声を参照しないときは音声を OFF にし、本文から音声タグも外します。"])
    add(4, "INTConstant", "追加したい秒数の目安  ·  4〜12秒", 82, [5], ["value:INT"])
    add(5, "RandomNoise", "比較用 Seed  ·  fixed のまま", 108, [42, "fixed"], ["NOISE"])

    column("03   /   続きの演出  ·  I2VA", 756, "#287962")
    editor = add(6, "H3PromptIDE", "次の動きを入力  ·  冒頭の位置指定は残す", 690,
                 [PROMPT], ["text:STRING"], ["references:H3_PROMPT_REFERENCES"])
    editor["properties"].update(h3_prompt_ide_mode="i2va", h3_prompt_ide_font_size=16,
                                h3_prompt_ide_rich_text=True, h3_prompt_ide_references_open=False)
    add(12, "ImageFromBatch", "ガイド最終画", 110, [-1, 1], ["IMAGE"], ["image:IMAGE"])
    wire((15, 1), 12, "image")
    add(9, "FoxHunterGuidePreview", "ガイド最終画  ·  モザイク使用時は非表示", 480, [],
        inputs=["images:IMAGE", "mosaic:FOX_MOSAIC"])
    wire(12, 9, "images")
    wire(68, 9, "mosaic")

    column("04   /   参照素材と生成サイズ", 422, "#405876")
    add(10, "MiniMaxH3ReferenceSplitter", "元絵と声の見本を取り出す", 450, [],
        [f"{name}_{i}:{typ}" for name, count, typ in
         [("picture", 9, "IMAGE"), ("video", 3, "IMAGE"), ("video_audio", 3, "AUDIO"),
          ("audio", 3, "AUDIO")] for i in range(1, count+1)], ["references:H3_REFS"])
    wire(3, 10, "references")
    add(11, "GetImageSize", "ガイドと同じ解像度で生成", 116, [], ["width:INT", "height:INT", "batch_size:INT"],
        ["image:IMAGE"])
    wire((15, 1), 11, "image")
    calc(26, "生成枚数（重複込み）", "5 + 17 * round((24 * min(12,max(4,a)) + b - 5) / 17)", 4, (15, 3))
    add(16, "ImageFromBatch", "Picture 1  ·  ガイド先頭", 115, [0, 1], ["IMAGE"], ["image:IMAGE"])
    wire((15, 1), 16, "image")
    # Only standalone audio, never video_audio_N or the previous clip's guide.
    # Both consumers skip empty slots. Pictures and audios have independent ordinals.
    voices = [(slot, f"audios.<Audio {i}>", f"ref_audios.ref_audio_{i-1}")
              for i, slot in enumerate((15, 16, 17), 1)]
    add(17, "H3PromptReferenceInputs", "IDE と生成側で画像・音声の順を統一", 220, [],
        ["references:H3_PROMPT_REFERENCES"], ["pictures.<Picture 1>:IMAGE", "pictures.<Picture 2>:IMAGE",
                                              *[name + ":AUDIO" for _, name, _ in voices]])
    wire(16, 17, "pictures.<Picture 1>")
    wire(10, 17, "pictures.<Picture 2>")
    wire(17, 6, "references")

    column("05   /   FoxHunter  ·  モデル", 482, "#405876")
    add(18, "UNETLoader", preset.title, 110, [preset.filename, "default"], ["MODEL"])
    add(19, "LoraLoaderModelOnly", "⑤ Mystic V5  ·  0でOFF / 以前は0.5", 120, [MYSTIC, 0.0],
        ["MODEL"], ["model:MODEL"])
    wire(18, 19, "model")
    add(20, "MiniMaxH3SigmaShift", "Shift  ·  映像 / 音声", 120, [12, preset.audio_shift], ["MODEL"], ["model:MODEL"])
    wire(19, 20, "model")
    add(67, "FoxHunterGenerationAttention", "生成用Sparse  ·  本生成のみ / 仕上げは対象外", 130,
        ["OFF", 1.35], ["MODEL"], ["model:MODEL"])
    wire(20, 67, "model")
    add(21, "CLIPLoader", "Qwen3-VL", 136,
        ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "minimax", "default"], ["CLIP"])
    add(22, "VAELoader", "Video VAE", 92, ["minimax_h3_video_vae_int8_convrot.safetensors"], ["VAE"])
    add(23, "VAELoader", "Audio VAE", 92, ["minimax_h3_audio_vae_fp32.safetensors"], ["VAE"])
    column("06   /   続きの生成  ·  1段目", 422, "#674e82")
    add(36, "MiniMaxH3ReferenceToVideo", "ガイド先頭 ＋ 任意の元絵・声質参照", 480,
        ["", 512, 896, 124, "match"], ["positive:CONDITIONING", "LATENT"],
        ["clip:CLIP", "vae:VAE", "audio_vae:VAE", "ref_images.ref_image_0:IMAGE",
         "ref_images.ref_image_1:IMAGE", *[name + ":AUDIO" for _, _, name in voices],
         "@prompt:STRING", "@width:INT", "@height:INT", "@length:INT"])
    for slot, ide_name, model_name in voices:
        wire((10, slot), 17, ide_name)
        wire((10, slot), 36, model_name)
    for source, name in [(21, "clip"), (22, "vae"), (23, "audio_vae"), (16, "ref_images.ref_image_0"),
                         (10, "ref_images.ref_image_1"), (6, "prompt"), (11, "width"),
                         ((11, 1), "height"), ((26, 1), "length")]:
        wire(source, 36, name)
    add(64, "FoxHunterLinearReference", "HQ  ·  ④の元絵のみ自動RefMod", 120, ["Picture 2"],
        ["CONDITIONING"], ["positive:CONDITIONING", "profile:FOX_LINEAR"])
    wire(36, 64, "positive")
    wire(63, 64, "profile")
    add(37, "FoxHunterMotionContext", "末尾を生成中に固定  /  従来ガイド", 222, [],
        ["positive:CONDITIONING", "LATENT"], ["positive:CONDITIONING", "latent:LATENT", "vae:VAE",
                                    "audio_vae:VAE", "image:IMAGE", "source:FOX_SOURCE", "audio:AUDIO"])
    wire(15, 37, "source")
    for source, name in [(64, "positive"), ((36, 1), "latent"), (22, "vae"),
                         (23, "audio_vae"), ((15, 1), "image"), ((15, 2), "audio")]:
        wire(source, 37, name)
    add(38, "BasicGuider", "Guidance", 100, [], ["GUIDER"], ["model:MODEL", "conditioning:CONDITIONING"])
    wire(67, 38, "model")
    wire(37, 38, "conditioning")
    add(39, "KSamplerSelect", "Sampler", 90, ["euler"], ["SAMPLER"])
    add(40, "BasicScheduler", "Schedule", 146, ["simple", preset.steps, 1.0], ["SIGMAS"], ["model:MODEL"])
    wire(67, 40, "model")
    add(41, "SamplerCustomAdvanced", "続きだけを生成", 176, [], ["output:LATENT", "denoised_output:LATENT"],
        ["noise:NOISE", "guider:GUIDER", "sampler:SAMPLER", "sigmas:SIGMAS", "latent_image:LATENT"])
    for source, name in [(5, "noise"), (38, "guider"), (39, "sampler"), (40, "sigmas"), ((37, 1), "latent_image")]:
        wire(source, 41, name)

    column("07   /   Legacy専用  ·  従来のAI拡大", 474, "#72522c")
    add(56, "FoxHunterUpscale", "LBH  ·  元動画サイズに合わせる", 162, [1280, 960],
        ["LATENT"], ["model:FOX_UPSCALE", "samples:LATENT", "@width:INT", "@height:INT"])
    for source, name in [(55, "model"), (41, "samples"), (54, "width"), ((54, 1), "height")]:
        wire(source, 56, name)
    add(57, "FoxHunterRefineContext", "元動画の末尾を2段目の解像度で再設定", 205, [],
        ["positive:CONDITIONING", "LATENT"], ["positive:CONDITIONING", "latent:LATENT", "vae:VAE",
                                               "audio_vae:VAE", "source:FOX_SOURCE", "audio:AUDIO"])
    # Use the original conditioning. Node 37 has a low-res keyframe.
    for source, name in [(36, "positive"), (56, "latent"), (22, "vae"), (23, "audio_vae"),
                         (15, "source"), ((15, 2), "audio")]:
        wire(source, 57, name)
    add(58, "BasicGuider", "2段目  ·  Guidance", 98, [], ["GUIDER"], ["model:MODEL", "conditioning:CONDITIONING"])
    wire(20, 58, "model")
    wire(57, 58, "conditioning")
    add(59, "KSamplerSelect", "2段目  ·  Euler", 95, ["euler"], ["SAMPLER"])
    add(60, "FoxHunterRefineSigmas", "開始σ  ·  ノイズが多い場合は0.25", 140,
        [4, 0.35], ["SIGMAS"], ["model:MODEL"])
    wire(20, 60, "model")
    add(61, "SamplerCustomAdvanced", "2段目  ·  映像＋音声", 176, [],
        ["output:LATENT", "denoised_output:LATENT"],
        ["noise:NOISE", "guider:GUIDER", "sampler:SAMPLER", "sigmas:SIGMAS", "latent_image:LATENT"])
    for source, name in [(5, "noise"), (58, "guider"), (59, "sampler"), (60, "sigmas"), ((57, 1), "latent_image")]:
        wire(source, 61, name)
    column("07b   /   HQ  ·  続きの仕上げ", 474, "#287962")
    add(65, "FoxHunterLinearFinish", "HQ  ·  分割3D / 2step σ0.25 / 音声維持", 265, [],
        ["LATENT"], ["profile:FOX_LINEAR", "legacy:LATENT", "baseline:LATENT", "model:MODEL",
                     "positive:CONDITIONING", "vae:VAE", "noise:NOISE", "source:FOX_SOURCE",
                     "width:INT", "height:INT"])
    for src, name in [(63, "profile"), (61, "legacy"), (41, "baseline"), (20, "model"),
                      (64, "positive"), (22, "vae"), (5, "noise"), (15, "source"),
                      (54, "width"), ((54, 1), "height")]:
        wire(src, 65, name)
    add(62, "FoxHunterExtendSelect", "③ OFF・拡大不要時は2段目をスキップ", 132, [],
        ["LATENT"], ["run_refine:BOOLEAN", "baseline:LATENT", "refined:LATENT"])
    wire((54, 2), 62, "run_refine")
    wire(41, 62, "baseline")
    wire(65, 62, "refined")
    for key, kind, typ, vae in [(42, "FoxHunterLinearDecode", "IMAGE", 22), (43, "VAEDecodeAudio", "AUDIO", 23)]:
        add(key, kind, typ + " Decode", 91, [], [typ], ["samples:LATENT", "vae:VAE"])
        wire(62, key, "samples")
        wire(vae, key, "vae")
    column("08   /   継ぎ目補正と完成動画", 540, "#287962")
    add(53, "MarkdownNote", "継ぎ目の設定  ·  CPU処理", 474, [
        "### seam_mode\n"
        "**AUTO**：重複区間を比較。必要に応じて接続位置・位置ずれ・色を補正。\n\n"
        "**STRONG**：大きく跳ねる場合は境界の1枚の補間も試す。\n\n"
        "**OFF**：元動画を最後まで使用。位置・色・音切れ補正を停止。\n\n"
        "**color_match ON**：暗部・中間調・明部を比較し、効果がある場合のみ階調補正。OFFは旧1枚補正。\n\n"
        "**color_reference**：FIRST＝初回＋直前（推奨）。LOCAL＝直前だけ。PULSE＝旧8/12枚補正。"
        "初回基準は連結済みMP4から自動取得。違う構図では初回の色を強制しません。\n\n"
        "**check_join**：切替直後・8枚後・24枚後を領域別に検査。— は追跡や判定が困難な箇所です。\n\n"
        "**repair_audio**：境界の短い無音だけを周辺の静かな音で補います。\n\n"
        "映像の一致度が低い場合は補正を見送ります。尺はどのモードでも同じ。"])
    add(52, "FoxHunterAppendVideo", "完成MP4 ＋ 継ぎ目プレビュー  ·  24 fps", 1072,
        ["AUTO", True, True, True, True, "FIRST"], ["report:STRING"],
        inputs=["source:FOX_SOURCE", "images:IMAGE", "audio:AUDIO", "samples:LATENT", "mosaic:FOX_MOSAIC"])
    wire(68, 52, "mosaic")
    wire(62, 52, "samples")
    wire(15, 52, "source")
    wire(42, 52, "images")
    wire(43, 52, "audio")
    add(66, "PreviewAny", "接続検査  ·  モザイク結果と再延長用の原版", 756, [], ["STRING"], ["source:STRING"])
    wire(52, 66, "source")
    return dict(id="a89dc574-7278-49cf-8803-93f4c44528d3", revision=11, version=0.4,
                nodes=list(nodes.values()), links=links, groups=groups, config={},
                last_node_id=max(nodes), last_link_id=len(links), extra={"ds": {"scale": 0.76, "offset": [35, 45]}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=CHECKPOINTS)
    args = parser.parse_args()
    target = args.output_dir / FILENAME
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(build(args.model), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(target)
