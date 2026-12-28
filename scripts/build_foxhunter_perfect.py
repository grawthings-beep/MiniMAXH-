"""Generate the 04 A/B loop graph from the selected FoxHunter profile."""
import argparse
import json
from pathlib import Path

from build_foxhunter_extend import graph_tools
from foxhunter_checkpoints import CHECKPOINTS, DEFAULT_MODEL
from foxhunter_profiles import AUDIO, CLIP
from prepare_foxhunter_workflow import MYSTIC

FILENAME = "04_FoxHunter_Perfect_Loop.json"
PROMPT = """integrated_multimodal_description:
Locked camera. The character from <Picture 1> is already swaying gently from side to side in a steady repeating rhythm. Shoulders lead each change of direction and the hair follows a beat later. Keep the face, clothing, light and framing consistent throughout.

overall_soundscape:
Continuous soft room tone with light fabric rustles in time with the movement. No speech.

non_diegetic_music:
N/A"""


def build(model=DEFAULT_MODEL):
    preset = CHECKPOINTS[model]
    nodes, links, groups, column, add, wire = graph_tools()

    def connect(target, **sources):
        for name, src in sources.items():
            wire(src, target, name)

    column("01   /   画像 1枚 ＋ 方式", 490, "#237561")
    add(3, "FoxHunterLoopMethod", "① 切り替え  ·  選んだ側だけを生成", 90,
        ["A - AV Bridge"], ["FOX_METHOD"])
    add(1, "LoadImage", "② 共通の参照画像", 550, [], ["IMAGE", "MASK"])
    add(4, "RandomNoise", "③ Seed  ·  比較中は fixed", 110, [42, "fixed"], ["NOISE"])
    add(5, "MarkdownNote", "比較の手順", 270, [
        "**A** 元絵から動かし、動いている部分を音ごと使って一周を生成。\n\n"
        "**B** 元絵は外見の参照のみ。開始と終了を固定せず循環生成。\n\n"
        "まずAで実行 → ①だけBに変更して再実行。右端に完成版と2周プレビュー。"
        "一括なら「画像を一括登録」から A → B で順番に比較。\n\n"
        "5秒はA専用。軽く試すなら4.25秒・拡大OFF。"])
    column("02   /   演出と共通モデル", 568, "#237561")
    add(2, "FoxHunterLoopPlan", "④ 尺 / 生成MP / 動きと音  ·  英語全文", 435,
        ["6.375 s", 0.35, PROMPT],
        ["width:INT", "height:INT", "bridge_length:INT", "circular_length:INT", "prompt:STRING"],
        ["image:IMAGE"])
    connect(2, image=1)
    add(6, "UNETLoader", preset.title, 105, [preset.filename, "default"], ["MODEL"])
    add(7, "LoraLoaderModelOnly", "⑤ LoRA選択  ·  強度 0 でOFF", 128, [MYSTIC, 0.0], ["MODEL"], ["model:MODEL"])
    connect(7, model=6)
    add(8, "MiniMaxH3SigmaShift", "映像 / 音声 Shift", 120, [12, preset.audio_shift], ["MODEL"], ["model:MODEL"])
    connect(8, model=7)
    add(9, "CLIPLoader", "Qwen3-VL", 141, [CLIP, "minimax", "default"], ["CLIP"])
    add(10, "VAELoader", "Video VAE", 92, ["minimax_h3_video_vae_int8_convrot.safetensors"], ["VAE"])
    add(11, "VAELoader", "Audio VAE", 92, [AUDIO], ["VAE"])
    add(12, "KSamplerSelect", "共通 Sampler", 90, ["euler"], ["SAMPLER"])

    def reference(key, title, length_source=None):
        add(key, "MiniMaxH3ReferenceToVideo", title, 386,
            ["", 512, 896, 158 if length_source else 90, "match"], ["positive:CONDITIONING", "LATENT"],
            ["clip:CLIP", "vae:VAE", "audio_vae:VAE", "ref_images.ref_image_0:IMAGE",
             "@prompt:STRING", "@width:INT", "@height:INT"] + (["@length:INT"] if length_source else []))
        connect(key, clip=9, vae=10, audio_vae=11, prompt=(2, 4), width=2, height=(2, 1))
        wire(1, key, "ref_images.ref_image_0")
        if length_source:
            wire(length_source, key, "length")

    def sample(key, title, model_source, positive, latent, decode=True):
        add(key, "BasicGuider", "Guidance", 96, [], ["GUIDER"], ["model:MODEL", "conditioning:CONDITIONING"])
        connect(key, model=model_source, conditioning=positive)
        add(key+1, "BasicScheduler", "Schedule", 150, ["simple", preset.steps, 1.0], ["SIGMAS"], ["model:MODEL"])
        connect(key+1, model=model_source)
        add(key+2, "SamplerCustomAdvanced", title, 174, [], ["output:LATENT", "denoised_output:LATENT"],
            ["noise:NOISE", "guider:GUIDER", "sampler:SAMPLER", "sigmas:SIGMAS", "latent_image:LATENT"])
        connect(key+2, noise=4, guider=key, sampler=12, sigmas=key+1, latent_image=latent)
        if decode:
            for step, kind, typ, vae in [(3, "VAEDecode", "IMAGE", 10), (4, "VAEDecodeAudio", "AUDIO", 11)]:
                add(key+step, kind, typ + " Decode", 99, [], [typ], ["samples:LATENT", "vae:VAE"])
                connect(key+step, samples=key+2, vae=vae)

    column("A1   /   I2VA  ·  動きの抽出元", 420, "#886532")
    reference(13, "元絵の参照  ·  90フレーム")
    add(14, "MiniMaxH3AddGuide", "先頭だけ元絵を指定", 190, [0], ["positive:CONDITIONING"],
        ["positive:CONDITIONING", "latent:LATENT", "vae:VAE", "audio_vae:VAE", "image:IMAGE", "audio:AUDIO"])
    connect(14, positive=13, latent=(13, 1), vae=10, image=1)
    sample(15, "A1  ·  動き出すまでを含めて生成", 8, 14, (13, 1))

    column("A2   /   AV Bridge  ·  動きでつなぐ", 436, "#886532")
    add(20, "FoxHunterAVBridge", "静止区間を避けて映像と音を両端に配置", 186, [192],
        ["LATENT", "core_images:IMAGE", "core_audio:AUDIO"],
        ["images:IMAGE", "audio:AUDIO", "vae:VAE", "audio_vae:VAE", "@length:INT"])
    connect(20, images=18, audio=19, vae=10, audio_vae=11, length=(2, 2))
    # Reference only. Do NOT reapply the start still to the masked bridge.
    sample(21, "A2  ·  戻りの動きを生成", 8, 13, 20)
    add(26, "FoxHunterBridgeFinish", "重複区間を除去  ·  音声付き1周", 154, [], ["IMAGE", "AUDIO"],
        ["images:IMAGE", "audio:AUDIO", "core_images:IMAGE", "core_audio:AUDIO"])
    connect(26, images=24, audio=25, core_images=(20, 1), core_audio=(20, 2))

    column("B   /   Circular Padding  ·  循環生成", 466, "#60468a")
    reference(27, "構図は自由  ·  Picture 1", (2, 3))
    add(28, "MiniMaxH3Loop", "循環パッチ  ·  音声優先は views 2", 170, [1, 2, True], ["MODEL"], ["model:MODEL"])
    connect(28, model=8)
    sample(29, "B  ·  循環サンプリング", 28, 27, (27, 1), decode=False)
    add(32, "MiniMaxH3LoopDecode", "循環デコード  ·  映像と音声", 135, [1], ["IMAGE", "AUDIO"],
        ["samples:LATENT", "vae:VAE", "audio_vae:VAE"])
    connect(32, samples=31, vae=10, audio_vae=11)
    column("06   /   共通仕上げと確認", 510, "#237561")
    add(33, "FoxHunterPerfectSelect", "①で選んだ経路のみ実行", 187, [],
        ["IMAGE", "AUDIO", "filename_prefix:STRING"],
        ["method:FOX_METHOD", "bridge_length:INT", "a_images:IMAGE", "a_audio:AUDIO", "b_images:IMAGE", "b_audio:AUDIO"])
    connect(33, method=3, bridge_length=(2, 2), a_images=26, a_audio=(26, 1), b_images=32, b_audio=(32, 1))
    add(35, "FoxHunterPerfectFinish", "⑥ 循環2倍拡大 / RIFE 48fps", 198, [True, False],
        ["IMAGE", "AUDIO", "fps:FLOAT", "check_images:IMAGE", "check_audio:AUDIO"],
        ["images:IMAGE", "audio:AUDIO", "vae:VAE"])
    connect(35, images=33, audio=(33, 1), vae=10)

    for key, slot, save, title in [(36, 3, False, "継ぎ目の確認  ·  2周（軽量・一時保存）"),
                                    (34, 0, True, "完成版  ·  音声付きMP4")]:
        if save:
            column("07   /   保存ファイル", 570, "#237561")
        add(key, "VHS_VideoCombine", title, 1450, dict(
            frame_rate=24, loop_count=0, filename_prefix="FoxHunter/04" if save else "loop_check",
            format="video/h264-mp4", pix_fmt="yuv420p", crf=14 if save else 20, save_metadata=save,
            trim_to_audio=True, pingpong=False, save_output=save, videopreview=dict(hidden=False, paused=False, params={})),
            ["Filenames:VHS_FILENAMES"], ["images:IMAGE", "audio:AUDIO", "meta_batch:VHS_BatchManager",
                                          "vae:VAE", "@frame_rate:FLOAT"] + (["@filename_prefix:STRING"] if save else []))
        connect(key, images=(35, slot), audio=(35, slot+1), frame_rate=(35, 2))
        if save:
            wire((33, 2), key, "filename_prefix")
    return dict(id="e45d6955-b8b3-4ec2-8742-6914c5966a12", revision=1, version=0.4,
                nodes=list(nodes.values()), links=links, groups=groups, config={},
                last_node_id=max(nodes), last_link_id=len(links), extra={"ds": {"scale": 0.76, "offset": [35, 45]}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=CHECKPOINTS)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    (args.output_dir / FILENAME).write_text(json.dumps(build(args.model), ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
