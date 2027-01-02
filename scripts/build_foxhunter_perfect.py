"""Generate the 04 A/B/C loop graph from the selected FoxHunter profile."""
import argparse
import json
from pathlib import Path

from build_foxhunter_extend import graph_tools
from foxhunter_checkpoints import CHECKPOINTS, DEFAULT_MODEL
from foxhunter_profiles import AUDIO, CLIP
from foxhunter_loop_loras import add_loop_loras
from prepare_foxhunter_workflow import MOSAIC_DEFAULTS

FILENAME = "04_FoxHunter_Perfect_Loop.json"
PROMPT = """integrated_multimodal_description:
Locked camera. The character from <Picture 1> is already swaying gently from side to side in a steady repeating rhythm. Shoulders lead each change of direction and the hair follows a beat later. Keep the face, clothing, light and framing consistent throughout.

overall_soundscape:
Continuous soft room tone with light fabric rustles in time with the movement. No speech.

non_diegetic_music:
N/A"""


def build(model=DEFAULT_MODEL, extra_loras="0", ready_loras=None):
    preset = CHECKPOINTS[model]
    nodes, links, groups, column, add, wire = graph_tools()

    def connect(target, **sources):
        for name, src in sources.items():
            wire(src, target, name)

    column("01   /   画像 1枚 ＋ 方式", 490, "#237561")
    add(3, "FoxHunterLoopMethod", "① 切り替え  ·  選んだ側だけを生成", 90,
        ["C - Circular Time"], ["FOX_METHOD"])
    add(1, "LoadImage", "② 共通の参照画像", 550, [], ["IMAGE", "MASK"])
    add(4, "RandomNoise", "③ Seed  ·  比較中は fixed", 110, [42, "fixed"], ["NOISE"])
    add(39, "FoxHunterLoopFinishPlan", "⑦ 仕上げ速度  ·  A / B / C 共通", 245,
        ["Standard / 標準 · 2 steps", True, 0.25],
        ["SIGMAS", "refine:BOOLEAN", "compact:BOOLEAN", "attention:FOX_FINISH_POLICY", "optimized:BOOLEAN"])
    add(50, "FoxHunterMosaicSettings", "自動モザイク · A / B / C 共通 / 一括", 254,
        list(MOSAIC_DEFAULTS.values()), ["mosaic:FOX_MOSAIC"])
    add(5, "MarkdownNote", "比較の手順", 750, [
        "**A** 元絵から動かし、動いている部分を音ごと使って一周を生成。\n\n"
        "**B** 元絵は外見の参照のみ。開始と終了を固定せず循環生成。\n\n"
        "**C** 映像・音声の時間軸を円にして生成。Bと同じく先頭は固定しない。\n\n"
        "①だけ変えて比較。右端に検査結果と完成版、左隣に2周プレビュー。"
        "⑨ plays は保存周数だけ変更（1・3・5・10周）。\n\n"
        "「画像を一括登録」なら B → C や A → B → C を順番に実行。\n\n"
        "元絵の保持は⑥RefMod。顔が変わるときは⑤LoRAをOFFにして同じSeedで比較。\n\n"
        "⑦ Fast＝2倍拡大のみ / Standard＝2ステップ（sparseスイッチは標準のみ） / Quality＝従来の4ステップ。\n\n"
        "**Quality Accelerated**＝全域CK INT8、**Quality Hybrid**＝中間2ステップのみSol。"
        "いずれも4ステップ、重要3層は通常精度。非対応時は通常処理。\n\n"
        "同じPodで③ fixedのまま⑦だけ変更。キャッシュが残っていれば同じ生成結果で比較可能。"
        "⑧ upscale OFFなら全モードで拡大・再描画なし。\n\n"
        "本生成のAttentionは右の別設定。Sol-Attn2はRTX 5090 / PRO 6000（SM120）用。非対応時は従来Sparseまたは通常。\n\n"
        "3方式共通は最長12.75秒。5秒・13.5秒はA専用、14.875秒はB/C専用（実験）。"
        "長尺は0.35MPから。画質は右端の完成版で確認。"])
    column("02   /   演出と共通モデル", 568, "#237561")
    add(2, "FoxHunterLoopPlan", "④ 尺 / 生成MP / 動きと音  ·  英語全文", 435,
        ["6.375 s", 0.50, PROMPT],
        ["width:INT", "height:INT", "bridge_length:INT", "circular_length:INT", "prompt:STRING"],
        ["image:IMAGE"])
    connect(2, image=1)
    add(6, "UNETLoader", preset.title, 105, [preset.filename, "default"], ["MODEL"])
    add_loop_loras(add, 7, model, extra_loras, ready_loras)
    connect(7, model=6)
    add(8, "MiniMaxH3SigmaShift", "映像 / 音声 Shift", 120, [12, preset.audio_shift], ["MODEL"], ["model:MODEL"])
    connect(8, model=7)
    add(40, "FoxHunterGenerationAttention", "生成用Sparse  ·  本生成のみ / 仕上げは⑦", 130,
        ["OFF", 1.35], ["MODEL"], ["model:MODEL"])
    connect(40, model=8)
    add(9, "CLIPLoader", "Qwen3-VL", 141, [CLIP, "minimax", "default"], ["CLIP"])
    add(10, "VAELoader", "Video VAE", 92, ["minimax_h3_video_vae_int8_convrot.safetensors"], ["VAE"])
    add(11, "VAELoader", "Audio VAE", 92, [AUDIO], ["VAE"])
    add(12, "KSamplerSelect", "共通 Sampler", 90, ["euler"], ["SAMPLER"])

    # Still-image conditioning is independent of the initial AV latent length.
    column("03   /   A・B・C 共通の画像参照", 455, "#237561")
    add(13, "MiniMaxH3ReferenceToVideo", "元絵の参照  ·  max推奨 / 90枚はA1用", 390,
        ["", 512, 896, 90, "max"], ["positive:CONDITIONING", "LATENT"],
        ["clip:CLIP", "vae:VAE", "audio_vae:VAE", "ref_images.ref_image_0:IMAGE",
         "@prompt:STRING", "@width:INT", "@height:INT"])
    connect(13, clip=9, vae=10, audio_vae=11, prompt=(2, 4), width=2, height=(2, 1))
    wire(1, 13, "ref_images.ref_image_0")
    add(37, "FoxHunterPerfectReference", "⑥ RefMod  ·  同じ元絵から自動作成", 136,
        [True, 1.0], ["conditioning:CONDITIONING"], ["conditioning:CONDITIONING"])
    connect(37, conditioning=13)
    add(27, "EmptyMiniMaxH3LatentAV", "B / C  ·  先頭・末尾の固定なし", 151,
        [512, 896, 158], ["LATENT"], ["@width:INT", "@height:INT", "@length:INT"])
    connect(27, width=2, height=(2, 1), length=(2, 3))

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
    add(14, "MiniMaxH3AddGuide", "先頭だけ元絵を指定", 190, [0], ["positive:CONDITIONING"],
        ["positive:CONDITIONING", "latent:LATENT", "vae:VAE", "audio_vae:VAE", "image:IMAGE", "audio:AUDIO"])
    connect(14, positive=37, latent=(13, 1), vae=10, image=1)
    sample(15, "A1  ·  動き出すまでを含めて生成", 40, 14, (13, 1))

    column("A2   /   AV Bridge  ·  動きでつなぐ", 436, "#886532")
    add(20, "FoxHunterAVBridge", "静止区間を避けて映像と音を両端に配置", 186, [192],
        ["LATENT", "core_images:IMAGE", "core_audio:AUDIO"],
        ["images:IMAGE", "audio:AUDIO", "vae:VAE", "audio_vae:VAE", "@length:INT"])
    connect(20, images=18, audio=19, vae=10, audio_vae=11, length=(2, 2))
    # Reference only. Do NOT reapply the start still to the masked bridge.
    sample(21, "A2  ·  戻りの動きを生成", 40, 37, 20)
    add(26, "FoxHunterBridgeFinish", "重複区間を除去  ·  音声付き1周", 154, [], ["IMAGE", "AUDIO"],
        ["images:IMAGE", "audio:AUDIO", "core_images:IMAGE", "core_audio:AUDIO"])
    connect(26, images=24, audio=25, core_images=(20, 1), core_audio=(20, 2))

    column("B   /   Circular Padding  ·  循環生成", 466, "#60468a")
    add(28, "MiniMaxH3Loop", "循環パッチ  ·  音声優先は views 2", 170, [1, 2, True], ["MODEL"], ["model:MODEL"])
    connect(28, model=40)
    sample(29, "B  ·  循環サンプリング", 28, 37, 27, decode=False)
    add(32, "MiniMaxH3LoopDecode", "循環デコード  ·  映像と音声", 135, [1], ["IMAGE", "AUDIO"],
        ["samples:LATENT", "vae:VAE", "audio_vae:VAE"])
    connect(32, samples=31, vae=10, audio_vae=11)
    column("C   /   Circular Time  ·  映像と音の周期化", 490, "#316495")
    # C transforms the model and the empty AV latent together. It must never
    # receive A's pinned positions/noise mask or B's padding wrapper.
    add(42, "FoxHunterTimeEncoder", "映像・音声の時間を循環  ·  ⑥の参照を維持", 105, [],
        ["MODEL", "LATENT"], ["model:MODEL", "latent:LATENT"])
    connect(42, model=40, latent=27)
    sample(43, "C  ·  Circular Time", 42, 37, (42, 1), decode=False)
    add(46, "FoxHunterTimeDecode", "C  ·  1周分を循環デコード", 122, [], ["IMAGE", "AUDIO"],
        ["samples:LATENT", "vae:VAE", "audio_vae:VAE"])
    connect(46, samples=45, vae=10, audio_vae=11)
    column("08   /   共通仕上げと確認", 510, "#237561")
    add(33, "FoxHunterPerfectSelect", "①で選んだ経路のみ実行", 235, [],
        ["IMAGE", "AUDIO", "filename_prefix:STRING"],
        ["method:FOX_METHOD", "bridge_length:INT", "a_images:IMAGE", "a_audio:AUDIO",
         "b_images:IMAGE", "b_audio:AUDIO", "c_images:IMAGE", "c_audio:AUDIO"])
    connect(33, method=3, bridge_length=(2, 2), a_images=26, a_audio=(26, 1),
            b_images=32, b_audio=(32, 1), c_images=46, c_audio=(46, 1))
    add(41, "FoxHunterFinishAttention", "仕上げ用Attention  ·  ⑦に連動", 112,
        [], ["MODEL"], ["model:MODEL", "policy:FOX_FINISH_POLICY"])
    connect(41, model=8, policy=(39, 3))
    add(38, "BasicGuider", "仕上げ用  ·  元絵を参照 / 先頭固定なし", 100, [],
        ["GUIDER"], ["model:MODEL", "conditioning:CONDITIONING"])
    connect(38, model=41, conditioning=37)
    add(35, "FoxHunterPerfectFinish", "⑧ 循環×2 / RIFE  ·  仕上げは⑦に連動", 405, [True, False, True, True, False],
        ["IMAGE", "AUDIO", "fps:FLOAT", "check_images:IMAGE", "check_audio:AUDIO"],
        ["images:IMAGE", "audio:AUDIO", "vae:VAE", "audio_vae:VAE", "noise:NOISE",
         "guider:GUIDER", "sampler:SAMPLER", "sigmas:SIGMAS", "@refine:BOOLEAN", "@compact:BOOLEAN", "@optimized:BOOLEAN"])
    connect(35, images=33, audio=(33, 1), vae=10, audio_vae=11, noise=4, guider=38, sampler=12,
            sigmas=39, refine=(39, 1), compact=(39, 2), optimized=(39, 4))

    # One pass over the final cycle, including RIFE frames. Never send the
    # finish node's unfiltered check_images to either video encoder.
    add(51, "FoxHunterMosaic", "モザイク · 仕上げ後の1周のみ処理", 134, [True],
        ["images:IMAGE", "report:STRING"], ["images:IMAGE", "mosaic:FOX_MOSAIC"])
    connect(51, images=35, mosaic=50)
    add(52, "FoxHunterMosaicPreview", "検査用 · 処理後の映像を縮小して2周", 80,
        [], ["IMAGE"], ["images:IMAGE"])
    connect(52, images=51)
    for key, save, title in [(36, False, "継ぎ目のみ確認  ·  2周 / 長辺512px以下（仮）"),
                             (34, True, "完成版  ·  音声付きMP4")]:
        if save:
            column("09   /   ループ品質検査と保存", 630, "#237561")
            add(53, "PreviewAny", "モザイク検出結果 · 保存後に目視確認", 244, [],
                ["STRING"], ["source:STRING"])
            connect(53, source=(51, 1))
            add(47, "FoxHunterLoopCheck", "仕上げ後の映像と音声を検査  ·  1周分", 141, [],
                ["report:STRING", "AUDIO"], ["images:IMAGE", "audio:AUDIO", "fps:FLOAT", "method:FOX_METHOD"])
            connect(47, images=51, audio=(35, 1), fps=(35, 2), method=3)
            add(49, "PreviewAny", "検査結果  ·  気になる箇所は2周プレビューで確認", 340, [],
                ["STRING"], ["source:STRING"])
            connect(49, source=47)
            add(48, "FoxHunterLoopRepeat", "⑨ 保存周数  ·  映像＋音声 / 生成は1周のみ", 156, ["1"],
                ["AUDIO", "loop_count:INT"], ["images:IMAGE", "audio:AUDIO", "fps:FLOAT"])
            connect(48, images=51, audio=(47, 1), fps=(35, 2))
        add(key, "VHS_VideoCombine", title, 1450, dict(
            frame_rate=24, loop_count=0, filename_prefix="FoxHunter/04" if save else "loop_check",
            format="video/h264-mp4", pix_fmt="yuv420p", crf=12 if save else 20, save_metadata=save,
            trim_to_audio=True, pingpong=False, save_output=save, videopreview=dict(hidden=False, paused=False, params={})),
            ["Filenames:VHS_FILENAMES"], ["images:IMAGE", "audio:AUDIO", "meta_batch:VHS_BatchManager",
                                          "vae:VAE", "@frame_rate:FLOAT"] +
                                         (["@loop_count:INT", "@filename_prefix:STRING"] if save else []))
        connect(key, images=51 if save else 52, audio=48 if save else (35, 4), frame_rate=(35, 2))
        if save:
            wire((48, 1), key, "loop_count")
            wire((33, 2), key, "filename_prefix")
    return dict(id="e45d6955-b8b3-4ec2-8742-6914c5966a12", revision=7, version=0.4,
                nodes=list(nodes.values()), links=links, groups=groups, config={},
                last_node_id=max(nodes), last_link_id=len(links),
                extra={"VHS_KeepIntermediate": False, "ds": {"scale": 0.76, "offset": [35, 45]}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=CHECKPOINTS)
    parser.add_argument("--extra-loras", default="0", choices=("0", "1"))
    parser.add_argument("--ready-loras", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    ready = args.ready_loras.read_text(encoding="utf-8").splitlines() if args.ready_loras else None
    graph = build(args.model, args.extra_loras, ready)
    (args.output_dir / FILENAME).write_text(json.dumps(graph, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
