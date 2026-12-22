"""02: BFS v1.1 native single-shot path; original soundtrack and manual identity details."""
import argparse
import json
import os
from pathlib import Path

from build_foxhunter_extend import graph_tools
from foxhunter_profiles import AUDIO, BFS, CLIP, DMD, LIPS, REF, VAE

FILENAME = "02_FoxHunter_BFS_Character_Swap_v1.1.json"


def build(with_lips=False):
    nodes, links, groups, column, add, wire = graph_tools()
    column("01   /   元動画と置換キャラ", 540, "#287962")
    add(1, "LoadVideo", "① 元の動画  ·  MP4", 620, [], ["VIDEO"])
    add(2, "LoadImage", "② 入れ替え先のキャラ  ·  Picture 1", 620, [], ["IMAGE", "MASK"])

    column("02   /   区間と人物の指定", 560, "#287962")
    add(3, "FoxHunterSwapClip", "③ 開始秒 / 秒数（0＝全編） / MP", 215, [0., 0., 0.3],
        ["guide:IMAGE", "original_audio:AUDIO", "width:INT", "height:INT", "length:INT", "keep_frames:INT"],
        ["video:VIDEO"])
    wire(1, 3, "video")
    add(4, "FoxHunterSwapPrompt", "④ 元絵の外見（英語） / 元動画の対象", 320,
        ["", "the main person"], ["STRING"])
    add(5, "MarkdownNote", "使い方  ·  1回で1カット", 345, [
        "### まずは5秒程度の動画で実行\\n"
        "長い動画は開始秒と秒数を指定。1回は最大362枚（24fps）。出力は指定区間のみ。\\n\\n"
        "上欄：元絵の髪・顔・服の特徴を英語で。例：woman, short black hair, red jacket\\n"
        "下欄：元動画の誰を変えるか。例：the person on the left in blue\\n\\n"
        "body_swap: と Picture 1 は自動。動画は Add Guide、音は元の音声を使用。\\n"
        "DMD と BFS は 1.0。追加LoRA は初期値0＝OFF。"])
    add(6, "RandomNoise", "Seed  ·  比較時は固定", 108, [42, "fixed"], ["NOISE"])

    column("03   /   公式 Ref2VA ＋ BFS 1.1", 530, "#674e82")
    add(7, "UNETLoader", "Ref2VA  ·  INT8", 110, [REF, "default"], ["MODEL"])
    add(8, "MiniMaxH3SigmaShift", "Shift  ·  映像 / 音声", 120, [12, 3], ["MODEL"], ["model:MODEL"])
    wire(7, 8, "model")
    stack = [("DMD  ·  8 steps", DMD, 1.), ("BFS Character Swap v1.1", BFS, 1.)]
    if with_lips:
        stack.append(("追加 LoRA  ·  0＝OFF", LIPS, 0.))
    last = 8
    for name, filename, strength in stack:
        add(last+1, "LoraLoaderModelOnly", name, 125, [filename, strength], ["MODEL"], ["model:MODEL"])
        wire(last, last+1, "model")
        last += 1
    add(12, "CLIPLoader", "Qwen3-VL", 145, [CLIP, "minimax", "default"], ["CLIP"])
    add(13, "VAELoader", "Video VAE  ·  FP16", 95, [VAE], ["VAE"])
    add(14, "VAELoader", "Audio VAE", 95, [AUDIO], ["VAE"])

    column("04   /   画像参照と動画ガイド", 475, "#405876")
    add(15, "MiniMaxH3ReferenceToVideo", "キャラ画像  ·  Picture 1", 410,
        ["", 672, 384, 124, "match"], ["positive:CONDITIONING", "LATENT"],
        ["clip:CLIP", "vae:VAE", "audio_vae:VAE", "ref_images.ref_image_0:IMAGE",
         "@prompt:STRING", "@width:INT", "@height:INT", "@length:INT"])
    for source, name in [(12, "clip"), (13, "vae"), (14, "audio_vae"), (2, "ref_images.ref_image_0"),
                         (4, "prompt"), ((3, 2), "width"), ((3, 3), "height"), ((3, 4), "length")]:
        wire(source, 15, name)
    add(16, "MiniMaxH3AddGuide", "元動画の動き  ·  frame 0", 204, [0], ["positive:CONDITIONING"],
        ["positive:CONDITIONING", "latent:LATENT", "vae:VAE", "audio_vae:VAE", "image:IMAGE", "audio:AUDIO"])
    for source, name in [(15, "positive"), ((15, 1), "latent"), (13, "vae"),
                         (14, "audio_vae"), (3, "image"), ((3, 1), "audio")]:
        wire(source, 16, name)

    column("05   /   8ステップ置換", 422, "#674e82")
    add(17, "BasicGuider", "Guidance  ·  CFG 1", 100, [], ["GUIDER"], ["model:MODEL", "conditioning:CONDITIONING"])
    wire(last, 17, "model")
    wire(16, 17, "conditioning")
    add(18, "KSamplerSelect", "Sampler", 90, ["euler"], ["SAMPLER"])
    add(19, "BasicScheduler", "8 steps", 150, ["simple", 8, 1.], ["SIGMAS"], ["model:MODEL"])
    wire(last, 19, "model")
    add(20, "SamplerCustomAdvanced", "BFS  ·  1 pass", 180, [], ["output:LATENT", "denoised_output:LATENT"],
        ["noise:NOISE", "guider:GUIDER", "sampler:SAMPLER", "sigmas:SIGMAS", "latent_image:LATENT"])
    for source, name in [(6, "noise"), (17, "guider"), (18, "sampler"), (19, "sigmas"), ((15, 1), "latent_image")]:
        wire(source, 20, name)
    add(21, "LTXVSeparateAVLatent", "映像のみ抽出", 95, [], ["video:LATENT", "audio:LATENT"], ["av_latent:LATENT"])
    wire(20, 21, "av_latent")
    add(22, "VAEDecode", "動画デコード", 95, [], ["IMAGE"], ["samples:LATENT", "vae:VAE"])
    wire(21, 22, "samples")
    wire(13, 22, "vae")
    add(23, "ImageFromBatch", "末尾の補完フレームを除去", 126, [0, 1], ["IMAGE"], ["image:IMAGE", "@length:INT"])
    wire(22, 23, "image")
    wire((3, 5), 23, "length")
    column("06   /   置換済み MP4", 540, "#287962")
    add(24, "VHS_VideoCombine", "元音声 ＋ 置換映像  ·  24 fps", 1350,
        dict(frame_rate=24, loop_count=0, filename_prefix="FoxHunter/BFS_Swap",
             format="video/h264-mp4", pix_fmt="yuv420p", crf=14, save_metadata=True,
             trim_to_audio=False, pingpong=False, save_output=True,
             videopreview=dict(hidden=False, paused=False, params={})),
        ["Filenames:VHS_FILENAMES"], ["images:IMAGE", "audio:AUDIO", "meta_batch:VHS_BatchManager", "vae:VAE"])
    wire(23, 24, "images")
    wire((3, 1), 24, "audio")
    return dict(id="322c18a7-5007-4a59-916f-2449bf9b0cd5", revision=0, version=0.4,
                nodes=list(nodes.values()), links=links, groups=groups, config={},
                last_node_id=max(nodes), last_link_id=len(links), extra={"ds": {"scale": 0.78, "offset": [35, 45]}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--ready-loras", type=Path)
    args = parser.parse_args()
    ready = not args.ready_loras or "loras/" + LIPS in args.ready_loras.read_text(encoding="utf-8").splitlines()
    wf = build(ready and os.environ.get("H3_LICKING_LIPS") != "0" and (args.models / "loras" / LIPS).is_file())
    (args.output_dir / FILENAME).write_text(json.dumps(wf, ensure_ascii=False, indent=2), encoding="utf-8")
