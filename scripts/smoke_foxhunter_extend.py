"""Exercise LoadVideo, real torch guide tensors and the output node in CPU ComfyUI."""
import json
from pathlib import Path
import subprocess
import time
from urllib.request import Request, urlopen

ROOT = Path.cwd()
BASE = "http://127.0.0.1:8191"
clip = ROOT / "input" / "foxhunter-build-test.mp4"
if clip.exists():
    raise FileExistsError(clip)
try:
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=24",
        "-f", "lavfi", "-i", "sine=sample_rate=48000:frequency=440", "-t", "21", "-c:v", "libx264",
        "-threads", "2", "-pix_fmt", "yuv420p", str(clip)
    ], check=True)
    # Use a longer tail as the synthetic decoder output, without loading weights.
    prompt = {
        "1": {"class_type": "LoadVideo", "inputs": {"file": clip.name}},
        "2": {"class_type": "FoxHunterVideoTail",
              "inputs": {"video": ["1", 0], "frames": 22, "megapixels": 0.5, "size_mode": "AUTO"}},
        "3": {"class_type": "FoxHunterVideoTail",
              "inputs": {"video": ["1", 0], "frames": 56, "megapixels": 0.5}},
        # Test the actual Comfy lazy scheduler: an unnecessary LBH call must
        # not run (there are no weights in the build image). Exercise both
        # outcomes with H3 AV placeholders of the same temporal length.
        "12": {"class_type": "FoxHunterExtendPlan",
               "inputs": {"source": ["2", 0], "guide": ["2", 1], "enabled": True, "max_mp": 1.6}},
        "13": {"class_type": "EmptyMiniMaxH3LatentAV",
               "inputs": {"width": 96, "height": 64, "length": 56}},
        "14": {"class_type": "FoxHunterUpscaleChoice",
               "inputs": {"method": "LBH 2D", "sharpness_2d": 1}},
        "15": {"class_type": "FoxHunterUpscale",
               "inputs": {"model": ["14", 0], "samples": ["13", 0], "width": 192, "height": 128}},
        "16": {"class_type": "FoxHunterExtendSelect",
               "inputs": {"run_refine": ["12", 2], "baseline": ["13", 0], "refined": ["15", 0]}},
        "17": {"class_type": "EmptyMiniMaxH3LatentAV",
               "inputs": {"width": 64, "height": 32, "length": 56}},
        "18": {"class_type": "FoxHunterExtendSelect",
               "inputs": {"run_refine": True, "baseline": ["17", 0], "refined": ["16", 0]}},
        "4": {"class_type": "FoxHunterAppendVideo",
              "inputs": {"source": ["2", 0], "images": ["3", 1], "audio": ["3", 2],
                         "samples": ["18", 0], "save_handoff": False,
                         "seam_mode": "STRONG", "check_join": True,
                         "color_match": True, "repair_audio": True, "color_reference": "FIRST"}},
        "19": {"class_type": "PreviewAny", "inputs": {"source": ["4", 0]}},
        "8": {"class_type": "FoxHunterVideoTail",
              "inputs": {"video": ["1", 0], "frames": 22, "megapixels": 0.6,
                         "method": "MASK_39", "handoff": "MP4"}},
        # 03: synthetic frames through the real finishing nodes without weights.
        "10": {"class_type": "FoxHunterAnimeCadenceV2",
               "inputs": {"images": ["3", 1], "mode": "auto", "pick": "sharpest", "camera": "hold"}},
        "11": {"class_type": "AnimeSatsueiFinish",
               "inputs": {"images": ["10", 0], "ink_darken": 0.08, "bloom_strength": 0.14,
                          "bloom_threshold": 0.85, "bloom_radius": 14., "grain_strength": 0.012, "seed": 42}},
        "9": {"class_type": "FoxHunterAppendVideo",
              "inputs": {"source": ["8", 0], "images": ["11", 0], "audio": ["3", 2],
                         "seam_mode": "AUTO"}},
        # Exercise 02 file input, temporal padding, output trim and real audio mux.
        "5": {"class_type": "FoxHunterSwapClip",
              "inputs": {"video": ["1", 0], "start_seconds": 1.5, "duration_seconds": 5.0, "megapixels": 0.3}},
        "6": {"class_type": "ImageFromBatch",
              "inputs": {"image": ["5", 0], "batch_index": 0, "length": ["5", 5]}},
        "7": {"class_type": "VHS_VideoCombine",
              "inputs": {"images": ["6", 0], "audio": ["5", 1], "frame_rate": 24, "loop_count": 0,
                         "filename_prefix": "FoxHunter/BFS_smoke", "format": "video/h264-mp4",
                         "pix_fmt": "yuv420p", "crf": 14, "save_metadata": False,
                         "pingpong": False, "trim_to_audio": False, "save_output": False}},
    }
    request = Request(BASE + "/prompt", json.dumps({"prompt": prompt}).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=10) as response:
        pid = json.load(response)["prompt_id"]
    for _ in range(120):
        with urlopen(BASE + "/history/" + pid, timeout=10) as response:
            record = json.load(response).get(pid)
        if record:
            break
        time.sleep(0.5)
    if not record or not record["status"]["completed"]:
        raise RuntimeError(f"ComfyUI long video smoke failed: {record}")
    saved = record["outputs"]["4"]["images"][0]
    preview = record["outputs"]["4"]["images"][1]
    assert preview["type"] == "temp" and preview["filename"].endswith(".mp4")
    assert "音声段差" in record["outputs"]["19"]["text"][0]
    assert "1段目 96×64" in record["outputs"]["19"]["text"][0]
    assert "局所色" in record["outputs"]["19"]["text"][0]
    assert "次の色基準" in record["outputs"]["19"]["text"][0]
    path = ROOT / "output" / "FoxHunter" / Path(saved["filename"]).name
    assert path.name.startswith("Extend_") and path.suffix == ".mp4"
    count = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                     "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(path)])
    assert int(count) == 21 * 24 + 56 - 22
    comment = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format_tags=comment",
                                       "-of", "default=nw=1:nk=1", str(path)], text=True)
    assert comment.strip() == "FoxHunter01 base=96x64"
    ref = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format_tags=description",
                                  "-of", "default=nw=1:nk=1", str(path)], text=True)
    assert ref.strip().startswith("FoxHunter01 anchor_end=")
    path.unlink()
    print("[foxhunter] CPU LoadVideo -> tail -> lazy LBH gate -> join: 538 frames verified")
    path39 = path.parent / Path(record["outputs"]["9"]["images"][0]["filename"]).name
    count39 = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                       "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(path39)])
    assert int(count39) == 21 * 24 + 56 - 39
    path39.unlink()
    print("[foxhunter] CPU Anime Cadence + Satsuei -> 39-frame overlap -> join: 521 frames verified")
    swap = record["outputs"]["7"]["gifs"][0]
    streams = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-of", "json", swap["fullpath"]
    ]))["streams"]
    assert next(s for s in streams if s["codec_type"] == "video")["nb_frames"] == "120"
    assert abs(float(next(s for s in streams if s["codec_type"] == "audio")["duration"]) - 5) < 0.05
    print("[foxhunter] CPU BFS clip -> trim -> MP4: 120 frames + original soundtrack verified")
finally:
    clip.unlink(missing_ok=True)
