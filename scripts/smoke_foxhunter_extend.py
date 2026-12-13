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
              "inputs": {"video": ["1", 0], "frames": 22, "megapixels": 0.5}},
        "3": {"class_type": "FoxHunterVideoTail",
              "inputs": {"video": ["1", 0], "frames": 56, "megapixels": 0.5}},
        "4": {"class_type": "FoxHunterAppendVideo",
              "inputs": {"source": ["2", 0], "images": ["3", 1], "audio": ["3", 2]}},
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
    path = ROOT / "output" / "FoxHunter" / Path(saved["filename"]).name
    assert path.name.startswith("Extend_") and path.suffix == ".mp4"
    count = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                     "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(path)])
    assert int(count) == 21 * 24 + 56 - 22
    path.unlink()
    print("[foxhunter] CPU LoadVideo -> tail -> join: 538 frames verified")
finally:
    clip.unlink(missing_ok=True)
