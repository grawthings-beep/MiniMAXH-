"""Exercise the real 04 VHS/FFmpeg repeat path on CPU, without model weights."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace


def check_export(path, frames, fps, pcm, plays):
    import numpy as np

    streams = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-of", "json", path]))["streams"]
    av = {stream["codec_type"]: stream for stream in streams}
    assert len(streams) == 2 and av["audio"]["codec_name"] == "aac"
    assert int(av["video"]["nb_frames"]) == frames * plays, av["video"]
    for stream in av.values():
        assert abs(float(stream["duration"]) - frames * plays / fps) < .002, stream

    # The video is a grayscale ramp. Inspect every frame, not just duration:
    # a held last frame or an early wrap would move the sharp reset.
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", path, "-an", "-vf", "scale=1:1",
        "-pix_fmt", "gray", "-f", "rawvideo", "-"])
    levels = np.frombuffer(raw, dtype=np.uint8).reshape(plays, frames)
    assert np.allclose(levels, np.linspace(0, 255, frames), atol=5), levels

    # AAC may pad the very end. At *internal* joins there must be neither
    # silence nor priming delay: compare the decoded waveform across each cut.
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", path, "-vn", "-f", "f32le", "-"])
    samples = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)
    assert len(pcm) * plays <= len(samples) < len(pcm) * plays + 1024
    reference = np.concatenate([pcm[-512:], pcm[:512]])[:, None]
    for i in range(1, plays):
        cut = i * len(pcm)
        error = samples[cut - 512:cut + 512] - reference
        assert np.sqrt(np.mean(error ** 2)) < .025, (i, error)
    print(f"[foxhunter] 04 CPU: {plays} plays at {fps} fps, {frames * plays} frames, "
          f"audio={av['audio']['duration']}s, video={av['video']['duration']}s")


def main():
    comfy = Path(os.environ.get("COMFYUI_ROOT", Path.cwd()))
    vhs = os.environ.get("VHS_ROOT", comfy / "custom_nodes/ComfyUI-VideoHelperSuite")
    if sys.argv[1:]:
        comfy, vhs = sys.argv[1:]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
    from foxhunter_compat.perfect_loop import FoxHunterLoopCheck
    from foxhunter_compat.perfect_save import FoxHunterLoopRepeat
    sys.path[:0] = [str(comfy), str(vhs)]
    sys.argv[1:] = ["--cpu"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import nodes  # initialize ComfyUI before VHS
    import folder_paths
    import server
    import torch
    from comfy_extras.nodes_preview_any import PreviewAny
    server.PromptServer.instance = SimpleNamespace(prompt_queue=None)
    from videohelpersuite.nodes import VideoCombine

    torch.set_num_threads(1)
    # Native 6.375 s preset: neither the video period nor the audio period
    # is a multiple of a typical codec block. 440 Hz closes at exactly 2805 cycles.
    pcm = (.2 * torch.cos(torch.arange(204000, dtype=torch.float64) * (2 * torch.pi * 440 / 32000))).float()
    audio = {"sample_rate": 32000, "waveform": pcm.view(1, 1, -1).repeat(1, 2, 1)}
    with tempfile.TemporaryDirectory() as tmp:
        folder_paths.set_temp_directory(tmp)
        for plays, fps in [("1", 24), ("3", 48), ("5", 24), ("10", 48)]:
            count = 153 * fps // 24
            frames = torch.linspace(0, 1, count).view(-1, 1, 1, 1).expand(-1, 32, 48, 3)
            report, checked = FoxHunterLoopCheck().check(frames, audio, fps, "C - Circular Time")
            assert checked is audio and "映像の飛び" in report
            assert PreviewAny().main(report)["ui"]["text"][0] == report
            track, loops = FoxHunterLoopRepeat().repeat(frames, checked, fps, plays)
            prefix = f"repeat_{plays}"
            result = VideoCombine().combine_video(
                frame_rate=fps, loop_count=loops, images=frames, audio=track, format="video/h264-mp4",
                filename_prefix=prefix, save_output=False, pix_fmt="yuv420p", crf=12,
                save_metadata=True, trim_to_audio=True, pingpong=False,
                extra_pnginfo={"workflow": {"extra": {"VHS_KeepIntermediate": False}}})
            path = result["ui"]["gifs"][0]["fullpath"]
            assert list(Path(tmp).glob(f"{prefix}_*.mp4")) == [Path(path)]
            check_export(path, count, fps, pcm.numpy(), int(plays))


if __name__ == "__main__":
    main()
