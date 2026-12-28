"""Check pinned H3 guide and VHS mux on CPU with synthetic data, no model downloads."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace


def main():
    # Pass the two source directories explicitly for local testing.
    root = Path.cwd()
    comfy, vhs = sys.argv[1:] or (str(root), str(root / "custom_nodes/ComfyUI-VideoHelperSuite"))
    compat = Path(__file__).resolve().parents[1] / "custom_nodes/foxhunter_compat"
    sys.path[:0] = [comfy, vhs, str(compat)]
    sys.argv[1:] = ["--cpu"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import nodes  # initialize ComfyUI before its extras
    import folder_paths
    import server
    import torch
    from comfy_extras.nodes_minimax_h3 import EmptyMiniMaxH3LatentAV
    # VHS binds a queue at import for meta-batches. No server or batching
    # is needed for this standalone, single-file CPU encode.
    server.PromptServer.instance = SimpleNamespace(prompt_queue=None)
    from videohelpersuite.nodes import VideoCombine
    from loop_guide import FoxHunterLoopGuide
    from loop_finish import FoxHunterLoopFinish

    class Vae:
        calls = 0

        def encode(self, pixels):
            self.calls += 1
            return pixels

    torch.set_num_threads(1)
    vae = Vae()
    image = torch.ones(1, 64, 96, 3)
    positive = [[None, {"minimax_refs": ["picture"]}]]
    for w, h in [(96, 64), (192, 128)]:
        latent = EmptyMiniMaxH3LatentAV.execute(w, h, 120)[0]
        cond, = FoxHunterLoopGuide().guide(positive, latent, vae, True, image)
        first, last = cond[0][1]["minimax_keyframes"]
        assert [first["resolved_frame_index"], last["resolved_frame_index"]] == [0, 123]
        assert first["latent"] is last["latent"] and first["latent"].shape == (1, h, w, 3)
        assert cond[0][1]["minimax_refs"] == ["picture"] and "minimax_keyframes" not in positive[0][1]
    assert vae.calls == 2

    with tempfile.TemporaryDirectory() as tmp:
        folder_paths.set_temp_directory(tmp)
        rate = 48000
        wave = .2 * torch.sin(torch.arange(124 * rate // 24) * .03)
        audio = {"waveform": wave.view(1, 1, -1).repeat(1, 2, 1), "sample_rate": rate}
        for fps in (24, 48):
            images = image.expand(124 * fps // 24, -1, -1, -1)
            frames, track = FoxHunterLoopFinish().finish(images, audio, fps, True)
            result = VideoCombine().combine_video(
                frame_rate=fps, loop_count=0, images=frames, audio=track, format="video/h264-mp4",
                filename_prefix=f"loop_{fps}", save_output=False, pix_fmt="yuv420p",
                crf=16, save_metadata=False, trim_to_audio=True)
            path = result["ui"]["gifs"][0]["fullpath"]
            streams = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-show_streams", "-of", "json", path]))["streams"]
            types = {stream["codec_type"]: stream for stream in streams}
            assert int(types["video"]["nb_frames"]) == 123 * fps // 24
            for kind in ("audio", "video"):
                assert abs(float(types[kind]["duration"]) - 123 / 24) < .002, types[kind]
            print(f"[foxhunter] CPU loop {fps}fps: {len(frames)} frames, "
                  f"audio={types['audio']['duration']}s, video={types['video']['duration']}s")


if __name__ == "__main__":
    main()
