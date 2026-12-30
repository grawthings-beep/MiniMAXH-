"""Check pinned H3 guide, AV mask, 04 stitching and VHS mux without weights."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace


def smoke_bridge():
    import comfy.model_base
    import comfy.sampler_helpers
    import comfy.utils
    import torch
    from foxhunter_compat.perfect_bridge import FoxHunterAVBridge, FoxHunterBridgeFinish
    from foxhunter_compat.perfect_finish import FoxHunterPerfectFinish

    # Only fake the weights. Use the pinned native latent construction, audio
    # encoder adapter, sampler mask packing and MiniMax H3 token mask path.
    class Video:
        def encode(self, frames):
            assert frames.shape == (39, 64, 96, 3)
            return torch.ones(1, 24, 12, 4, 6)

    class Audio:
        def encode(self, samples):
            assert samples.shape == (1, 52000, 2)
            return torch.ones(1, 32, 2, 65)

    def track(n):
        return {"sample_rate": 32000, "waveform": torch.zeros(1, 2, round(n * 40 / 24) * 800)}

    anchor = torch.rand(90, 64, 96, 3)
    target, core, sound = FoxHunterAVBridge().prepare(anchor, track(90), Video(), Audio(), 192)
    _, shapes = comfy.utils.pack_latents(target["samples"].unbind())
    masks = [comfy.sampler_helpers.prepare_mask(m, shape, "cpu")
             for m, shape in zip(target["noise_mask"].unbind(), shapes)]
    packed, _ = comfy.utils.pack_latents(masks)
    h3 = object.__new__(comfy.model_base.MiniMaxH3)
    h3.diffusion_model = SimpleNamespace(patch_size=(1, 2, 2))
    cond = h3._denoise_mask_values(packed, shapes)
    for mask, count in ((cond["denoise_mask"].movedim(2, -1), 12),
                        (cond["audio_denoise_mask"], 65)):
        assert (mask[..., :count] == 0).all() and (mask[..., -count:] == 0).all()
        assert (mask[..., count:-count] == 1).all()

    images, audio = FoxHunterBridgeFinish().finish(torch.rand(192, 64, 96, 3), track(192), core, sound)
    frames, av, fps, preview, check = FoxHunterPerfectFinish().finish(
        images, audio, Video(), upscale=False, rife=False)
    assert len(frames) == 153 and fps == 24 and av["waveform"].shape == (1, 2, 204000)
    assert torch.equal(preview, frames.repeat(2, 1, 1, 1))
    assert torch.equal(check["waveform"], av["waveform"].repeat(1, 1, 2))
    print("[foxhunter] 04A CPU: 192 → 153 frames, 204000 samples, two-cycle preview OK")

    # The longest A-only preset needs one additional core frame for a
    # whole-sample 24 fps cut; the masked handles stay 39 frames each.
    target, core, sound = FoxHunterAVBridge().prepare(anchor, track(90), Video(), Audio(), 362)
    assert len(core) == 40 and target["samples"].tensors[1].shape[-1] == 603
    images, audio = FoxHunterBridgeFinish().finish(torch.rand(362, 64, 96, 3), track(362), core, sound)
    assert len(images) == 324 and audio["waveform"].shape == (1, 2, 432000)
    print("[foxhunter] 04A CPU: 362 → 324 frames, 432000 samples OK")


def main():
    # Pass the two source directories explicitly for local testing.
    root = Path.cwd()
    comfy, vhs = sys.argv[1:] or (str(root), str(root / "custom_nodes/ComfyUI-VideoHelperSuite"))
    # Load CPU helpers before making ComfyUI's server importable, so the
    # package doesn't register web routes in this standalone process.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
    from foxhunter_compat.loop_guide import FoxHunterLoopGuide
    from foxhunter_compat.loop_finish import FoxHunterLoopFinish
    sys.path[:0] = [comfy, vhs]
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

    class Vae:
        calls = 0

        def encode(self, pixels):
            self.calls += 1
            return pixels

    torch.set_num_threads(1)
    smoke_bridge()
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
