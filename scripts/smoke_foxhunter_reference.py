"""CPU-only image and voice references → real RefMod → native guide / H3 layout."""
import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    root = Path.cwd()
    comfy, plugin = sys.argv[1:] or (root, root / "custom_nodes/ComfyUI-MiniMaxH3Mod")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
    from foxhunter_compat.perfect_reference import FoxHunterPerfectReference
    from foxhunter_compat.linear_reference import apply_reference
    sys.path.insert(0, str(comfy))
    sys.argv[1:] = ["--cpu"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import nodes
    import torch
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3AddGuide, MiniMaxH3ReferenceToVideo
    from comfy.ldm.minimax.model import PackedLayout

    torch.set_num_threads(1)
    torch.manual_seed(42)
    assert asyncio.run(nodes.load_custom_node(str(Path(plugin).resolve())))

    # Only the text and video encoder weights are synthetic. One 2:1 photo
    # should keep its native grid and add a 32 x 16 RefMod, not a square one.
    clip = SimpleNamespace(tokenize=lambda prompt, minimax_ref_items: minimax_ref_items,
                           encode_from_tokens_scheduled=lambda tokens: [[None, {}]])
    vae = SimpleNamespace(encode=lambda x: torch.rand(1, 24, 1, x.shape[1] // 16, x.shape[2] // 16))
    image = torch.rand(1, 1024, 512, 3)
    native = MiniMaxH3ReferenceToVideo.execute(clip, "test", 64, 128, 90, "max",
                                               vae=vae, ref_images={"ref_image_0": image})
    original, av = native[0], native[1]
    assert apply_reference(original, 1., 1) is original  # 01 without an original still
    combined = MiniMaxH3ReferenceToVideo.execute(
        clip, "test", 64, 128, 90, "max", vae=vae,
        ref_images={"ref_image_0": image, "ref_image_1": image.flip(0)})[0]
    auto = apply_reference(combined, 1., 1)
    blocks = auto[0][1]["minimax_refs"]
    assert len(blocks) == 3 and blocks[-1]["refmod"]
    assert len(combined[0][1]["minimax_refs"]) == 2
    assert apply_reference(auto, 1., 0) is auto
    print("[foxhunter] 00/01 auto RefMod: guide and optional still remain distinct")

    # 01: exercise the native reference node with the splitter's empty slots.
    # Distinct synthetic VAE lengths expose any swap of voice and guide audio.
    audio_vae = SimpleNamespace(encode=lambda x: torch.zeros(1, 32, 2, x.shape[1] // 800))
    voice = {"waveform": torch.zeros(1, 2, 32000), "sample_rate": 32000}
    tail = {"waveform": torch.zeros(1, 2, 8000), "sample_rate": 32000}
    for still in (None, image):
        for count in (0, 1, 3):
            positive, latent = MiniMaxH3ReferenceToVideo.execute(
                clip, "test", 64, 128, 90, vae=vae, audio_vae=audio_vae,
                ref_images={"ref_image_0": image, "ref_image_1": still},
                ref_audios={f"ref_audio_{i}": voice if i < count else None for i in range(3)})
            positive = apply_reference(positive, 1., 1)
            data = MiniMaxH3AddGuide.execute(
                positive, latent, 0, audio_vae=audio_vae, audio=tail)[0][0][1]
            refs = data["minimax_refs"]
            assert sum(bool(b.get("refmod")) for b in refs) == int(still is not None)
            layout = PackedLayout(8, 27, 8, 4, 150, data["minimax_keyframes"], refs)
            assert [b - a for a, b, kind in layout.segments if kind == "ref_audio"] == [80] * count
            assert [b - a for a, b, kind in layout.segments if kind == "cond_audio"] == [20]
    print("[foxhunter] 01 voice references: 0/1/3 voices with/without still, separate guide audio OK")

    node = FoxHunterPerfectReference()
    assert node.apply(original, False, 1.0)[0] is original
    full, = node.apply(original, True, 1.0)
    weak, = node.apply(original, True, 0.5)
    refs = full[0][1]["minimax_refs"]
    assert len(refs) == 2 and refs[1]["refmod"]
    assert original[0][1]["minimax_refs"] == refs[:1]
    assert refs[1]["latent"].shape == (1, 24, 1, 32, 16)
    assert not torch.equal(refs[1]["latent"], weak[0][1]["minimax_refs"][1]["latent"])
    guided = MiniMaxH3AddGuide.execute(full, av, 0, vae=vae, image=image)[0]
    assert "minimax_keyframes" not in full[0][1]
    for cond in (full, guided):
        data = cond[0][1]
        layout = PackedLayout(8, 27, 8, 4, 150, data.get("minimax_keyframes"), data["minimax_refs"])
        assert [b - a for a, b, kind in layout.segments if kind == "ref_img"] == [512, 128]
    print("[foxhunter] 04 CPU: native picture + adjustable RefMod, with/without guide OK")


if __name__ == "__main__":
    main()
