"""CPU-only 04 native image → real RefMod → native guide / H3 layout check."""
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
