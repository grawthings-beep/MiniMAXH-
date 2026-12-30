"""04 CPU smoke: real sparse block hooks, sink layout and circular patch compatibility."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


def main():
    root = Path.cwd()
    core, plugin = sys.argv[1:] or (root, root / "custom_nodes/ComfyUI-MiniMaxH3-Loop")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
    from foxhunter_compat.perfect_attention import FoxHunterLoopAttention
    sys.path.insert(0, str(core))
    sys.argv[1:] = ["--cpu"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import nodes  # initialize ComfyUI before extras
    import torch
    import comfy.model_patcher
    import comfy_kitchen as ck
    from comfy.ldm.minimax.model import MiniMaxH3Model, PackedLayout
    from comfy.patcher_extension import WrappersMP
    from comfy_extras import nodes_sparse_attention as sparse

    spec = importlib.util.spec_from_file_location("h3loop", Path(plugin) / "__init__.py")
    loop = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loop)

    # Construct only the fields needed for patching: never allocate H3 weights.
    dit = MiniMaxH3Model.__new__(MiniMaxH3Model)
    torch.nn.Module.__init__(dit)
    dit.blocks = [SimpleNamespace(attn=SimpleNamespace(head_dim=128))]
    base = torch.nn.Linear(1, 1)
    base.diffusion_model = dit
    base.model_sampling = SimpleNamespace(percent_to_sigma=lambda percent: 1 - percent)
    cpu = torch.device("cpu")
    original = comfy.model_patcher.ModelPatcher(base, cpu, cpu)
    node = FoxHunterLoopAttention()
    assert node.patch(original, True)[0] is original
    # Mock only device capability and the GPU kernel call, not Comfy's
    # patcher, H3 layout, block routing, or the loop's two wrappers.
    original.load_device = torch.device("cuda:0")
    with patch.object(ck, "sol_attn_is_available", return_value=True):
        model, = node.patch(original, True)
        assert "patches_replace" not in original.model_options["transformer_options"]
        circular, = loop.MiniMaxH3Loop().patch(model, 1, 2, True)
        assert circular.get_all_wrappers(WrappersMP.DIFFUSION_MODEL)
        assert circular.get_all_wrappers(WrappersMP.SAMPLER_SAMPLE)
        refs = [{"kind": "image", "latent_h": 16, "latent_w": 16, "refmod": True}]
        layout = PackedLayout(40, 32, 48, 64, 178, None, refs)
        options = circular.model_options["transformer_options"]
        options.update(sigmas=[0.25], minimax_h3_layout=layout)
        replace = options["patches_replace"]["dit"][("double_block", 0)]
        img = SimpleNamespace(device=original.load_device, shape=(layout.seq_len,), dtype=torch.bfloat16)
        args = dict(img=img, rope_freqs=True, transformer_options=options)
        route = replace(args, {"original_block": lambda x: x})
        with patch.object(sparse, "h3_sparse_attention") as kernel:
            route["attention"](img, True, options)
            settings = kernel.call_args.args[4]
        kv, rows = settings.sinks(options, layout.seq_len)
        assert kv[0] == 0 and kv[1] > rows[0] > 0 and rows[1] == kv[1]
        options["sigmas"] = [1.0]
        assert "attention" not in replace(args, {"original_block": lambda x: x})
    print("[foxhunter] 04 CPU: sparse patch routing, exact conditioning sinks and circular hooks OK")


if __name__ == "__main__":
    main()
