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
    check_quality(original, dit, layout, img)


def check_quality(original, dit, layout, img):
    """Real patcher and Comfy attention containers, no checkpoint or CUDA allocation."""
    import torch
    import comfy_kitchen as ck
    from comfy.ldm.modules import attention
    from comfy.patcher_extension import CallbacksMP
    from comfy_extras import nodes_sparse_attention as sparse
    from foxhunter_compat.perfect_accel import FoxHunterFinishAttention
    from foxhunter_compat.perfect_speed import FoxHunterLoopFinishPlan as Plan

    dit.blocks = [SimpleNamespace(attn=SimpleNamespace(head_dim=128)) for _ in range(50)]
    q = torch.ones((1, 1, 2, 128), dtype=torch.bfloat16)
    route = FoxHunterFinishAttention()

    def run_block(args):
        opts = args["transformer_options"]
        if "attention" in args:
            return args["attention"](args["img"], args["rope_freqs"], opts)
        inputs = [attention.AttentionTensorContainer(q) for _ in range(3)]
        out = attention.optimized_attention(*inputs, 1, skip_reshape=True, transformer_options=opts)
        assert all(t.tensor is None for t in inputs)
        return out

    for mode in (Plan.ACCELERATED, Plan.HYBRID):
        sigmas, _, compact, policy, optimized = Plan().choose(mode, denoise=.20)
        assert not compact and optimized
        with patch.object(ck.registry, "is_available", return_value=False):
            assert route.patch(original, policy)[0] is original
        with (patch.object(ck.registry, "is_available", return_value=True),
              patch.object(ck, "sol_attn_is_available", return_value=True),
              patch.object(ck, "int8_attention_is_available", return_value=True),
              patch.dict(attention.REGISTERED_ATTENTION_FUNCTIONS,
                         comfy_kitchen_int8=attention.attention_comfy_kitchen_int8),
              patch.object(ck, "prequantize_int8_attention") as quantize,
              patch.object(ck, "int8_attention_from_prequantized", return_value=q * 2),
              patch.object(sparse, "h3_sparse_attention", return_value=q * 3) as sol):
            model, = route.patch(original, policy)
            assert model is not original and "patches_replace" not in original.model_options["transformer_options"]
            opts = model.model_options["transformer_options"]
            blocks = opts["patches_replace"]["dit"]
            opts.update(minimax_h3_layout=layout)
            for step, sigma in enumerate(sigmas[:-1]):
                opts["sigmas"] = sigma.reshape(1)
                for index in range(50):
                    opts["block_index"] = index
                    args = dict(img=img, rope_freqs=True, transformer_options=opts)
                    out = blocks["double_block", index](args, {"original_block": run_block})
                    expected = 1
                    if index not in (45, 48, 49):
                        if mode == Plan.ACCELERATED:
                            expected = 2
                        elif step in (1, 2):
                            expected = 3
                    assert (out == expected).all(), (mode, step, index)
                    assert "optimized_attention_override" not in opts
            assert quantize.call_count == (188 if mode == Plan.ACCELERATED else 0)
            assert sol.call_count == (94 if mode == Plan.HYBRID else 0)
            if sol.called:
                settings = sol.call_args.args[4]
                assert settings.tau == 1.0 and settings.sink_conditioning == "exact_kv_and_rows"
                settings.pooled["probe"] = True
            model.get_callbacks(CallbacksMP.ON_CLEANUP, "foxhunter_04_quality")[0](model)
            if sol.called:
                assert not settings.pooled
    print("[foxhunter] 04 CPU: 50 blocks x 4 steps, protected tail, CK/Sol dispatch + cleanup OK")


if __name__ == "__main__":
    main()
