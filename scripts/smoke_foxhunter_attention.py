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
    check_sol2(original, dit, layout, img, loop)


def check_sol2(original, dit, layout, img, loop):
    """Use the pinned H3 patcher, PackedLayout and RoPE; stub only the Blackwell backend."""
    import torch
    from comfy.ldm.minimax.model import Attention, rope_rotation_table
    from comfy.ldm.modules import attention
    from comfy.patcher_extension import WrappersMP
    from foxhunter_compat import perfect_sol2 as sol2

    def kernel(q, k, v, beta, *, prefix):
        assert beta == 1.35 and prefix == 67
        for t in (q, k, v):
            assert t.shape == (1, tokens, 2, 128) and t.dtype == h.dtype
            assert t.is_contiguous() and t.data_ptr() % 16 == 0
        return torch.zeros_like(q)

    dit.blocks = [SimpleNamespace(attn=SimpleNamespace(head_dim=128, heads=56)) for _ in range(50)]
    node = sol2.FoxHunterGenerationAttention()
    with (patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)),
          patch.object(sol2, "_load_kernel") as load,
          patch.object(sol2.FoxHunterLoopAttention, "patch", return_value=(original,)) as legacy):
        assert node.patch(original, "Sol-Attn2", 1.35)[0] is original
        legacy.assert_called_once_with(original, True)
        load.assert_not_called()

    def check_routing(base):
        source = base.model_options["transformer_options"]
        override = source.get("optimized_attention_override")
        model, = node.patch(base, "Sol-Attn2", 1.35)
        assert model is not base and "patches_replace" not in source
        circular, = loop.MiniMaxH3Loop().patch(model, 1, 2, True)
        assert circular.get_all_wrappers(WrappersMP.DIFFUSION_MODEL)
        assert circular.get_all_wrappers(WrappersMP.SAMPLER_SAMPLE)
        opts = circular.model_options["transformer_options"]
        opts["minimax_h3_layout"] = layout
        blocks = opts["patches_replace"]["dit"]
        for sigma in (1.0, 0.5):
            opts["sigmas"] = torch.tensor([sigma])
            for idx in range(50):
                opts["block_index"] = idx
                args = dict(img=img, layout=layout, rope_freqs=True, transformer_options=opts)
                route = blocks["double_block", idx](args, {"original_block": lambda x: x})
                expected = sigma == 0.5 and idx not in (0, 1, 45, 48, 49)
                assert ("attention" in route) == expected, (sigma, idx)
                if not expected:
                    assert route["transformer_options"].get("optimized_attention_override") is override
                elif idx == 2:
                    with patch.object(sol2, "_attention") as dispatch:
                        route["attention"](img, True, route["transformer_options"])
                        assert dispatch.call_args.args[3:] == (kernel, 1.35, layout.segments[-1][0])
                    # A later custom override must also take precedence at execution time.
                    changed = {**opts, "optimized_attention_override": object()}
                    assert "attention" not in blocks["double_block", idx](
                        {**args, "transformer_options": changed}, {"original_block": lambda x: x})
        assert source.get("optimized_attention_override") is override

    with (patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)),
          patch.object(sol2, "_load_kernel", return_value=kernel) as load):
        check_routing(original)
        for backend in (attention.attention_comfy_kitchen_int8, attention.attention_pytorch):
            base = original.clone()
            base.set_model_optimized_attention(backend)
            check_routing(base)
        custom = original.clone()
        custom.set_model_optimized_attention(lambda *args, **kwargs: None)
        load.reset_mock()
        assert node.patch(custom, "Sol-Attn2", 1.35)[0] is custom
        load.assert_not_called()

    # Exercise the real CPU projection, norm, partial RoPE, and prefix BF16 backfill.
    # A zero-valued kernel makes any accidental overwrite of video rows visible.
    tokens, prefix = 8195, 67
    attn = Attention(8, 2, 128, 1e-5, dtype=torch.bfloat16, operations=torch.nn).requires_grad_(False)
    h = torch.randn(tokens, 8, dtype=torch.bfloat16)
    rope = rope_rotation_table(torch.randn(tokens, 32), h.dtype)

    def failed(*args, **kwargs):
        raise RuntimeError("Sol2 test launch failure")

    with torch.inference_mode():
        result = sol2._attention(attn, h, rope, kernel, 1.35, prefix)
        assert result.shape == h.shape and result.dtype == h.dtype
        assert result[:prefix].isfinite().all() and result[:prefix].abs().sum() > 0
        assert not result[prefix:].count_nonzero()
        try:
            sol2._attention(attn, h, rope, failed, 1.35, prefix)
        except RuntimeError as error:
            assert str(error) == "Sol2 test launch failure"
        else:
            raise AssertionError("Sol-Attn2 launch failure was swallowed")
    print("[foxhunter] CPU: Sol-Attn2 routing (default, CK INT8, PyTorch), H3 QKV + RoPE, "
          "prefix backfill and failure propagation OK")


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
