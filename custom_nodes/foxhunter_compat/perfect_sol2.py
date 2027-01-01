"""00/01/04 base generation: NVlabs Sol-Attn2 SM120a on H3 video rows."""
from .perfect_accel import PROTECTED
from .perfect_attention import FoxHunterLoopAttention


def _standard_backend(override):
    """Allow only core's dense backend selector (00 defaults to Comfy Kitchen)."""
    if override is None:
        return True
    if getattr(override, "__module__", None) != "comfy.model_patcher":
        return False
    from inspect import getclosurevars
    from comfy.model_patcher import ModelPatcher
    from comfy.ldm.modules import attention
    if getattr(override, "__code__", None) not in ModelPatcher.set_model_optimized_attention.__code__.co_consts:
        return False
    backend = getclosurevars(override).nonlocals.get("optimized_attention")
    return backend is attention.attention_pytorch or backend is attention.attention_comfy_kitchen_int8


class FoxHunterGenerationAttention(FoxHunterLoopAttention):
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "method": (["OFF", "Sol-Attn", "Sol-Attn2"], {"default": "OFF", "tooltip":
                       "本生成のみ。Sol-Attn2 は SM120 専用。非対応時は従来Sparseまたは通常処理。"}),
            "beta": ("FLOAT", {"default": 1.35, "min": 0., "max": 3., "step": .05,
                               "tooltip": "Sol-Attn2 のみ。まず 1.35 で同じseedの OFF と比較。"}),
        }}

    def patch(self, model, method, beta):
        if method in ("OFF", "Sol-Attn"):
            return super().patch(model, method == "Sol-Attn")
        if method != "Sol-Attn2" or not 0 <= beta <= 3:
            raise ValueError("Invalid generation attention method or beta")

        def fallback(reason, legacy=False):
            target = "trying Sol-Attn" if legacy else "keeping original model"
            print(f"[foxhunter base] Sol-Attn2 bypass: {reason}; {target}", flush=True)
            return FoxHunterLoopAttention().patch(model, legacy)

        device = model.load_device
        if device.type != "cuda":
            return fallback(f"not CUDA ({device})")
        opts = model.model_options["transformer_options"]
        backend = opts.get("optimized_attention_override")
        if opts.get("patches_replace", {}).get("dit") or not _standard_backend(backend):
            return fallback("existing attention patch")
        import torch
        from comfy.ldm.minimax.model import MiniMaxH3Model
        from comfy.patcher_extension import CallbacksMP, WrappersMP
        if model.get_wrappers(WrappersMP.APPLY_MODEL, "torch.compile"):
            return fallback("compiled model")
        dit = model.get_model_object("diffusion_model")
        if not isinstance(dit, MiniMaxH3Model) or len(dit.blocks) != 50:
            return fallback("expected a 50-block MiniMax H3")
        if torch.cuda.get_device_capability(device) != (12, 0):
            return fallback(f"{device} is not SM120", legacy=True)
        try:
            kernel = _load_kernel(device)
        except (ImportError, OSError) as error:
            return fallback(error, legacy=True)
        except RuntimeError as error:
            # Only the vendor's explicit attribute negotiation failures are
            # recoverable. Never retry OOM / asynchronous CUDA faults.
            if str(error) in ("SM120a shared-memory configuration error 1",
                              "SM120a dense shared-memory configuration error 1"):
                return fallback(error, legacy=True)
            raise

        start = float(model.get_model_object("model_sampling").percent_to_sigma(.2))
        route = _Route(kernel, beta, start, device, backend)
        clone = model.clone()
        for index, block in enumerate(dit.blocks):
            clone.set_model_patch_replace(route.block(index, block.attn), "dit", "double_block", index)
        clone.add_callback_with_key(CallbacksMP.ON_CLEANUP, "foxhunter_04_sol2", route.cleanup)
        print(f"[foxhunter base] Sol-Attn2 ready on {device}; beta={beta:g}, start sigma={start:g}", flush=True)
        return (clone,)


class FoxHunterSeedAttention(FoxHunterGenerationAttention):
    """00: evaluate the old first-stage toggle only when the selector is OFF."""
    @classmethod
    def INPUT_TYPES(cls):
        schema = super().INPUT_TYPES()
        schema["optional"] = {"legacy": ("MODEL", {"lazy": True})}
        return schema

    def check_lazy_status(self, method, **inputs):
        # Comfy supplies None for a pending link, omits a disconnected one.
        if method == "OFF" and "legacy" in inputs and inputs["legacy"] is None:
            return ["legacy"]
        return []

    def patch(self, model, method, beta, legacy=None):
        if method == "OFF" and legacy is not None:
            return (legacy,)
        return super().patch(model, method, beta)


def _load_kernel(device):
    import torch
    import foxhunter_sol2
    with torch.cuda.device(device):
        foxhunter_sol2.load()
    return foxhunter_sol2.attention


def _video_start(layout, length):
    # PackedLayout puts all conditioning and the target audio before video.
    # NVlabs takes raw token counts, NOT the number of K64 tiles.
    if length < 12288 or getattr(layout, "seq_len", None) != length:
        return None
    segments = getattr(layout, "segments", None)
    if not segments or any(kind == "video" for _, _, kind in segments[:-1]):
        return None
    start, stop, kind = segments[-1]
    if kind == "video" and stop == length and 0 < start < length:
        return start
    return None


def _attention(attn, h, rope_freqs, kernel, beta, prefix):
    """Same split-half RoPE as H3, avoiding a second full-size fused QKV."""
    import torch
    import comfy.model_management
    import comfy.model_prefetch
    import comfy.quant_ops

    n, heads = h.shape[0], attn.heads
    qw = comfy.model_management.cast_to(attn.q_norm.weight, device=h.device)
    kw = comfy.model_management.cast_to(attn.k_norm.weight, device=h.device)
    with comfy.model_prefetch.pause_malloc_graph():
        q, k, v = (h.new_empty((1, n, heads, 128)) for _ in range(3))
        for i in range(0, n, 8192):
            j = min(i + 8192, n)
            fused = attn.qkv_proj(h[i:j])
            qi, ki, vi = (z.view(1, j-i, heads, 128) for z in fused.split(heads * 128, dim=-1))
            comfy.quant_ops.ck.rms_rope_split_half_(
                qi, ki, rope_freqs[:, i:j], qw, kw, epsilon=attn.q_norm.eps,
                rot_dim=rope_freqs.shape[-3] * 2)
            q[:, i:j].copy_(qi)
            k[:, i:j].copy_(ki)
            v[:, i:j].copy_(vi)
            del fused, qi, ki, vi
        out = kernel(q, k, v, beta=beta, prefix=prefix)
        # Keep prefix K/V tiles in the sparse path AND recompute the actual
        # text/reference/audio query rows in BF16 using all unquantized K/V.
        exact = torch.nn.functional.scaled_dot_product_attention(
            q[:, :prefix].transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        out[:, :prefix].copy_(exact.transpose(1, 2))
        del q, k, v, exact
    return attn.out_proj(out.view(n, heads * 128))


class _Route:
    def __init__(self, kernel, beta, start, device, backend=None):
        self.backend = backend
        self.kernel, self.beta, self.start, self.device = kernel, beta, start, device
        self.calls = self.dense = 0

    def block(self, index, attn):
        import torch

        def apply(args, extra):
            opts, x = args["transformer_options"], args["img"]
            if index == 0:
                # One device sync per H3 forward rather than per layer.
                sigmas = opts.get("sigmas")
                sigma = float(sigmas[0]) if sigmas is not None and len(sigmas) else -1.
                opts["foxhunter_04_sol2_step"] = 0 <= sigma <= self.start
            prefix = _video_start(args.get("layout"), x.shape[0])
            if (index < 2 or index in PROTECTED or not opts.get("foxhunter_04_sol2_step")
                    or prefix is None or x.device != self.device or x.dtype != torch.bfloat16
                    or attn.head_dim != 128 or args.get("rope_freqs") is None
                    or opts.get("optimized_attention_override") is not self.backend
                    or opts.get("attention_mask") is not None):
                self.dense += 1
                return extra["original_block"](args)

            def sparse(h, rope_freqs, transformer_options):
                result = _attention(attn, h, rope_freqs, self.kernel, self.beta, prefix)
                if not self.calls:
                    print(f"[foxhunter base] Sol-Attn2 active: tokens={h.shape[0]}, prefix={prefix}, "
                          f"beta={self.beta:g}", flush=True)
                self.calls += 1
                return result

            return extra["original_block"]({**args, "attention": sparse})
        return apply

    def cleanup(self, _model):
        if self.calls or self.dense:
            print(f"[foxhunter base] Sol-Attn2 calls={self.calls}, original={self.dense}", flush=True)
        self.calls = self.dense = 0
