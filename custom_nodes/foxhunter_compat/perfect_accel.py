"""04-only, per-H3-block attention routing for full-context Quality passes."""
from collections import Counter
from math import isclose

from .perfect_attention import FoxHunterLoopAttention
from .perfect_speed import FoxHunterLoopFinishPlan as Plan

PROTECTED = frozenset({45, 48, 49})  # zero-based indices in the 50-block H3 DiT


class FoxHunterFinishAttention:
    CATEGORY = "FoxHunter/loop"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "policy": ("FOX_FINISH_POLICY",)}}

    def patch(self, model, policy):
        if policy.mode not in (Plan.ACCELERATED, Plan.HYBRID):
            return FoxHunterLoopAttention().patch(model, policy.sparse)
        return (_patch_quality(model, policy),)


def _patch_quality(model, policy):
    def bypass(reason):
        print(f"[foxhunter 04] {policy.mode} bypass: {reason}; using original Quality attention", flush=True)
        return model

    device = model.load_device
    if device.type != "cuda":
        return bypass(f"not CUDA ({device})")
    opts = model.model_options["transformer_options"]
    if opts.get("patches_replace", {}).get("dit") or "optimized_attention_override" in opts:
        return bypass("existing attention patch")
    try:
        import comfy_kitchen as ck
        from comfy.ldm.minimax.model import MiniMaxH3Model
        from comfy.ldm.modules.attention import get_attention_function
        from comfy.patcher_extension import CallbacksMP, WrappersMP
        from comfy_extras import nodes_sparse_attention as sol
    except (ImportError, OSError) as error:
        return bypass(error)
    if model.get_wrappers(WrappersMP.APPLY_MODEL, "torch.compile"):
        return bypass("compiled model with dynamic block hooks")
    # CK's standalone int8 probe only checks SM + extension, not whether
    # Comfy disabled its CUDA backend (notably on the cu128 image).
    if not ck.registry.is_available("cuda"):
        return bypass("Comfy Kitchen CUDA backend disabled")
    dit = model.get_model_object("diffusion_model")
    if not isinstance(dit, MiniMaxH3Model) or len(dit.blocks) != 50:
        return bypass("expected a 50-block MiniMax H3")
    hybrid = policy.mode == Plan.HYBRID
    available = getattr(ck, "sol_attn_is_available" if hybrid else "int8_attention_is_available", None)
    if not available or not available(device):
        return bypass(f"no compiled kernel for {device}")
    kitchen = get_attention_function("comfy_kitchen_int8", None)
    if not hybrid and not callable(getattr(kitchen, "container_function", None)):
        return bypass("CK INT8 attention not registered")

    route = _Route(policy, get_attention_function("pytorch"), kitchen, sol)
    clone = model.clone()
    for i, block in enumerate(dit.blocks):
        clone.set_model_patch_replace(route.block(i, block.attn), "dit", "double_block", i)
    clone.add_callback_with_key(CallbacksMP.ON_CLEANUP, "foxhunter_04_quality", route.cleanup)
    print(f"[foxhunter 04] {policy.mode} on {device}; protected=45,48,49; sigma={policy.sigma:g}", flush=True)
    return clone


def _middle(sigma, start):
    # The 4-step Euler schedule is linear in actual sigma, NOT in the
    # checkpoint's shifted percent_to_sigma. Permit float32 rounding only.
    return any(isclose(sigma, start * f, rel_tol=1e-5) for f in (.75, .5))


class _Route:
    """One cloned finish model. Neither the text refiner nor pass one is patched."""

    def __init__(self, policy, pytorch, kitchen, sol):
        self.policy, self.sol = policy, sol
        self.counts = Counter()
        self.patch = None
        if policy.mode == Plan.HYBRID:
            # Use only core's H3 producer. A global sparse override would also
            # intercept ordinary dense calls and could affect the text refiner.
            self.patch = sol.SparseAttnPatch(
                tau=1.0, topk_ratio=0., vsa=False, sigma_start=1., sigma_end=0.,
                min_tokens=12288, dense_blocks=PROTECTED, sink_conditioning="exact_kv_and_rows",
                extra_tokens=256, verbose=False)

        def dense(_original, *args, **kwargs):
            result = pytorch(*args, **kwargs)
            self.counts["sdpa"] += 1
            return result

        def fast(_original, *args, **kwargs):
            # An unrecognised non-container caller must not enter the CK path.
            return dense(_original, *args, **kwargs)

        def containers(q, k, v, *args, **kwargs):
            # Long sequences can overflow a kernel's signed 32-bit strides.
            # Check before consuming Comfy's single-owner fused QKV views.
            if any(max(t.stride()) > 2**31 - 1 or t.shape[-2] * t.stride(-2) > 2**31 - 1
                   for t in (q.peek(), k.peek(), v.peek())):
                return dense(None, q.take(), k.take(), v.take(), *args, **kwargs)
            result = kitchen.container_function(q, k, v, *args, **kwargs)
            self.counts["ck"] += 1
            return result

        fast.container_function = containers
        self.dense, self.fast = dense, fast

    def block(self, index, attn):
        import torch

        def sparse(h, rope_freqs, transformer_options):
            result = self.sol.h3_sparse_attention(attn, h, rope_freqs, transformer_options, self.patch, index)
            self.counts["sol"] += 1
            return result

        def apply(args, extra):
            opts = args["transformer_options"]
            img = args["img"]
            eligible = (index not in PROTECTED and img.dtype == torch.bfloat16
                        and img.device.type == "cuda" and attn.head_dim == 128)
            if self.patch is not None:
                # The H3 block loop shares one per-forward options dict. Read
                # the CUDA scalar once, not once for every attention layer.
                if index == 0:
                    sigmas = opts.get("sigmas")
                    opts["foxhunter_04_sigma"] = float(sigmas[0]) if sigmas is not None else -1.
                sigma = opts.get("foxhunter_04_sigma", -1.)
                if (eligible and _middle(sigma, self.policy.sigma) and
                        self.sol.h3_eligible(attn, img, args["rope_freqs"], {**opts, "sigmas": (sigma,)},
                                             self.patch, index)):
                    return extra["original_block"]({**args, "attention": sparse})
            backend = self.fast if eligible and self.patch is None else self.dense
            local = {**opts, "optimized_attention_override": backend}
            return extra["original_block"]({**args, "transformer_options": local})
        return apply

    def cleanup(self, _model):
        if self.counts:
            print(f"[foxhunter 04] attention calls: CK_INT8={self.counts['ck']} "
                  f"Sol={self.counts['sol']} PyTorch={self.counts['sdpa']}", flush=True)
        self.counts.clear()
        if self.patch is not None:
            self.patch.reset()  # never reuse the preceding window's kmean/vscale
