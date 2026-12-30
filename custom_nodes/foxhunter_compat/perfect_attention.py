"""Optional per-branch H3 sparse attention for FoxHunter 04."""


class FoxHunterLoopAttention:
    CATEGORY = "FoxHunter/loop"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "enabled": ("BOOLEAN", {"default": False, "tooltip":
                        "Sol-Attn。元絵・テキスト・音声を保護。非対応GPUは通常のAttentionを使用。"}),
        }}

    def patch(self, model, enabled):
        if not enabled:
            return (model,)

        def bypass(reason):
            print(f"[foxhunter 04] Sparse bypass: {reason}. Using the original model.", flush=True)
            return (model,)

        device = model.load_device
        if device.type != "cuda":
            return bypass(f"not CUDA ({device})")
        # Core replaces all H3 double_block entries. Never silently overwrite
        # an unrelated patch, or apply a second sparse patch to an existing one.
        options = model.model_options["transformer_options"]
        if options.get("patches_replace", {}).get("dit"):
            return bypass("existing DiT block replacement")
        try:
            import comfy_kitchen as ck
            from comfy_extras.nodes_sparse_attention import BlockSparseAttention
        except (ImportError, OSError) as error:
            return bypass(f"sparse backend unavailable: {error}")

        # The pinned Kitchen checks the compiled extension, backend registry
        # and SM capability for this exact device. Do not gate by GPU name.
        available = getattr(ck, "sol_attn_is_available", None)
        if not available or not available(device):
            return bypass(f"no compiled Sol-Attn kernel for {device}")

        # Unlike SLA/VSA, Sol-Attn does not require specifically trained
        # weights. The native node clones the patcher; exact sinks preserve
        # the text, picture/RefMod and audio prefix, plus dense audio queries.
        result = BlockSparseAttention.execute(
            model, selection={"selection": "sol-attn", "tau": 1.3},
            start_percent=0.2, end_percent=1.0, dense_blocks="", min_tokens=12288,
            extra_tokens=256, sink_conditioning="exact_kv_and_rows", verbose=True)
        print(f"[foxhunter 04] Sol-Attn enabled for eligible layers on {device}; "
              "see BlockSparseAttention for per-shape routing.", flush=True)
        return (result[0],)
