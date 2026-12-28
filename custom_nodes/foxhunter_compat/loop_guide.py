"""Opt-in first/last image conditioning for FoxHunter 00."""


class FoxHunterLoopToggle:
    CATEGORY = "FoxHunter/loop"
    RETURN_TYPES = ("BOOLEAN",)
    RETURN_NAMES = ("loop",)
    FUNCTION = "toggle"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"enabled": ("BOOLEAN", {
            "default": False, "label_on": "ON", "label_off": "OFF",
            "tooltip": "Normalモードで画像1枚を両端に指定。手動のFIRST/LASTより優先し、音の境目も処理します。",
        })}}

    def toggle(self, enabled):
        return (enabled,)


class FoxHunterLoopGuide:
    CATEGORY = "FoxHunter/loop"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("positive",)
    FUNCTION = "guide"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "positive": ("CONDITIONING",),
            "latent": ("LATENT", {"lazy": True}),
            "vae": ("VAE", {"lazy": True}),
            "enabled": ("BOOLEAN", {"forceInput": True}),
        }, "optional": {
            "image": ("IMAGE", {"lazy": True}),
            "normal": ("CONDITIONING", {"lazy": True}),
        }}

    def check_lazy_status(self, enabled, **ports):
        # Do not evaluate the old Picture 2 path in LOOP or the upscale
        # latent in normal mode. Batch prompts never connect 'normal'.
        wanted = ("image", "latent", "vae") if enabled else ("normal",)
        return [key for key in wanted if key in ports and ports[key] is None]

    def guide(self, positive, latent, vae, enabled, image=None, normal=None):
        if not enabled:
            return (normal if normal is not None else positive,)
        if image is None or image.shape[0] == 0:
            raise ValueError("Seamless Loop: Media Loader の Picture 1 に画像を1枚入れてください。")
        if positive[0][1].get("minimax_keyframes"):
            raise ValueError("Seamless Loop: Video Continuation をOFFにして Normal で実行してください。")

        import node_helpers
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3AddGuide

        # Let pinned H3 resolve -1 from its real temporal grid and resize
        # the original image to this pass. Encode only once per resolution.
        guided = MiniMaxH3AddGuide.execute(positive=positive, latent=latent,
                                           frame_idx=-1, vae=vae, image=image[:1])[0]
        last = guided[0][1]["minimax_keyframes"][-1]
        first = dict(last, resolved_frame_index=0)
        return (node_helpers.conditioning_set_values(positive, {"minimax_keyframes": [first, last]}),)
