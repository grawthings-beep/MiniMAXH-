"""04: strengthen the native picture with an optional in-memory H3 RefMod."""
import sys


class FoxHunterPerfectReference:
    # A 2x2 latent patch is one H3 token. Limit the *extra* reference to 256
    # tokens without reducing the native image or running the VAE a second time.
    EDGE = 32
    CATEGORY = "FoxHunter/loop"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "apply"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "conditioning": ("CONDITIONING",),
            "enabled": ("BOOLEAN", {"default": True}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                   "tooltip": "RefMod retention. OFF / 0 keeps the original image reference only."}),
        }}

    def apply(self, conditioning, enabled, strength):
        if not enabled or strength == 0:
            return (conditioning,)
        if not 0 < strength <= 1:
            raise ValueError("04: RefMod strength must be between 0 and 1.")
        refs = conditioning[0][1].get("minimax_refs", []) if conditioning else []
        if len(refs) != 1 or refs[0].get("kind") != "image":
            raise ValueError("04: RefMod needs a single native image from MiniMaxH3ReferenceToVideo.")
        latent = refs[0].get("latent")
        if latent is None or len(latent.shape) != 5 or tuple(latent.shape[:3]) != (1, 24, 1):
            raise ValueError("04: Expected one MiniMax H3 image latent [1,24,1,H,W].")

        # ComfyUI registers custom nodes by dynamic module path. Resolve at
        # execution time so import order and the checkout folder name do not matter.
        import nodes
        apply = nodes.NODE_CLASS_MAPPINGS.get("MiniMaxH3RefModApply")
        if apply is None:
            raise RuntimeError("04: ComfyUI-MiniMaxH3Mod is missing. Install it or disable RefMod.")
        plugin = sys.modules[apply.__module__]
        h, w = latent.shape[-2:]
        edge = min(self.EDGE, max(h, w))
        gh, gw = plugin.aspect_grid(edge, edge, h / w)
        mod = plugin.H3RefMod(name="FoxHunter04", kind="image", source="image",
                              latent=plugin.pool_latent(latent, 1, gh, gw),
                              latent_h=gh, latent_w=gw)
        result = apply.execute(conditioning, [(mod, 1.0)], retention=strength,
                               max_total_tokens=(self.EDGE // 2) ** 2)
        return (result[0],)
