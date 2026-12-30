"""Shared, non-periodic picture conditioning and finishing for 00 and 01."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class LinearSettings:
    enabled: bool
    ref_strength: float
    max_mp: float
    sparse: bool


class FoxHunterLinearProfile:
    CATEGORY = "FoxHunter/quality"
    FUNCTION = "settings"
    RETURN_TYPES = ("FOX_LINEAR",)
    RETURN_NAMES = ("profile",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "enabled": ("BOOLEAN", {"default": True, "label_on": "HQ", "label_off": "Legacy",
                                    "tooltip": "HQ: 自動RefMod＋分割LBH 3D、映像だけ2step σ0.25。OFF: 従来の設定。"}),
            "ref_strength": ("FLOAT", {"default": 1., "min": 0., "max": 1., "step": .05,
                                       "tooltip": "元絵の自動RefMod強度。0で通常の画像参照のみ。"}),
            "max_mp": ("FLOAT", {"default": 2.6, "min": .1, "max": 4., "step": .05,
                                 "tooltip": "HQのAI拡大上限。00は縦横2倍まで、01は元動画サイズまで。"}),
            "sparse": ("BOOLEAN", {"default": True, "tooltip": "HQ仕上げのSol-Attn。非対応時は通常のAttention。"}),
        }, "optional": {"loop": ("BOOLEAN", {"forceInput": True})}}

    def settings(self, enabled, ref_strength, max_mp, sparse, loop=False):
        # The separate first/last guide route in 00 needs its own keyframes.
        return (LinearSettings(enabled and not loop, ref_strength, max_mp, sparse),)


class FoxHunterLinearReference:
    CATEGORY = "FoxHunter/quality"
    FUNCTION = "reference"
    RETURN_TYPES = ("CONDITIONING",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"positive": ("CONDITIONING",), "profile": ("FOX_LINEAR",),
                             "picture": (["Picture 1", "Picture 2"],)}}

    def reference(self, positive, profile, picture):
        if not profile.enabled:
            return (positive,)
        from .linear_reference import apply_reference
        return (apply_reference(positive, profile.ref_strength, 1 if picture == "Picture 2" else 0),)


def double_size(width, height, max_mp):
    scale = max(1., min(2., math.sqrt(max_mp * 1e6 / (width * height))))
    return tuple(max(d, round(d * scale / 32) * 32) for d in (width, height))


class FoxHunterLinearFinish:
    """Use only the selected branch. Legacy LBH / sampler must not run in HQ."""
    CATEGORY = "FoxHunter/quality"
    FUNCTION = "finish"
    RETURN_TYPES = ("LATENT",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "profile": ("FOX_LINEAR",),
            "legacy": ("LATENT", {"lazy": True}),
            "baseline": ("LATENT", {"lazy": True}),
            "model": ("MODEL", {"lazy": True}),
            "positive": ("CONDITIONING", {"lazy": True}),
            "vae": ("VAE", {"lazy": True}),
            "noise": ("NOISE", {"lazy": True}),
        }, "optional": {
            "source": ("FOX_SOURCE",),
            "width": ("INT", {"forceInput": True}),
            "height": ("INT", {"forceInput": True}),
        }}

    def check_lazy_status(self, profile, **inputs):
        keys = ("baseline", "model", "positive", "vae", "noise") if profile.enabled else ("legacy",)
        return [k for k in keys if inputs.get(k) is None]

    def finish(self, profile, legacy, baseline, model, positive, vae, noise,
               source=None, width=None, height=None):
        if not profile.enabled:
            return (legacy,)
        from comfy_extras.nodes_custom_sampler import BasicGuider, KSamplerSelect
        from .linear_detail import finish_linear
        from .perfect_attention import FoxHunterLoopAttention
        from .refine import FoxHunterRefineSigmas

        video, audio = baseline["samples"].tensors
        h, w = (d * 16 for d in video.shape[-2:])
        if source is None:
            width, height = double_size(w, h, profile.max_mp)
        elif not width or not height:
            raise ValueError("01 HQ needs the target dimensions from ExtendPlan.")
        if (w, h) == (width, height):
            return (baseline,)
        # Local windows must not replay absolute first-frame anchors. Their
        # only temporal context is the sampled motion and (01) source prefix.
        clean = [[emb, {k: v for k, v in meta.items() if k != "minimax_keyframes"}]
                 for emb, meta in positive]
        model, = FoxHunterLoopAttention().patch(model, profile.sparse)
        guider = BasicGuider.execute(model, clean)[0]
        sampler = KSamplerSelect.execute("euler")[0]
        sigmas, = FoxHunterRefineSigmas().schedule(None, 2, .25)
        print(f"[FoxHunter HQ] {w}x{h} -> {width}x{height}, LBH 3D / 2 steps / audio frozen", flush=True)
        result = finish_linear(baseline, width, height, vae, noise, guider, sampler, sigmas, source=source)
        after, sound = result["samples"].tensors
        if after.shape != (*video.shape[:3], height // 16, width // 16) or sound.shape != audio.shape:
            raise ValueError("HQ finish changed video geometry or audio length.")
        return (dict(result, foxhunter_hq=True),)


class FoxHunterLinearDecode:
    CATEGORY = "FoxHunter/quality"
    FUNCTION = "decode"
    RETURN_TYPES = ("IMAGE",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "vae": ("VAE",)}}

    def decode(self, samples, vae):
        if samples.get("foxhunter_hq"):
            from .linear_detail import decode_linear
            return (decode_linear(samples, vae),)
        from nodes import VAEDecode
        return VAEDecode().decode(vae, samples)
