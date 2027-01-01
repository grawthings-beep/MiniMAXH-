"""04: keep finish settings downstream of the completed 24 fps loop."""
from typing import NamedTuple

from .refine import FoxHunterRefineSigmas


class FoxHunterLoopPreset:
    STANDARD = "Standard / 標準 · 2 steps"
    FAST = "Fast / 高速 · 拡大のみ"
    QUALITY = "Quality / 最高画質 · 4 steps"
    PRESETS = (STANDARD, FAST, QUALITY)
    CATEGORY = "FoxHunter/loop"
    RETURN_TYPES = ("SIGMAS", "BOOLEAN", "BOOLEAN", "BOOLEAN")
    RETURN_NAMES = ("sigmas", "refine", "compact", "use_sparse")
    FUNCTION = "choose"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "preset": (list(cls.PRESETS), {"tooltip": "元絵・尺・音声は共通。変更するのは2倍仕上げのみ。"}),
            "sparse": ("BOOLEAN", {"default": True, "tooltip": "標準の再描画のみ。非対応GPUでは通常のAttentionに戻ります。"}),
            "denoise": ("FLOAT", {"default": 0.25, "min": 0.02, "max": 0.50, "step": 0.01,
                                  "tooltip": "再描画の開始σ。顔が変わるときは0.20を試してください。"}),
        }}

    def choose(self, preset, sparse=True, denoise=0.25):
        if preset not in self.PRESETS:
            raise ValueError(f"Unknown 04 finish preset: {preset}")
        quality = preset == self.QUALITY
        # A valid schedule remains connected for ComfyUI; Fast skips the
        # entire resampling branch, including noise creation and audio VAE.
        sigmas, = FoxHunterRefineSigmas().schedule(None, 4 if quality else 2, denoise)
        return sigmas, preset != self.FAST, not quality, sparse and preset == self.STANDARD


class FinishPolicy(NamedTuple):
    mode: str
    sparse: bool
    sigma: float


class FoxHunterLoopFinishPlan(FoxHunterLoopPreset):
    """New schema: old saved presets have no wire for a mixed attention policy."""
    ACCELERATED = "Quality Accelerated / 4 steps · CK INT8"
    HYBRID = "Quality Hybrid / 4 steps · Sol 2+3"
    PRESETS = (*FoxHunterLoopPreset.PRESETS, ACCELERATED, HYBRID)
    RETURN_TYPES = ("SIGMAS", "BOOLEAN", "BOOLEAN", "FOX_FINISH_POLICY", "BOOLEAN")
    RETURN_NAMES = ("sigmas", "refine", "compact", "attention", "optimized")

    def choose(self, preset, sparse=True, denoise=0.25):
        optimized = preset in (self.ACCELERATED, self.HYBRID)
        # Both optimized modes retain Quality's full windows, overlap and schedule.
        sigmas, refine, compact, standard_sparse = super().choose(
            self.QUALITY if optimized else preset, sparse, denoise)
        return sigmas, refine, compact, FinishPolicy(preset, standard_sparse, denoise), optimized


def window_plan(frames, compact=False):
    """(origin, padded length, kept length) on the cyclic H3 (17k+5) grid.

    Compact mode balances up to four 17-frame blocks per window. The last
    hop alone absorbs off-grid lengths, keeping all noise origins aligned.
    Quality and legacy graphs retain the previous three-block partition.
    """
    if frames < 17:
        raise ValueError("04: at least 17 frames required.")
    block = 17
    pos = 0
    plan = []
    while pos < frames:
        left = frames - pos
        if compact:
            count = (left + 4 * block - 1) // (4 * block)
            hop = left if count == 1 else block * ((left // block + count - 1) // count)
        else:
            hop = 3 * block if left >= 4 * block else left
        kept = hop + block
        length = ((kept + block - 1) // block + 2) * block + 5
        plan.append((pos - 3 * block, length, kept))
        pos += hop
    return plan
