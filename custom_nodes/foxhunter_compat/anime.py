"""Canvas and optional motion-repair branch for FoxHunter 03."""
import math


class FoxHunterAnimeCanvas:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "megapixels": ("FLOAT", {"default": 0.5, "min": 0.2, "max": 1.5, "step": 0.05}),
            "seconds": ("INT", {"default": 5, "min": 4, "max": 15}),
        }}

    RETURN_TYPES = ("INT", "INT", "INT")
    RETURN_NAMES = ("width", "height", "length")
    CATEGORY = "FoxHunter/Anime"
    FUNCTION = "size"

    def size(self, image, megapixels, seconds):
        h, w = image.shape[1:3]
        if min(h, w) <= 0 or max(h, w) > 4 * min(h, w):
            raise ValueError("Use a reference with aspect ratio between 1:4 and 4:1")
        # Choose the pair together: independent rounding visibly stretches
        # portrait faces. Prefer a close aspect without exceeding the MP budget.
        budget = megapixels * 1_000_000 / (32 * 32)
        ratio = w / h
        cols, rows = round(math.sqrt(budget * ratio)), round(math.sqrt(budget / ratio))
        options = ((a, b) for a in range(cols-2, cols+3) for b in range(rows-2, rows+3)
                   if a * b <= budget)
        x, y = min(options, key=lambda p: 3 * abs(math.log(p[0] / p[1] / ratio)) + 1 - p[0] * p[1] / budget)
        # H3's temporal packing is 5 + 17n frames (124 at approximately 5 s).
        return x * 32, y * 32, 5 + 17 * round((24 * seconds - 5) / 17)


class FoxHunterDeropeSwitch:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"baseline": ("IMAGE",), "enhanced": ("IMAGE", {"lazy": True}),
                             "enabled": ("BOOLEAN", {"default": False})}}

    RETURN_TYPES = ("IMAGE",)
    CATEGORY = "FoxHunter/Anime"
    FUNCTION = "select"

    def check_lazy_status(self, enabled, baseline, enhanced=None):
        return ["enhanced"] if enabled and enhanced is None else []

    def select(self, enabled, baseline, enhanced=None):
        if not enabled:
            return (baseline,)
        if enhanced is None or enhanced.shape != baseline.shape:
            raise ValueError("FastDerope changed frame count or resolution; disable it to preserve sync")
        return (enhanced,)
