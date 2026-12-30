"""04 C: keep darkshark's H3 time ring separate from B's padding nodes."""


def _time():
    # Both upstream plugins call their decoder MiniMaxH3LoopDecode. Import
    # the private module directly; never merge its mappings into ComfyUI.
    try:
        import foxhunter_time.comfyui_h3_loop_time as time
    except ModuleNotFoundError as exc:
        if exc.name not in ("foxhunter_time", "foxhunter_time.comfyui_h3_loop_time"):
            raise
        raise RuntimeError("04 C: Circular Time is missing. Rebuild the FoxHunter image.") from exc
    return time


class FoxHunterTimeEncoder:
    CATEGORY = "FoxHunter/loop"
    RETURN_TYPES = ("MODEL", "LATENT")
    RETURN_NAMES = ("model", "latent")
    FUNCTION = "apply"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "latent": ("LATENT",)}}

    def apply(self, model, latent):
        # The upstream encoder rejects masked bridge latents and returns a
        # cloned patcher plus the corresponding 17n-frame AV latent.
        patched, ring, _ = _time().MiniMaxH3LoopTime().apply(
            model, latent, method="circular", references="in step")
        return patched, ring


class FoxHunterTimeDecode:
    CATEGORY = "FoxHunter/loop"
    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("images", "audio")
    FUNCTION = "decode"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "vae": ("VAE",), "audio_vae": ("VAE",)}}

    def decode(self, samples, vae, audio_vae):
        return _time().MiniMaxH3LoopDecode().decode(samples, vae, audio_vae, plays=1)
