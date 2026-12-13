"""Bounded stage-two noise, independent of the stage-one sigma shift."""


class FoxHunterRefineSigmas:
    CATEGORY = "FoxHunter/upscale"
    RETURN_TYPES = ("SIGMAS",)
    FUNCTION = "schedule"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),  # keep the existing subgraph input contract
            "steps": ("INT", {"default": 4, "min": 1, "max": 32}),
            "denoise": ("FLOAT", {"default": 0.35, "min": 0.02, "max": 0.50, "step": 0.01,
                                  "tooltip": "Actual starting sigma, not a fraction of a shifted schedule."}),
        }}

    def schedule(self, model, steps, denoise):
        import torch
        if not 0.02 <= denoise <= 0.50 or not 1 <= steps <= 32:
            raise ValueError("Upscale: sigma 0.02–0.50, steps 1–32")
        return (torch.linspace(denoise, 0, steps + 1, dtype=torch.float32, device="cpu"),)


class FoxHunterUpscaleChoice:
    CATEGORY = "FoxHunter/upscale"
    RETURN_TYPES = ("FOX_UPSCALE",)
    FUNCTION = "choose"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"method": (["LBH 2D", "LBH 3D"],),
                             "sharpness_2d": ("INT", {"default": 1, "min": 1, "max": 6})}}

    def choose(self, method, sharpness_2d):
        return ((method, sharpness_2d),)


class FoxHunterUpscale:
    CATEGORY = "FoxHunter/upscale"
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "upscale"

    @classmethod
    def INPUT_TYPES(cls):
        dim = ("INT", {"default": 1280, "min": 32, "max": 8192, "step": 32})
        return {"required": {"model": ("FOX_UPSCALE",), "samples": ("LATENT",),
                             "width": dim, "height": dim}}

    def upscale(self, model, samples, width, height):
        method, sharpness = model
        if method == "LBH 3D":
            from comfy_extras.nodes_hunyuan import LatentUpscaleModelLoader
            from comfy_extras.nodes_minimax_h3 import MiniMaxH3LatentUpscaleWithModel
            weights = LatentUpscaleModelLoader.execute(
                "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors")[0]
            return (MiniMaxH3LatentUpscaleWithModel.execute(weights, samples, width, height)[0],)

        import torch
        import comfy.model_management as mm
        from .lbh_2d import MinimaxH3LatentUpscalerNode2D
        av = samples["samples"]
        video, audio = av.tensors
        device = mm.get_torch_device()
        if device.type == "cuda":
            mm.free_memory(4 * 1024**3, device)
        scaled = MinimaxH3LatentUpscalerNode2D.execute(
            latent={"samples": video}, model_name="minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors",
            mode={"mode": "target dimensions", "width": width, "height": height},
            align=32, force_unload=True, device=device.type,
            precision="bf16" if device.type == "cuda" else "fp32", sharpness=sharpness,
            temporal_chunking={"temporal_chunking": "chunked", "chunk_frames": 8},
        )[0]["samples"]
        if device.type == "cuda":
            torch.cuda.synchronize(device)  # LBH returns a non-blocking CPU copy
        if scaled.shape != (*video.shape[:3], height // 16, width // 16) or not torch.isfinite(scaled).all():
            raise ValueError("Invalid LBH 2D result. Try LBH 3D.")
        out = dict(samples, samples=type(av)([scaled.to(video), audio]))
        out.pop("noise_mask", None)
        return (out,)
