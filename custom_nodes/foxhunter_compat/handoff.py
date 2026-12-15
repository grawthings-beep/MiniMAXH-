"""Short, local, non-pickle handoffs between FoxHunter runs."""

from pathlib import Path
from uuid import uuid4
from datetime import datetime


# MiniMax H3: 5 + 2*17 frames at 24fps, 2 + 2*5 video tokens, 40Hz audio.
FRAMES, V, A = 39, 12, 65


def directory():
    import folder_paths
    return Path(folder_paths.get_output_directory()) / "FoxHunter" / "Handoff"


def options():
    return ["MP4", *sorted((p.name for p in directory().glob("*.safetensors")), reverse=True)]


def save_tail(samples, label):
    from safetensors.torch import save_file
    v, a = samples["samples"].tensors
    if v.size(2) < V or a.size(-1) < A:
        return
    root = directory()
    root.mkdir(parents=True, exist_ok=True)
    name = f"{datetime.now():%Y%m%d_%H%M%S}_{label}_{v.size(-1)*16}x{v.size(-2)*16}_{uuid4().hex[:10]}"
    path = root / (name + ".safetensors")
    tmp = path.with_suffix(".part")
    try:
        save_file({"video": v[:, :, -V:].detach().cpu().contiguous(),
                   "audio": a[..., -A:].detach().cpu().contiguous()}, str(tmp))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"[foxhunter] 39-frame handoff: {path.name}", flush=True)
    return path.name


def read_tail(name, *, dimensions_only=False):
    from safetensors import safe_open
    root = directory().resolve()
    path = (root / name).resolve()
    if (path.parent != root or name != path.name or path.suffix != ".safetensors"
            or not path.is_file() or path.stat().st_size > 48 * 1024**2):
        raise ValueError("Handoffがありません。再読込して選び直すか MP4 を選択してください。")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        shape = f.get_slice("video").get_shape()
        if (len(shape) != 5 or shape[:3] != [1, 24, V]
                or f.get_slice("audio").get_shape() != [1, 32, 2, A]):
            raise ValueError("Invalid H3 AV handoff")
        if dimensions_only:
            return shape[4]*16, shape[3]*16
        return f.get_tensor("video"), f.get_tensor("audio")


def freeze_prefix(latent, video, audio):
    import torch
    av = latent["samples"]
    v, a = (x.clone() for x in av.tensors)
    vm, am = torch.ones_like(v[:, :1]), torch.ones_like(a[:, :1])
    if (v.size(2) <= V or a.size(-1) <= A or video.shape != v[:, :, :V].shape
            or (audio is not None and audio.shape != a[..., :A].shape)):
        raise ValueError("39-frame AV prefix shape mismatch. Use the matching Handoff or MP4.")
    v[:, :, :V].copy_(video)
    vm[:, :, :V] = 0
    if audio is not None:
        a[..., :A].copy_(audio)
        am[..., :A] = 0
    return dict(latent, samples=type(av)([v, a]), noise_mask=type(av)([vm, am]))


class FoxHunterSaveTail:
    CATEGORY = "FoxHunter/extend"
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "tap"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "enabled": ("BOOLEAN", {"default": True}),
                             "label": (["Preview1", "Preview2", "Preview3", "Final", "Single"],)}}

    def tap(self, samples, enabled, label):
        if enabled:
            save_tail(samples, label)
        return (samples,)


class FoxHunterMotionContext:
    CATEGORY = "FoxHunter/extend"
    RETURN_TYPES = ("CONDITIONING", "LATENT")
    FUNCTION = "apply_context"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"positive": ("CONDITIONING",), "latent": ("LATENT",),
                             "vae": ("VAE",), "audio_vae": ("VAE",), "image": ("IMAGE",),
                             "source": ("FOX_SOURCE",)}, "optional": {"audio": ("AUDIO",)}}

    def apply_context(self, positive, latent, vae, audio_vae, image, source, audio=None):
        if source.handoff != "MP4" and source.method == "MASK_39":
            video_z, audio_z = read_tail(source.handoff)
            if video_z.shape[-2:] == latent["samples"].tensors[0].shape[-2:]:
                return positive, freeze_prefix(latent, video_z, audio_z)
            print("[FoxHunter] Handoff dimensions differ for this pass; using MP4 tail", flush=True)
        if image is None:
            # Rebuild the guide at the actual second-pass size. Reusing the
            # first-pass keyframe or noise_mask would carry the wrong grid.
            import torch
            from .extend import read_video
            h, w = latent["samples"].tensors[0].shape[-2:]
            pixels = read_video(source, w * 16, h * 16, count=source.overlap, end=source.frames)
            image = torch.from_numpy(pixels.copy()).float().div_(255)
        if source.method == "GUIDE":
            from comfy_extras.nodes_minimax_h3 import MiniMaxH3AddGuide
            guided = MiniMaxH3AddGuide.execute(positive, latent, 0, vae, audio_vae, image, audio)
            return guided[0], latent
        from comfy_extras.nodes_minimax_h3 import _encode_ref_audio
        video_z = vae.encode(image[..., :3])
        audio_z = _encode_ref_audio(audio_vae, audio)[0] if audio is not None else None
        return positive, freeze_prefix(latent, video_z, audio_z)


class FoxHunterRefineContext(FoxHunterMotionContext):
    FUNCTION = "refine_context"

    @classmethod
    def INPUT_TYPES(cls):
        ports = super().INPUT_TYPES()
        del ports["required"]["image"]
        return ports

    def refine_context(self, positive, latent, vae, audio_vae, source, audio=None):
        clean = dict(latent)
        clean.pop("noise_mask", None)
        return self.apply_context(positive, clean, vae, audio_vae, None, source, audio)
