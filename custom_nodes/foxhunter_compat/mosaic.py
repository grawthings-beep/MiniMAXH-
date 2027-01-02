"""Final RGB post-processing only. Run inference in a short-lived isolated worker."""
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


@dataclass(frozen=True)
class Policy:
    mode: str = "OFF"
    coverage_preset: str = "JUST"
    confidence: float = .30
    iou_threshold: float = .50
    block_size: int = 20
    max_gap_frames: int = 3
    device: str = "auto"

    def __post_init__(self):
        if (self.mode not in ("OFF", "Fast", "Precision", "Ultra")
                or self.coverage_preset not in ("JUST", "WIDE", "SAFE")
                or self.device not in ("auto", "cpu")
                or not (.05 <= self.confidence <= .95 and .05 <= self.iou_threshold <= .95)
                or not (0 <= self.block_size <= 128 and 0 <= self.max_gap_frames <= 24)):
            raise ValueError("AutoMosaic: invalid settings")
        if self.device == "cpu" and self.mode in ("Precision", "Ultra"):
            raise ValueError("SAM 3.1 requires CUDA: choose auto or use Fast for CPU.")


class FoxHunterMosaicSettings:
    CATEGORY = "FoxHunter/mosaic"
    FUNCTION = "settings"
    RETURN_TYPES = ("FOX_MOSAIC",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mode": (["OFF", "Fast", "Precision", "Ultra"], {"tooltip":
                "Fast: YOLO / Precision: + SAM 3.1 / Ultra: + 局所再検査・双方向照合。全件検出ゼロの場合は保存停止。"}),
            "coverage_preset": (["JUST", "WIDE", "SAFE"],),
            "confidence": ("FLOAT", {"default": .30, "min": .05, "max": .95, "step": .01}),
            "iou_threshold": ("FLOAT", {"default": .50, "min": .05, "max": .95, "step": .01}),
            "block_size": ("INT", {"default": 20, "min": 0, "max": 128, "tooltip": "0 = 短辺 / 50、最小10px"}),
            "max_gap_frames": ("INT", {"default": 3, "min": 0, "max": 24}),
            "device": (["auto", "cpu"], {"tooltip": "CPU専用はFastのみ。SAM 3.1はCUDA必須。"}),
        }}

    def settings(self, **kwargs):
        return (Policy(**kwargs),)


def _check():
    try:
        from comfy import model_management
    except ImportError:
        return
    model_management.throw_exception_if_processing_interrupted()


def _run(directory, config, mosaic):
    import torch
    if mosaic.device == "auto" and torch.cuda.is_available():
        from comfy import model_management as mm
        device = mm.get_torch_device()
        if device.type == "cuda":
            if mosaic.mode != "Fast":
                mm.unload_all_models()
                mm.soft_empty_cache()
            config["cuda_index"] = device.index if device.index is not None else torch.cuda.current_device()
    (directory / "request.json").write_text(json.dumps(config), encoding="utf-8")
    worker = Path(__file__).with_name("mosaic_worker.py")
    env = dict(os.environ, YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true",
               PYTHONPATH="/opt/fox-mosaic", RANK="0", LOCAL_RANK="0", WORLD_SIZE="1",
               YOLO_CONFIG_DIR=str(directory / "yolo"), PYTHONNOUSERSITE="1")
    with subprocess.Popen([sys.executable, "-s", str(worker), str(directory)], env=env) as proc:
        try:
            while proc.poll() is None:
                _check()
                try:
                    proc.wait(timeout=.5)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        if proc.returncode:
            error = directory / "error.txt"
            raise RuntimeError(error.read_text(encoding="utf-8") if error.exists()
                               else f"AutoMosaic worker stopped ({proc.returncode}); check RAM and VRAM.")
    return (directory / "report.txt").read_text(encoding="utf-8")


def process_frames(frames, count, mosaic, *, loop, emit):
    """Disk-backed RGB avoids retaining a long input + output + masks in system RAM."""
    import numpy as np
    if count < 1 or mosaic.mode == "OFF":
        raise ValueError("AutoMosaic: enable processing and supply a non-empty clip")
    with tempfile.TemporaryDirectory(prefix="fox-mosaic-") as tmp:
        directory = Path(tmp)
        path = directory / "frames.rgb"
        seen = 0
        with path.open("wb") as stream:
            for frame in frames:
                _check()
                if not seen:
                    shape = frame.shape
                    if len(shape) != 3 or shape[-1] != 3:
                        raise ValueError("AutoMosaic requires RGB video")
                    if math.prod(shape) * count > shutil.disk_usage(tmp).free:
                        raise RuntimeError("AutoMosaic: insufficient temporary disk for RGB frames")
                if frame.shape != shape or frame.dtype != np.uint8 or seen >= count:
                    raise ValueError("AutoMosaic: unexpected RGB format or extra frames")
                stream.write(np.ascontiguousarray(frame))
                seen += 1
        if seen != count:
            raise ValueError(f"AutoMosaic: expected {count} frames, got {seen}")
        report = _run(directory, dict(policy=asdict(mosaic), loop=bool(loop), count=count, shape=shape), mosaic)
        with path.open("rb") as stream:
            for _ in range(count):
                _check()
                emit(np.fromfile(stream, dtype=np.uint8, count=math.prod(shape)).reshape(shape))
        print(report, flush=True)
        return report


class FoxHunterMosaic:
    CATEGORY = "FoxHunter/mosaic"
    RETURN_TYPES = ("IMAGE", "STRING")
    FUNCTION = "apply"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "mosaic": ("FOX_MOSAIC",),
                             "loop": ("BOOLEAN", {"default": False})}}

    def apply(self, images, mosaic, loop=False):
        if mosaic.mode == "OFF":
            return images, "AutoMosaic OFF"
        import torch
        if tuple(images.shape) == (2, 32, 32, 3) and not torch.count_nonzero(images):
            return images, f"AutoMosaic {mosaic.mode} · 00 preview only (empty final)"
        if images.ndim != 4 or images.shape[-1] < 3:
            raise ValueError("Expected RGB images")
        def rgb(frame):
            return frame[..., :3].detach().to("cpu", torch.float32).clamp(0, 1).mul_(255).round_().byte()
        result = torch.empty_like(images, device="cpu")
        indices = iter(range(len(images)))

        def emit(frame):
            i = next(indices)
            src = images[i].detach().cpu()
            result[i].copy_(src)
            value = torch.from_numpy(frame)
            changed = (value != rgb(src)).any(-1)
            result[i, ..., :3][changed] = value[changed].to(result.dtype) / 255.

        report = process_frames((rgb(f).numpy() for f in images), len(images), mosaic, loop=loop, emit=emit)
        return result, report


class FoxHunterMosaicPreview:
    CATEGORY = "FoxHunter/mosaic"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "preview"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",)}}

    def preview(self, images):
        from .perfect_finish import _preview
        return (_preview(images),)
