"""Local-only mosaic subprocess. Keep YOLO/SAM dependencies out of ComfyUI."""
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .mosaic import Policy
    from .mosaic_detect import Detector, render
    from .mosaic_track import build_tracks, fill_track, match
    from .mosaic_sam import load_tracker, refine_track
else:
    from mosaic import Policy
    from mosaic_detect import Detector, render
    from mosaic_track import build_tracks, fill_track, match
    from mosaic_sam import load_tracker, refine_track


class MosaicError(RuntimeError):
    """User-facing error without URLs, filenames or credentials."""


def process(frames, settings, loop, detector, tracker_factory):
    size = {"Fast": 640, "Precision": 960, "Ultra": 1280}[settings.mode]
    count = len(frames)
    detected = []
    for i, frame in enumerate(frames):
        if i % 50 == 0:
            print(f"[mosaic] {settings.mode} YOLO11-seg {i+1}/{count}", flush=True)
        detected.append(detector.detect(frame, size))
    found = sum(bool(d) for d in detected)
    if not found:
        raise MosaicError("AutoMosaic: 対象の検出が全フレームでゼロです。未処理の動画は保存しません。")
    ultra = settings.mode == "Ultra"
    kwargs = dict(loop=loop, max_gap=settings.max_gap_frames)
    pending = []
    retries = 0
    for track in build_tracks(detected, **kwargs):
        gaps = fill_track(track, count, shape=frames.shape[1:3], **kwargs)
        if ultra:
            # Retry only a missing instance in its predicted neighbourhood.
            for i, estimate in list(gaps.items()):
                item = detector.local(frames[i], estimate)
                if item is not None and not any(d.label == item.label and match(d, item) > .5
                                                for d in detected[i]):
                    track[i] = item
                    detected[i].append(item)
                    del gaps[i]
                    retries += 1
        if gaps:
            pending.append((track, gaps))

    device = detector.device
    if pending and settings.mode != "Fast":
        detector.release()
        print(f"[mosaic] SAM 3.1: checking gaps in {len(pending)} tracks", flush=True)
        tracker = tracker_factory()
    else:
        tracker = None
    refined = interpolated = 0
    for track, gaps in pending:
        accepted = (refine_track(tracker, frames, track, gaps, loop=loop, ultra=ultra)
                    if tracker is not None else {})
        refined += len(accepted)
        interpolated += len(gaps) - len(accepted)
        for i, estimate in gaps.items():
            detected[i].append(accepted.get(i, estimate))
    empty = []
    for i, items in enumerate(detected):
        if items:
            render(frames[i], items, settings.coverage_preset, settings.block_size)
        else:
            empty.append(i + 1)
    report = (f"AutoMosaic {settings.mode} · {settings.coverage_preset} · YOLO {device} {size}px · "
              f"検出 {found}/{count}フレーム · 局所再検出 {retries}件 · SAM採用 {refined}件 · "
              f"輪郭補間 {interpolated}件 · 対象なし {len(empty)}フレーム")
    if empty:
        report += " (先頭12件: " + ", ".join(map(str, empty[:12])) + ")"
    return report + " · 見落としの可能性あり。公開前に全編を確認してください。"


class WorkerDetector(Detector):
    def release(self):
        import gc
        import torch
        self.model = None
        gc.collect()
        torch.cuda.empty_cache()


def run(directory):
    import torch
    from ultralytics import YOLO
    sys.path.insert(0, "/opt/minimax-h3/scripts")
    import foxhunter_mosaic_models as assets

    config = json.loads((directory / "request.json").read_text(encoding="utf-8"))
    settings = Policy(**config["policy"])
    device = "cpu"
    if "cuda_index" in config and settings.device == "auto" and torch.cuda.is_available():
        torch.cuda.set_device(int(config["cuda_index"]))
        device = f"cuda:{torch.cuda.current_device()}"
    if settings.mode != "Fast" and (device == "cpu" or torch.cuda.get_device_capability()[0] < 8):
        raise MosaicError("SAM 3.1 requires CUDA with BF16 support. CPU: choose Fast.")
    try:
        root = assets.ensure(settings.mode)
    except Exception as exc:
        raise MosaicError(f"AutoMosaic: モデルの取得・検証に失敗 ({type(exc).__name__})。"
                          "CIVITAI_API_TOKEN、SAM利用時はHF_TOKENとfacebook/sam3.1の利用許可、"
                          "ディスク空き容量を確認してください。") from None
    detector = WorkerDetector(YOLO(str(root / assets.YOLO), task="segment"), settings, device)
    frames = np.memmap(directory / "frames.rgb", dtype=np.uint8, mode="r+",
                       shape=(config["count"], *config["shape"]))
    report = process(frames, settings, config["loop"], detector,
                     lambda: load_tracker(root / assets.SAM_NAME))
    frames.flush()
    (directory / "report.txt").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    path = Path(sys.argv[1])
    try:
        run(path)
    except Exception as exc:
        import traceback
        traceback.print_tb(exc.__traceback__)
        message = (str(exc) if isinstance(exc, MosaicError) else
                   f"AutoMosaic failed ({type(exc).__name__}); check the Pod log and available memory.")
        (path / "error.txt").write_text(message, encoding="utf-8")
        print(message, file=sys.stderr)
        sys.exit(1)
