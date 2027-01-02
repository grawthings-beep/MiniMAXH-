"""Cropped instance detections, targeted retries, fixed output-space grid."""
import cv2
import numpy as np

if __package__:
    from .mosaic_track import Instance, match
else:
    from mosaic_track import Instance, match

TARGETS = ("pussy", "penis", "testicles")


def crop(label, score, binary, x=0, y=0):
    a, b, w, h = cv2.boundingRect(np.asarray(binary, dtype=np.uint8))
    if w and h:
        return Instance(label, float(score), x+a, y+b, binary[b:b+h, a:a+w])


class Detector:
    def __init__(self, model, settings, device):
        self.model, self.settings, self.device = model, settings, device
        names = model.names
        ids = list(names) if isinstance(names, dict) else range(len(names))
        self.labels = {int(i): names[i] for i in ids if names[i] in TARGETS}
        if set(self.labels.values()) != set(TARGETS):
            raise ValueError("Wrong Anime NSFW v5 class map")

    def detect(self, rgb, size, x=0, y=0):
        import torch
        opts = dict(source=np.ascontiguousarray(rgb[..., ::-1]), imgsz=size,
                    conf=self.settings.confidence, iou=self.settings.iou_threshold,
                    classes=list(self.labels), max_det=24, retina_masks=True,
                    half=False, verbose=False)
        try:
            result = self.model.predict(**opts, device=self.device)[0]
        except torch.cuda.OutOfMemoryError:
            if self.device == "cpu":
                raise
            self.model.to("cpu")
            self.model.predictor = None
            self.device = "cpu"
            torch.cuda.empty_cache()
            print("[mosaic] YOLO GPU memory exhausted; retrying on CPU")
            result = self.model.predict(**opts, device="cpu")[0]
        if result.boxes is None or not len(result.boxes):
            return []
        if result.masks is None or len(result.masks.data) != len(result.boxes):
            raise RuntimeError("YOLO returned detections without instance masks")

        out = []
        h, w = rgb.shape[:2]
        for raw, box, cid, score in zip(result.masks.data.cpu().numpy(), result.boxes.xyxy.cpu().numpy(),
                                        result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist()):
            if int(cid) not in self.labels:
                continue
            if raw.shape != (h, w):
                raw = cv2.resize(raw.astype(np.float32), (w, h))
            a, b = np.maximum(0, np.floor(box[:2]).astype(int))
            c, d = np.minimum([w, h], np.ceil(box[2:]).astype(int))
            if a >= c or b >= d:
                continue
            inst = crop(self.labels[int(cid)], score, raw[b:d, a:c] > .5, x+int(a), y+int(b))
            if inst is not None:
                out.append(inst)
        return out

    def local(self, frame, estimate):
        h, w = frame.shape[:2]
        cx, cy = estimate.center
        r = max(96, 2 * max(estimate.mask.shape))
        x, y = max(0, int(cx-r)), max(0, int(cy-r))
        view = frame[y:min(h, int(cy+r)), x:min(w, int(cx+r))]
        candidates = self.detect(view, 640, x, y)
        return max((c for c in candidates if c.label == estimate.label and match(c, estimate) >= .25),
                   key=lambda c: match(c, estimate), default=None)


def render(rgb, items, preset, block):
    """A fixed grid of block means; only the contour pixels are replaced."""
    if not items:
        return
    h, w = rgb.shape[:2]
    union = np.zeros((h, w), np.uint8)
    pad, dilation = {"JUST": (.08, .04), "WIDE": (.35, .10), "SAFE": (.55, .16)}[preset]
    for item in items:
        x, y, right, bottom = item.box
        union[y:bottom, x:right] |= item.mask.astype(np.uint8)
        if preset != "JUST":
            cv2.ellipse(union, (int(item.center[0]), int(item.center[1])),
                        (round((right-x)*(.5+pad)), round((bottom-y)*(.5+pad))), 0, 0, 360, 1, -1)
        radius = max(1, round(min(item.mask.shape) * (1+2*pad) * dilation))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
        padded = np.pad(item.mask.astype(np.uint8), radius)
        dilated = cv2.dilate(padded, kernel)
        a, b = max(0, x-radius), max(0, y-radius)
        roi = union[b:bottom+radius, a:right+radius]
        i, j = b-y+radius, a-x+radius
        roi |= dilated[i:i+roi.shape[0], j:j+roi.shape[1]]
    block = max(2, block) if block else max(10, round(min(h, w)/50))
    padded = cv2.copyMakeBorder(rgb, 0, -h % block, 0, -w % block, cv2.BORDER_REPLICATE)
    grid = cv2.resize(padded, (padded.shape[1]//block, padded.shape[0]//block), interpolation=cv2.INTER_AREA)
    yy, xx = np.nonzero(union)
    rgb[yy, xx] = grid[yy//block, xx//block]
