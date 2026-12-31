"""01: recover the actual generation grid, not the dimensions of the HQ pass."""
import json
import math
import re
import subprocess


def _tags(path):
    result = subprocess.run([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-max_alloc", "8388608",
        "-show_entries", "format_tags=comment,prompt", "-of", "json", str(path),
    ], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=8)
    if len(result.stdout) > 2_000_000:
        return {}
    fields = json.loads(result.stdout)["format"].get("tags", {})
    return {key.lower(): value for key, value in fields.items()}


def _base(tags, budget):
    carried = re.fullmatch(r"FoxHunter01 base=([0-9]{2,4})x([0-9]{2,4})", tags.get("comment", ""))
    if carried:
        return int(carried[1]), int(carried[2]), "01"

    # VHS saves the compiled graph in prompt. Only read 00's first-pass
    # selector and its scalar controls, never evaluate expressions or load paths.
    graph = json.loads(tags["prompt"])
    node = graph["5"]
    if node["class_type"] != "MiniMaxH3ReferenceToVideo":
        return None
    width, height = node["inputs"]["width"], node["inputs"]["height"]
    if type(width) is int and type(height) is int:
        return width, height, "00"
    if width != ["22:9", 0] or height != ["22:9", 1]:
        return None
    selector = graph["22:9"]
    if selector["class_type"] != "ResolutionSelector" or selector["inputs"]["multiple"] != 32:
        return None

    def scalar(key):
        value = selector["inputs"][key]
        if not isinstance(value, list):
            return value
        loader, slot = value
        sliders = graph[loader]
        if sliders["class_type"] != "PixaromaSliders" or type(slot) is not int or slot < 0:
            return None
        return json.loads(sliders["inputs"]["SlidersState"])["sliders"][slot]["value"]

    mp = float(scalar("megapixels"))
    ratio = re.fullmatch(r"([1-9][0-9]?):([1-9][0-9]?)(?: \([^()]+\))?", scalar("aspect_ratio"))
    if not ratio or not .1 <= mp <= budget + 1e-8:
        return None
    # Pinned ComfyUI ResolutionSelector: binary MP, round each side separately.
    x, y = map(int, ratio.groups())
    scale = math.sqrt(mp * 1024**2 / (x * y))
    return round(x * scale / 32) * 32, round(y * scale / 32) * 32, "00"


def pick_size(path, width, height, megapixels, mode="AUTO"):
    """Use trusted dimensions only within the current budget and source bounds."""
    budget = max(.1, min(2., megapixels))
    if mode == "AUTO":
        try:
            base = _base(_tags(path), budget)
        except (OSError, subprocess.SubprocessError, ValueError, TypeError, AttributeError,
                IndexError, KeyError, OverflowError, RecursionError):
            # Optional untrusted metadata: absent, corrupt or from another workflow.
            base = None
        if base:
            w, h, origin = base
            # Up to half a 32px cell per axis is normal selector rounding.
            if (32 <= w <= width and 32 <= h <= height and not (w % 32 or h % 32)
                    and (w - 16) * (h - 16) <= budget * 1024**2
                    and abs(w * height / (h * width) - 1) <= .08):
                return w, h, origin
    # Preserve the old decimal-MP fit for manual sizing and unmarked sources.
    scale = min(1., math.sqrt(budget * 1e6 / (width * height)))
    w, h = (max(32, round(side * scale / 32) * 32) for side in (width, height))
    return w, h, "MP"
