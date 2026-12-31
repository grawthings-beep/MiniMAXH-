"""01 reads the generation size without loading the whole video or trusting metadata."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
from foxhunter_compat import extend_size


def prompt():
    sliders = [{}, {}, {}, {"type": "float", "value": .65},
               {"type": "combo", "value": "3:4 (Portrait Standard)"}]
    return {
        "5": {"class_type": "MiniMaxH3ReferenceToVideo",
              "inputs": {"width": ["22:9", 0], "height": ["22:9", 1]}},
        "22:9": {"class_type": "ResolutionSelector",
                 "inputs": {"aspect_ratio": ["597", 4], "megapixels": ["597", 3], "multiple": 32}},
        "597": {"class_type": "PixaromaSliders", "inputs": {
            "SlidersState": json.dumps({"version": 1, "sliders": sliders})}},
        "607": {"class_type": "ResolutionSelector",
                "inputs": {"aspect_ratio": ["597", 4], "megapixels": 1.5, "multiple": 32}},
    }


class ExtendSize(unittest.TestCase):
    def size(self, tags, mp=.70, w=1376, h=1888):
        with patch.object(extend_size, "_tags", return_value=tags):
            return extend_size.pick_size("input.mp4", w, h, mp)

    def test_auto_selects_first_pass_instead_of_hq_or_legacy_selector(self):
        tags = {"prompt": json.dumps(prompt())}
        for mp in (.65, .7, 1.0):
            self.assertEqual(self.size(tags, mp), (704, 960, "00"))
        self.assertEqual(self.size(tags, .50), (608, 832, "MP"))
        with patch.object(extend_size, "_tags", side_effect=AssertionError):
            self.assertEqual(extend_size.pick_size("x", 1376, 1888, .70, "MP"), (704, 992, "MP"))

    def test_scalar_selector_and_literal_graph(self):
        graph = prompt()
        graph["22:9"]["inputs"].update(aspect_ratio="16:9 (Widescreen)", megapixels=.65)
        self.assertEqual(self.size({"prompt": json.dumps(graph)}, .65, 2144, 1216), (1088, 608, "00"))
        graph["5"]["inputs"].update(width=544, height=960)
        self.assertEqual(self.size({"prompt": json.dumps(graph)}, .5, 1088, 1920), (544, 960, "00"))

    def test_repeat_uses_last_size_and_honors_lower_mp(self):
        tags = {"comment": "FoxHunter01 base=704x960"}
        self.assertEqual(self.size(tags), (704, 960, "01"))
        self.assertEqual(self.size(tags, .5), (608, 832, "MP"))
        self.assertEqual(self.size(tags, 1., 352, 480), (352, 480, "MP"))

    def test_foreign_and_malformed_metadata_falls_back(self):
        graph = prompt()
        graph["597"]["class_type"] = "OtherNode"
        for tags in ({}, {"comment": "FoxHunter01 base=1152x1536"},
                     {"comment": "FoxHunter01 base=640x640"}, {"comment": "FoxHunter01 base=701x960"},
                     {"comment": "FoxHunter01 base=704x960 arbitrary suffix"},
                     {"prompt": json.dumps(graph)}, {"prompt": "[]"}, {"prompt": "{"},
                     {"prompt": "[" * 3000}, {"prompt": {"5": {}}}):
            with self.subTest(tags=str(tags)[:50]):
                self.assertEqual(self.size(tags), (704, 992, "MP"))
        with patch.object(extend_size, "_tags", side_effect=subprocess.TimeoutExpired("ffprobe", 8)):
            self.assertEqual(extend_size.pick_size("x", 1376, 1888, .7), (704, 992, "MP"))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_real_mp4_tags(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test video.mp4"
            for tag, origin in (("prompt=" + json.dumps(prompt()), "00"),
                                ("comment=FoxHunter01 base=704x960", "01")):
                subprocess.check_call(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                                       "color=size=1376x1888:rate=24", "-frames:v", "1",
                                       "-metadata", tag, "-movflags", "use_metadata_tags", "-y", str(path)])
                self.assertEqual(extend_size.pick_size(path, 1376, 1888, .7), (704, 960, origin))
