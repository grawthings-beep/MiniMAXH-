"""04: final-save repetition, separate from inference and the two-play preview."""
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
from foxhunter_compat.perfect_save import FoxHunterLoopRepeat


class LoopRepeatContract(unittest.TestCase):
    def test_ports_and_single_play_default(self):
        node = FoxHunterLoopRepeat()
        ports = node.INPUT_TYPES()["required"]
        self.assertEqual(list(ports), ["images", "audio", "fps", "plays"])
        self.assertEqual(ports["fps"], ("FLOAT", {"forceInput": True}))
        self.assertEqual(ports["plays"][0], ["1", "3", "5", "10"])
        self.assertEqual(ports["plays"][1]["default"], "1")
        self.assertEqual(node.RETURN_TYPES, ("AUDIO", "INT"))
        self.assertEqual(node.RETURN_NAMES, ("audio", "loop_count"))


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class LoopRepeatTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.t = torch
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_all_lengths_and_rife_keep_whole_video_and_pcm_cycles(self):
        # Only len(images) is needed. The image batch goes directly to VHS.
        repeat = FoxHunterLoopRepeat().repeat
        for frames in (102, 120, 153, 204, 255, 306, 324, 357):
            samples = frames * 32000 // 24
            ramp = self.t.linspace(-.2, .2, samples)
            pcm = self.t.stack([ramp, -ramp]).unsqueeze(0)
            audio = {"waveform": pcm, "sample_rate": 32000, "tag": "original"}
            for fps in (24, 48):
                images = range(frames * fps // 24)
                for count in (1, 3, 5, 10):
                    with self.subTest(frames=frames, fps=fps, count=count):
                        out, loops = repeat(images, audio, fps, str(count))
                        self.assertEqual(loops, count - 1)
                        self.assertEqual(out["tag"], "original")
                        self.assertEqual(out["waveform"].shape, (1, 2, samples * count))
                        self.assertEqual(out["waveform"].shape[-1] * fps,
                                         out["sample_rate"] * len(images) * (loops + 1))
                        for cycle in out["waveform"].split(samples, -1):
                            self.assertTrue(self.t.equal(cycle, pcm))
                        self.assertIs(audio["waveform"], pcm)
                        if count == 1:
                            self.assertEqual(out["waveform"].data_ptr(), pcm.data_ptr())

    def test_vhs_receives_float32_pcm_by_default(self):
        wave = self.t.ones(1, 2, 32000, dtype=self.t.float64, requires_grad=True)
        out, loops = FoxHunterLoopRepeat().repeat(range(24), {"waveform": wave, "sample_rate": 32000}, 24.)
        self.assertEqual(loops, 0)
        self.assertFalse(out["waveform"].requires_grad)
        self.assertEqual(out["waveform"].dtype, self.t.float32)

    def test_rejects_invalid_play_counts_and_desynchronization(self):
        repeat = FoxHunterLoopRepeat().repeat
        audio = {"waveform": self.t.zeros(1, 2, 32000), "sample_rate": 32000}
        for plays in ("0", "2", "4", "11", "-1", "3.5", ""):
            with self.assertRaisesRegex(ValueError, "plays"):
                repeat(range(24), audio, 24, plays)
        for images, fps in ((range(0), 24), (range(24), 30), (range(24), 0)):
            with self.assertRaisesRegex(ValueError, "video"):
                repeat(images, audio, fps, "3")
        for wave in (self.t.zeros(1, 2, 31999), self.t.zeros(1, 2, 32001),
                     self.t.zeros(2, 2, 32000), self.t.full((1, 2, 32000), float("nan"))):
            with self.assertRaisesRegex(ValueError, "audio"):
                repeat(range(24), dict(audio, waveform=wave), 24, "10")
