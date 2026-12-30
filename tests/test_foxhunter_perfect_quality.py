"""Synthetic single-cycle deliveries. No sampler, codec, or network required."""
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "numpy", "cv2")),
                     "requires CPU torch, numpy and OpenCV")
class PerfectQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from foxhunter_compat.perfect_quality import audit_loop
        cls.audit = staticmethod(audit_loop)
        cls.t = torch
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def audio(self, frames=120):
        return {"sample_rate": 32000,
                "waveform": self.t.zeros(1, 2, round(frames * 32000 / 24))}

    def pan(self, reverse=False):
        t = self.t
        tile = t.rand(60, 60, 3, generator=t.Generator().manual_seed(47))
        return t.stack([tile.roll(abs(i - 60) if reverse else i, 1) for i in range(120)])

    def test_static_silent_loop_no_warning_or_full_frame_materialization(self):
        # A contiguous copy of this expanded view would require >12 GiB.
        video = self.t.full((1, 1, 1, 3), .4).expand(240, 1440, 3200, 3)
        report = self.audit(video, self.audio(), 48., "C - Circular Time")
        self.assertNotIn("要確認", report)
        self.assertIn("ほぼ無音", report)
        self.assertIn("末尾→先頭", report)
        self.assertNotIn("内部", report)
        self.assertAlmostEqual(float(video[0, 0, 0, 0]), .4)

    def test_pan_reversal_and_freeze_distinguished_from_clean_motion(self):
        movie = self.pan()
        audio = self.audio()
        clean = self.audit(movie, audio, 24, "B - Circular Padding")
        self.assertNotIn("要確認", clean)
        self.assertIn("速度", clean)
        self.assertIn("急な方向転換", self.audit(self.pan(reverse=True), audio, 24, "B"))
        movie[-1] = movie[0]
        stuck = self.audit(movie, audio, 24, "B")
        self.assertIn("一瞬の停止", stuck)
        self.assertIn("急な速度変化", stuck)

    def test_local_defect_global_flash_and_first_half_of_rife_seam(self):
        movie = self.t.zeros(240, 60, 60, 3)
        movie[-1, :5, :5] = 1
        report = self.audit(movie, self.audio(), 48, "C")
        self.assertIn("局所のずれ", report)
        self.assertNotIn("映像の飛び", report)
        movie[-1] = movie[0] = 1  # final → first looks identical
        report = self.audit(movie, self.audio(), 48, "C")
        self.assertIn("映像の飛び", report)
        self.assertIn("明るさの急変", report)

    def test_a_interior_splice_uses_native_core_clock_even_after_rife(self):
        for n, size in ((153, 39), (120, 40), (324, 40)):
            for scale in (1, 2):
                with self.subTest(frames=n, scale=scale):
                    video = self.t.zeros(n * scale, 24, 24, 3)
                    video[size * scale] = .6
                    audio = self.audio(n)
                    sample = round(size * 32000 / 24)
                    audio["waveform"][0, :, sample] = self.t.tensor([.32, -.32])
                    before = audio["waveform"].clone()
                    wrap, splice = self.audit(video, audio, 24 * scale, "A - AV Bridge").split("A 内部")
                    self.assertNotIn("要確認", wrap)
                    self.assertIn("映像の飛び", splice)
                    self.assertIn("クリック音", splice)
                    self.assertNotIn("音切れ", splice)
                    self.assertTrue(self.t.equal(audio["waveform"], before))

    def test_continuous_pcm_one_channel_level_change_and_symmetric_hole(self):
        t = self.t
        movie = t.zeros(120, 24, 24, 3)
        audio = self.audio()
        wave = audio["waveform"]
        wave[:] = .1 * t.sin(t.arange(wave.size(-1), dtype=t.float64) * (2 * t.pi / 80))
        self.assertNotIn("要確認", self.audit(movie, audio, 24, "B"))
        wave[0, 1, :960] /= 5
        self.assertIn("音量の急変", self.audit(movie, audio, 24, "B"))
        wave[0, 1] = wave[0, 0]
        wave[0, 1, :200] = wave[0, 1, -200:] = 0
        self.assertIn("音切れ", self.audit(movie, audio, 24, "B"))
        wave[..., :3200] = wave[..., -3200:] = 0
        self.assertIn("音切れの可能性", self.audit(movie, audio, 24, "B"))
        wave[..., :16000] = 0
        self.assertNotIn("音切れ", self.audit(movie, audio, 24, "B"))

    def test_reject_misaligned_pcm_or_wrong_frame_clock(self):
        movie = self.t.zeros(120, 24, 24, 3)
        with self.assertRaisesRegex(ValueError, "音声"):
            self.audit(movie, self.audio(121), 24, "C")
        with self.assertRaisesRegex(ValueError, "fps"):
            self.audit(movie, self.audio(), 30, "C")
