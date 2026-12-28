"""08 audio-only graph, opt-in startup, bounded input and no-reference prompt."""
from __future__ import annotations

import copy
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np

import test_character_entrypoint as entrypoint_tests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_r2v_profile import prepare
from prepare_video_audio import WORKFLOW, build
from verify_video_audio import verify

package = types.ModuleType("video_audio_unit_package")
package.__path__ = [str(ROOT / "custom_nodes/minimax_h3_ordered_storyboard")]
sys.modules[package.__name__] = package
audio = importlib.import_module("video_audio_unit_package.video_audio_nodes")
loop = importlib.import_module("video_audio_unit_package.audio_loop")


class LoopAudioTests(unittest.TestCase):
    def test_full_source_period_and_guard_at_each_duration(self):
        for duration in (4.5, 5., 5.03125, 8., 13.99, 14.2, 14.99, 15.):
            frames = audio.aligned_frames(duration, True)
            self.assertLessEqual(frames, 362)
            self.assertEqual(frames % 17, 5)
            rate = 32000
            start = round(((frames - int(np.ceil(duration * 24))) // 2) * rate / 24)
            length = round(duration * rate)
            # Include rounding to 40 Hz H3 audio tokens.
            size = round(frames / 24 * 40) * (rate // 40)
            samples = np.zeros((2, size), dtype=np.float32)
            samples[0, start+rate] = .7
            samples[1, start+length-1] = .3
            samples[1, start-1] = .3
            body = loop.one_cycle(samples, start, length, rate)
            self.assertEqual(body.shape, (2, length))
            self.assertEqual(body[0].argmax(), rate)
            self.assertAlmostEqual(body[1, -1], .3)
        with self.assertRaises(ValueError):
            loop.one_cycle(np.zeros((2, 6000)), 1000, 5000, 32000)

    def test_continuous_seam_without_fading_to_silence(self):
        samples = np.ones((2, 60000), dtype=np.float32) * .2
        samples[:, 30000:] = -.3
        body = loop.one_cycle(samples, 5000, 50000, 10000)
        self.assertLess(abs(body[0, -1] - body[0, 0]), .002)
        self.assertLess(np.max(np.abs(np.diff(body[0, :4500]))), .002)
        self.assertLess(np.max(np.abs(np.diff(body[0, -4500:]))), .002)
        np.testing.assert_allclose(loop.one_cycle(np.abs(samples) * 0 + .2, 5000, 50000, 10000), .2)

    def test_lag_and_ambiguous_matches(self):
        motion = np.zeros(120)
        motion[[10, 27, 60, 90]] = 1
        for shift in (-3, -2, 0, 2, 3):
            self.assertEqual(loop.sync_shift(motion, np.roll(motion, shift)), -shift)
        for shift in (1, 5, -12):
            self.assertEqual(loop.sync_shift(motion, np.roll(motion, shift)), 0)
        for weak in (np.zeros(120), motion[:1], motion[:31], np.tile([1., 0, 0, 0, 0, 0], 20)):
            self.assertEqual(loop.sync_shift(weak, np.roll(weak, 2)), 0)

    def test_hand_offset_overrides_sync_and_wraps(self):
        source = {"duration": 5., "loop_prefix": 12}
        pcm = np.zeros((2, 60000), dtype=np.float32)
        pcm[0, [5400, 55400]] = .8
        pcm[1, 25000] = .5
        result = loop.finish(pcm, 10000, source, True, -100)
        self.assertEqual(result[0].argmax(), 49400)
        self.assertEqual(result[1].argmax(), 19000)
        attacks = loop.sound_peaks(result, 10000, 120)
        self.assertEqual(len(attacks), 120)
        self.assertGreater(attacks[46], 0)

    def test_auto_sync_detects_late_impacts_on_irregular_motion(self):
        class Frame(np.ndarray):
            def numpy(self):
                return np.asarray(self)

        frames = np.zeros((144, 80, 128, 3), dtype=np.float32).view(Frame)
        events = [10, 27, 60, 90]
        for i, frame in enumerate(frames):
            x = 42 + 6 * (sum((i - 12) % 120 >= k for k in events) % 2)
            frame[23:58, x:x+36] = 1.
        source = {"duration": 5., "loop_prefix": 12, "frames": frames}
        pcm = np.zeros((2, 144 * 1000), dtype=np.float32)
        for k in events:
            pcm[:, (12+k+2)*1000:(12+k+2)*1000+150] = .6
        result = loop.finish(pcm, 24000, source, True, 0)
        self.assertEqual(result.shape, (2, 120000))
        self.assertEqual(np.flatnonzero(result[0])[::150].tolist(), [k*1000 for k in events])
        frames.fill(0)
        unchanged = loop.finish(pcm, 24000, source, True, 0)
        np.testing.assert_array_equal(unchanged, pcm[:, 12000:-12000])


class VideoAudioTests(unittest.TestCase):
    def test_aligned_input_and_prompt(self):
        self.assertEqual(audio.aligned_frames(5.), 124)
        self.assertEqual(audio.aligned_frames(5.167), 124)
        self.assertEqual(audio.aligned_frames(5.2), 141)
        self.assertEqual(audio.aligned_frames(15.), 362)
        for duration in (4.4, 15.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError): audio.aligned_frames(duration)
        prompt = audio.MiniMaxH3VideoAudioPrompt()
        self.assertEqual(prompt.build("Natural sounds of <Video 1>. No dialogue."),
                         ("Natural sounds of <Video 1>. No dialogue.",))
        self.assertIn("<Video 1>", prompt.build("Soft footsteps.")[0])
        for invalid in ("<Picture 1>", "<Audio 1>", "<Video 2>", "", "bad\x00"):
            with self.assertRaises(ValueError): prompt.build(invalid)

    def test_graph_manifest_and_04_unchanged(self):
        for profile in ("official", "dasiwa-v2"):
            before = prepare(profile, vae_profile="x2-detail")
            manifest, workflow = build(profile)
            verify(workflow, manifest)
            self.assertEqual(build(profile), (manifest, workflow))
            self.assertEqual(prepare(profile, vae_profile="x2-detail"), before)
            self.assertFalse(workflow["extra"]["video_audio"]["quality_tested_on_gpu"])
            self.assertEqual(len(manifest["files"]), 4)
            types_ = [n["type"] for n in workflow["nodes"]]
            sampler = next(n for n in workflow["nodes"] if n["type"] == "KSamplerSelect")
            self.assertEqual(sampler["widgets_values"], ["euler"])
            self.assertEqual(types_.count("MiniMaxH3R2VLoRA"), 1)
            lora = next(n for n in workflow["nodes"] if n["type"] == "MiniMaxH3R2VLoRA")
            self.assertEqual(lora["widgets_values"], ["None (select an installed H3 LoRA)", 0.4, False])
            self.assertEqual(types_.count("VAEDecodeAudio"), 1)
            self.assertEqual(types_.count("MiniMaxH3VideoAudioSave"), 1)
            self.assertNotIn("VAEDecode", types_)
            self.assertNotIn("CreateVideo", types_)
            self.assertNotIn("WanAutoMosaicVideo", types_)
        self.assertEqual(json.loads((ROOT / "workflows" / WORKFLOW).read_text(encoding="utf-8")),
                         build("dasiwa-v2")[1])
        with self.assertRaises(ValueError): build("dasiwa-turbo-v2")

    def test_corrupt_graph_rejected(self):
        manifest, workflow = build("dasiwa-v2")
        for mutate in (
            lambda w: next(n for n in w["nodes"] if n["type"] == "MiniMaxH3VideoAudioClip")["widgets_values"].pop(),
            lambda w: w["links"][0].__setitem__(1, 9999),
            lambda w: w["links"][0].__setitem__(5, "AUDIO"),
            lambda w: w["nodes"][0].__setitem__("mode", 4),
            lambda w: next(n for n in w["nodes"] if n["type"] == "MiniMaxH3VideoAudioSave")["inputs"][1].__setitem__("link", None),
            lambda w: next(n for n in w["nodes"] if n["type"] == "VAELoader" and "video_vae" in n["widgets_values"][0])["widgets_values"].__setitem__(0, "wrong.safetensors"),
            lambda w: next(n for n in w["nodes"] if n["type"] == "MiniMaxH3R2VLoRA")["widgets_values"].__setitem__(2, True),
            lambda w: next(n for n in w["nodes"] if n["type"] == "KSamplerSelect")["widgets_values"].__setitem__(0, "res_multistep"),
            lambda w: w["nodes"].__setitem__(slice(None), [n for n in w["nodes"] if n["type"] != "MiniMaxH3R2VLoRA"]),
        ):
            changed = copy.deepcopy(workflow)
            mutate(changed)
            with self.assertRaises((RuntimeError, IndexError)):
                verify(changed, manifest)


@unittest.skipIf(os.name == "nt", "Git Bash shared-memory namespace is blocked by the Windows sandbox")
@unittest.skipUnless(entrypoint_tests.BASH and Path(entrypoint_tests.BASH).is_file(), "bash unavailable")
class VideoAudioEntrypointTests(unittest.TestCase):
    def test_opt_in_manifest_and_disable(self):
        helper = entrypoint_tests.CharacterEntrypointTests()
        with tempfile.TemporaryDirectory(prefix=".entrypoint-test-", dir=ROOT) as temporary:
            root, env = helper.make_install(temporary)
            env.update(H3_PROFILE="r2v", H3_VIDEO_AUDIO="1", H3_R2V_MODEL="dasiwa-v2",
                       H3_R2V_VAE="x2-detail", H3_T2VA="0")
            self.assertEqual(helper.run_entrypoint(env).returncode, 77)
            (root / "custom_nodes/minimax_h3_ordered_storyboard/video_audio_nodes.py").write_text("# stub")
            self.assertEqual(helper.run_entrypoint(env).returncode, 77)
            (root / "custom_nodes/minimax_h3_ordered_storyboard/audio_loop.py").write_text("# stub")
            decoder = root / "custom_nodes/minimax_h3_x2_vae"
            decoder.mkdir()
            for name in ("__init__.py", "vae_decode.py", "utils.py"):
                (decoder / name).write_text("# stub")
            (decoder / "REVISION").write_text("2e568dfe3e4f5e81da178bc845e05dcfbb64d55b\n")
            result = helper.run_entrypoint(env)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            installed = root / "user/default"
            deployed = json.loads((installed / "workflows" / WORKFLOW).read_text(encoding="utf-8"))
            self.assertEqual(deployed, build("dasiwa-v2")[1])
            paths = [f["path"] for f in json.loads((installed / "minimax_h3_r2v_models.json").read_text())["files"]]
            self.assertEqual(len(paths), len(set(paths)))
            self.assertIn("vae/minimax_h3_video_vae_int8_convrot.safetensors", paths)
            self.assertIn("vae/MiniMax-H3-X2-Detail-v1.safetensors", paths)
            env["H3_VIDEO_AUDIO"] = "0"
            self.assertEqual(helper.run_entrypoint(env).returncode, 0)
            self.assertFalse((installed / "workflows" / WORKFLOW).exists())
            env["H3_VIDEO_AUDIO"] = "bad"
            self.assertEqual(helper.run_entrypoint(env).returncode, 79)
            env.update(H3_VIDEO_AUDIO="1", H3_R2V_MODEL="dasiwa-turbo-v2")
            self.assertEqual(helper.run_entrypoint(env).returncode, 79)


if __name__ == "__main__":
    unittest.main()
