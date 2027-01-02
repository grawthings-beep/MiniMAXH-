"""Synthetic masks only; no GPU, video, ComfyUI or model downloads."""

from pathlib import Path
import sys
import unittest

try:
    import numpy as np
except ImportError:
    np = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
if np is not None:
    from foxhunter_compat.mosaic_track import Instance, build_tracks, fill_track, match


def dot(x, y=4, label="A", size=6):
    return Instance(label, 0.9, x, y, np.ones((size, size), bool))


def fill(track, count, gap=1, loop=False):
    return fill_track(track, count, loop=loop, max_gap=gap, shape=(120, 200))


@unittest.skipIf(np is None, "requires numpy")
class MosaicTrack(unittest.TestCase):
    def test_crop_storage_and_mask_iou_in_frame_coordinates(self):
        frame = np.ones((100, 100), np.uint8)
        a = Instance("A", 0.9, 10, 5, frame[:6, :6])
        frame.fill(0)
        self.assertTrue(a.mask.flags.owndata)
        self.assertEqual(a.mask.dtype, np.bool_)
        self.assertEqual(a.box, (10, 5, 16, 11))
        self.assertAlmostEqual(match(a, dot(13, y=5, label="B")), 1 / 3)
        self.assertEqual(match(a, dot(16, y=5)), 0)
        b = Instance("B", 1, 10, 5, np.eye(6, dtype=bool))
        self.assertAlmostEqual(match(b, a), 1 / 6)
        self.assertEqual(match(b, Instance("B", 1, 10, 5, ~b.mask)), 0)

    def test_partial_miss_preserves_other_instances_and_valid_frames(self):
        a, b = dot(4), dot(50)
        mid = dot(51)
        frames = [[a, b], [mid], [dot(52), dot(10)]]
        left, right = build_tracks(frames, loop=False, max_gap=1)
        self.assertEqual(left, {0: a, 2: frames[2][1]})
        self.assertEqual(right, {0: b, 1: mid, 2: frames[2][0]})
        extras = fill(left, 3)
        self.assertEqual(set(extras), {1})
        self.assertEqual(extras[1].box, (7, 4, 13, 10))
        self.assertEqual(fill(right, 3), {})
        self.assertEqual(set(left), {0, 2})
        self.assertEqual(frames[1], [mid])

    def test_different_classes_at_same_position_never_link(self):
        frames = [[dot(8)], [dot(8, label="B")], [dot(8)]]
        a, b = build_tracks(frames, loop=True, max_gap=1)
        self.assertEqual(fill(a, 3)[1].label, "A")
        self.assertEqual(b, {1: frames[1][0]})
        self.assertEqual(fill(b, 3, loop=True), {})

    def test_crossing_targets_keep_motion_despite_detector_order(self):
        frames = [[dot(0), dot(28)], [dot(20), dot(8)], [dot(12), dot(16)], [dot(24), dot(4)]]
        a, b = build_tracks(frames, loop=False, max_gap=1)
        self.assertEqual([d.x for d in a.values()], [0, 8, 16, 24])
        self.assertEqual([d.x for d in b.values()], [28, 20, 12, 4])

    def test_fast_motion_uses_velocity_across_several_misses(self):
        frames = [[dot(1)], [dot(10)], [], [], [], [dot(46)]]
        (track,) = build_tracks(frames, loop=False, max_gap=3)
        extras = fill(track, len(frames), gap=3)
        self.assertEqual([v.x for v in extras.values()], [19, 28, 37])
        self.assertTrue(all(v.mask.shape == (6, 6) for v in extras.values()))
        self.assertEqual(fill(track, len(frames), gap=2), {})

    def test_loop_seam_joins_only_compatible_tracklets(self):
        frames = [[], [dot(18), dot(70)], [], [], [], [], [dot(140), dot(12)], []]
        ordinary = build_tracks(frames, loop=False, max_gap=2)
        self.assertEqual(len(ordinary), 4)
        self.assertFalse(any(fill(t, 8, gap=2) for t in ordinary))
        joined, b, c = build_tracks(frames, loop=True, max_gap=2)
        self.assertEqual(list(joined), [1, 6])
        self.assertEqual(list(b), [1])
        self.assertEqual(list(c), [6])
        self.assertEqual(fill(joined, 8, gap=2), {})
        extras = fill(joined, 8, gap=2, loop=True)
        self.assertEqual({k: v.x for k, v in extras.items()}, {7: 14, 0: 16})
        self.assertEqual(fill(joined, 8, gap=1, loop=True), {})

    def test_no_loop_shortcut_between_far_ends_of_a_moving_track(self):
        frames = [[dot(i * 5)] for i in range(12)] + [[]]
        (track,) = build_tracks(frames, loop=True, max_gap=1)
        self.assertEqual(fill(track, len(frames), loop=True), {})

    def test_no_hits_single_hit_zero_gap_and_object_replacement(self):
        self.assertEqual(build_tracks([[], []], loop=True, max_gap=3), [])
        self.assertEqual(fill({1: dot(2)}, 3, gap=3, loop=True), {})
        self.assertEqual(fill({0: dot(2), 2: dot(4)}, 3, gap=0), {})
        for replacement in [dot(170), dot(10, size=32), dot(10, label="B")]:
            frames = [[dot(10)], [], [replacement]]
            self.assertEqual(len(build_tracks(frames, loop=True, max_gap=1)), 2)

    def test_tiny_contour_and_clipped_frame_edges(self):
        tiny = fill({0: dot(1, size=1), 2: dot(2, size=1)}, 3)[1]
        self.assertEqual(tiny.box, (2, 4, 3, 5))
        self.assertEqual(tiny.mask.sum(), 1)
        left = fill({0: dot(-4, -3), 2: dot(-2, -1)}, 3)[1]
        self.assertEqual(left.box, (0, 0, 3, 4))
        right = fill({0: dot(195, 117), 2: dot(197, 119)}, 3)[1]
        self.assertEqual(right.box, (196, 118, 200, 120))

    def test_shape_interpolation_keeps_holes_and_uses_endpoint_confidence(self):
        a, b = dot(10, size=8), dot(16, size=12)
        b.confidence = 0.6
        a.mask[2:6, 2:6] = False
        b.mask[3:9, 3:9] = False
        original = a.mask.copy()
        result = fill({2: b, 0: a}, 3)[1]
        self.assertEqual(result.box, (13, 4, 23, 14))
        self.assertEqual(result.confidence, 0.6)
        self.assertFalse(result.mask[5, 5])
        self.assertTrue(result.mask[0, 0])
        np.testing.assert_array_equal(a.mask, original)
        self.assertFalse(np.shares_memory(result.mask, a.mask))


if __name__ == "__main__":
    unittest.main()
