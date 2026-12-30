"""04 AV lengths and pre-sampler guards for individual and batch runs."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "custom_nodes"))
from foxhunter_compat.perfect_bridge import core_size
from foxhunter_compat.perfect_loop import FoxHunterLoopPlan, FoxHunterPerfectSelect
from foxhunter_compat.sample2_batch import PERFECT, resolve_mode


class PerfectLoopLengths(unittest.TestCase):
    def test_supported_lengths_and_lazy_routes(self):
        plan, selector = FoxHunterLoopPlan(), FoxHunterPerfectSelect()
        image = type("Image", (), {"shape": (1, 900, 600, 3), "__len__": lambda self: 1})()
        lengths = {"4.25 s": 102, "5 s (A only)": 120, "6.375 s": 153, "8.5 s": 204,
                   "10.625 s": 255, "12.75 s": 306, "13.5 s (A only)": 324, "14.875 s (B / C)": 357}
        self.assertEqual(set(plan.INPUT_TYPES()["required"]["duration"][0]), set(lengths))
        for label, frames in lengths.items():
            *_, bridge, circular, prompt = plan.plan(image, label, .35, "test")
            for branch, mode in (("a", "bridge"), ("b", "circular"), ("c", "time")):
                with self.subTest(label=label, mode=mode):
                    method = PERFECT[mode]
                    template = {"2": {"inputs": {"duration": label}},
                                "3": {"class_type": "FoxHunterLoopMethod", "inputs": {"method": method}}}
                    invalid = label.endswith("(B / C)") if branch == "a" else label.endswith("(A only)")
                    if invalid:
                        with self.assertRaises(ValueError):
                            selector.check_lazy_status(method, bridge)
                        with self.assertRaises(ValueError):
                            selector.select(method, bridge)
                        for chosen in ("auto", mode, "compare"):
                            with self.assertRaises(ValueError):
                                resolve_mode(template, chosen)
                        continue
                    self.assertEqual(resolve_mode(template), mode)
                    if "(" not in label:
                        self.assertEqual(resolve_mode(template, "compare"), "compare")
                        self.assertEqual(resolve_mode(template, "compare_abc"), "compare_abc")
                    if branch != "a":
                        self.assertEqual(resolve_mode(template, "compare_bc"), "compare_bc")
                    if branch == "a":
                        self.assertEqual(bridge - 78 + core_size(bridge), frames)
                    else:
                        self.assertLessEqual(circular, 362)
                        self.assertEqual(circular % 17, 5)
                        self.assertEqual(circular - 5, frames)
                        self.assertEqual(round(frames * 40 / 24) * 800 * 24, frames * 32000)
                    keys = [branch + "_images", branch + "_audio"]
                    self.assertEqual(selector.check_lazy_status(method, bridge), keys)
                    selected = {keys[0]: range(frames), keys[1]: object()}
                    self.assertEqual(selector.check_lazy_status(method, bridge, **selected), [])
                    self.assertIs(selector.select(method, bridge, **selected)[0], selected[keys[0]])
                    selected[keys[0]] = range(frames + 1)
                    with self.assertRaisesRegex(ValueError, "delivered frames"):
                        selector.select(method, bridge, **selected)

        self.assertTrue(plan.VALIDATE_INPUTS("14.875 s (B only)"))
        self.assertEqual(plan.plan(image, "14.875 s (B only)", .35, "test"),
                         plan.plan(image, "14.875 s (B / C)", .35, "test"))
        self.assertIsNot(plan.VALIDATE_INPUTS("unknown"), True)
