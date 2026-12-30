"""04 uses 00's editable, model-only LoRA state, including partial installs."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_foxhunter_extend import graph_tools
from foxhunter_loop_loras import add_loop_loras
from foxhunter_profiles import CHECKPOINTS, DEFAULT_MODEL, seed_workflow, select
from prepare_foxhunter_workflow import MYSTIC


class LoopLoras(unittest.TestCase):
    def loader(self, model=DEFAULT_MODEL, extras="0", ready=None):
        nodes, links, _, column, add, wire = graph_tools()
        column("04", 568, "#237561")
        add(6, "UNETLoader", "Model", 105, [], ["MODEL"])
        add_loop_loras(add, 7, model, extras, ready)
        add(8, "MiniMaxH3SigmaShift", "Shift", 120, [], ["MODEL"], ["model:MODEL"])
        wire(6, 7, "model")
        wire(7, 8, "model")
        self.assertEqual(links, [[1, 6, 0, 7, 0, "MODEL"], [2, 7, 0, 8, 0, "MODEL"]])
        node = json.loads(json.dumps(nodes[7]))
        self.assertEqual(node["type"], "PixaromaLoraLoader")
        self.assertEqual(node["inputs"][1], {"name": "clip", "type": "CLIP", "shape": 7, "link": None})
        self.assertEqual([(p["type"], p["links"]) for p in node["outputs"]],
                         [("MODEL", [2]), ("CLIP", []), ("STRING", [])])
        self.assertLess(node["pos"][1] + node["size"][1], nodes[8]["pos"][1])
        state = json.loads(node["properties"]["loraLoaderState"])
        self.assertEqual(state, node["widgets_values_named"]["loras_ui"])
        self.assertEqual(state, node["widgets_values"][0])
        return state["loras"]

    def test_mystic_for_each_checkpoint(self):
        for model in CHECKPOINTS:
            with self.subTest(model=model):
                row, = self.loader(model)
                self.assertEqual((row["name"], row["on"], row["sm"], row["sc"]), (MYSTIC, True, .5, .5))
                self.assertIn("loras/" + MYSTIC, {f["path"] for f in select("base", model=model)["files"]})

    def test_partial_install_matches_seed_and_keeps_extras_off(self):
        manifest = select("base", extra_loras="1")
        extras = manifest["optional_loras"]
        paths = [item["path"] for item in extras]
        for ready in (paths, [paths[-1], "loras/unknown", paths[0], paths[0]], []):
            with self.subTest(ready=ready):
                rows = self.loader(extras="1", ready=ready)
                seed = seed_workflow(manifest, ready)
                source = next(n for n in seed["nodes"] if n["id"] == 554)
                linear = source["widgets_values"][0]["loras"]
                self.assertFalse(linear[0]["on"])
                self.assertEqual(rows, [dict(linear[0], on=True), *linear[1:]])
                self.assertEqual([("loras/" + r["name"], r["on"], r["sm"], r["sc"]) for r in rows[1:]],
                                 [(f["path"], False, f["strength"], f["strength"])
                                  for f in extras if f["path"] in ready])
        self.assertEqual(len(self.loader(extras="0", ready=paths)), 1)
