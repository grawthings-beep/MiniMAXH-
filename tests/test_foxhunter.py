"""Offline safety checks for the imported FoxFur Seed Hunter profile."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "custom_nodes"))
from extract_foxhunter_rife import extract  # noqa: E402
from download_foxhunter_hf import download as download_private_hf, validate_asset  # noqa: E402
from download_foxhunter_models import download_groups, optional_lora, public_manifest  # noqa: E402
from verify_foxhunter import validate  # noqa: E402
from foxhunter_profiles import plan_downloads, select, seed_workflow  # noqa: E402
from build_foxhunter_extend import build as build_extend  # noqa: E402
import preflight  # noqa: E402
import download_foxhunter_models as downloader  # noqa: E402
from foxhunter_compat import NODE_CLASS_MAPPINGS  # noqa: E402


class FoxHunterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workflow = json.loads((ROOT / "workflows/foxhunter_seed_hunter_v3.json").read_text(encoding="utf-8"))
        cls.manifest = json.loads((ROOT / "manifests/foxhunter_models.json").read_text(encoding="utf-8"))

    def test_workflow_and_model_contract(self):
        validate(self.workflow, self.manifest)

    def test_checkpoint_switch_binds_download_seed_and_extension(self):
        for key, suffix, size, digest, steps, shift in (
            ("eros-beta5", "beta5_w4a8_14gb_optimized", 13997668774, "a8067999", 8, 7),
            ("singularity-v3-turbo", "TurboFusion8s_pruned_int8_convrot", 21054892728, "2299f731", 8, 3),
            ("singularity-v3-raw", "10ErosMaxRaw_ref2va_pruned_int8_convrot", 21054892664, "0935e5a5", 20, 3),
        ):
            base = select("base", model=key)
            asset, = [f for f in base["files"] if f["path"].startswith("diffusion_models/")]
            name = asset["path"].split("/")[1]
            self.assertTrue(name.endswith(suffix + ".safetensors"))
            self.assertEqual(asset["size"], size)
            self.assertRegex(asset["source_url"], r"/resolve/[a-f0-9]{40}/" + name + "$")
            self.assertTrue(asset["sha256"].startswith(digest))
            self.assertTrue(asset["verify_sha256"])
            for mode, count in (("base", 1), ("all", 2)):
                with self.subTest(model=key, mode=mode):
                    manifest = select(mode, extra_loras="1" if mode == "all" else "0", model=key)
                    self.assertEqual(manifest["total_bytes"], sum(f["size"] for f in manifest["files"]))
                    self.assertEqual(len([f for f in manifest["files"] if f["path"].startswith("diffusion_models/")]), count)
                    self.assertIn(asset, download_groups(manifest)["ranges"]["files"])
                    self.assertEqual([f for f in manifest["files"] if f != asset],
                                     [f for f in select(mode)["files"] if f != self.manifest["files"][0]])
                    seed = seed_workflow(manifest)
                    validate(seed, base)
                    n = {node["id"]: node for node in seed["nodes"]}
                    self.assertEqual(n[171]["widgets_values"][0], name)
                    self.assertEqual(n[22]["widgets_values_named"]["value_1"], steps)
                    self.assertEqual(n[597]["properties"]["slidersState"]["sliders"][2]["value"], steps)
                    self.assertEqual(n[195]["widgets_values"], [12, shift])
                    settings = next(g for g in seed["definitions"]["subgraphs"] if g["id"] == n[22]["type"])
                    nested = {node["type"]: node["widgets_values"] for node in settings["nodes"]}
                    self.assertEqual(nested["BasicScheduler"], ["simple", steps, 1])
                    self.assertEqual(nested["INTConstant"], [steps])
                    self.assertEqual(nested["KSamplerSelect"], ["euler"])
                    self.assertEqual(len(n[554]["widgets_values"][0]["loras"]), 7 if mode == "all" else 1)
                    self.assertEqual(seed["links"], self.workflow["links"])
            ext = build_extend(key)
            n = {node["id"]: node["widgets_values"] for node in ext["nodes"]}
            self.assertEqual(n[18], [name, "default"])
            self.assertEqual(n[20], [12, shift])
            self.assertEqual(n[40], ["simple", steps, 1.0])
            self.assertEqual(n[60], [4, 0.35])
            self.assertEqual(ext["links"], build_extend()["links"])
            for mode in ("swap", "anime"):
                self.assertEqual(select(mode, model=key), select(mode))
        with self.assertRaisesRegex(ValueError, "H3_FOXHUNTER_MODEL"):
            select("all", model="singularity-v3-typo")
        with self.assertRaises(AssertionError):
            validate(seed_workflow(select("base", model="singularity-v3-raw")), self.manifest)

    def test_seed_extra_loras(self):
        for mode in ("base", "all"):
            original = select(mode)
            manifest = select(mode, extra_loras="1")
            self.assertEqual(download_groups(manifest)["ranges"]["files"],
                             download_groups(original)["ranges"]["files"])
            self.assertEqual(manifest["total_bytes"], original["total_bytes"])
            extras = manifest["optional_loras"]
            self.assertEqual(sum(f["size"] for f in extras), 753360376)
            self.assertEqual(len(extras), 6)
            for item, (version, name, digest) in zip(extras[3:], [
                ("2834417/3268303", "HMNSFW-AIO-V2.5.safetensors",
                 "a07732a84fd733085eb5d910f602f918fa7a3658117116927e4329f5951a9d2d"),
                ("2880033/3255024", "ass_jiggle_H3_i2v_v1.0.safetensors",
                 "384ae177b1545b2d5782420de12395d9ec50455b9f245965b7b28be4c7e12273"),
                ("1707303/3378450", "h3_base_dildo_v1.0_9250.safetensors",
                 "7225366303616fb9cd432c3e3d2fcca7878cc4768c6fb1f6d0131e2f47939051"),
            ]):
                self.assertTrue(item["source_url"].endswith(f"/{version}/{name}"))
                self.assertEqual(item["path"], f"loras/MINIMAX/{name}")
                self.assertEqual(item["sha256"], digest)
            for item in extras:
                self.assertTrue(item["verify_sha256"])
                self.assertRegex(item["sha256"], r"^[a-f0-9]{64}$")
                self.assertRegex(item["source_url"], r"^https://huggingface\.co/[^/]+/[^/]+/resolve/[a-f0-9]{40}/")
            workflow = seed_workflow(manifest)
            validate(workflow, self.manifest)
            nodes = {n["id"]: n for n in workflow["nodes"]}
            rows = nodes[554]["widgets_values"][0]["loras"]
            self.assertEqual(["loras/" + r["name"] for r in rows[1:]], [f["path"] for f in extras])
            self.assertFalse(any(r["on"] for r in rows))
            self.assertEqual([r["sm"] for r in rows], [0.5, -1.0, 0.6, 0.6, 0.6, 0.8, 1.0])
            self.assertTrue(all(r["sm"] == r["sc"] for r in rows))
            self.assertEqual(len({r["id"] for r in rows}), len(rows))
            self.assertEqual(workflow["links"], self.workflow["links"])
        for mode in ("swap", "anime"):
            self.assertEqual(select(mode), select(mode, extra_loras="1"))
        with self.assertRaises(ValueError):
            select("base", extra_loras="yes")

    def test_restart_only_counts_missing_or_unverified_required_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = [dict(path=name, size=4, sha256=hashlib.sha256(b"good").hexdigest())
                     for name in ("ok", "bad", "missing", "short", "partial")]
            manifest = dict(files=files, total_bytes=20)
            (root/"ok").write_bytes(b"good")
            (root/"bad").write_bytes(b"oops")
            (root/"short").write_bytes(b"x")
            (root/"partial").write_bytes(b"good")
            (root/"partial.aria2").touch()
            plan = plan_downloads(manifest, root, "sha256")
            self.assertEqual(plan["cached"], files[:1])
            self.assertEqual(plan["files"], files[1:])
            self.assertEqual(plan["total_bytes"], 16)
            self.assertEqual(plan_downloads(manifest, root, "size")["total_bytes"], 12)
            files[1]["verify_sha256"] = True
            self.assertEqual(plan_downloads(manifest, root, "size")["total_bytes"], 16)

    def test_all_restart_preflight_and_optional_failure(self):
        manifest = select("all", extra_loras="1")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            selected = root/"selected.json"
            ready = root/"ready"
            selected.write_text(json.dumps(manifest))
            with patch.object(preflight, "query_gpu", return_value=("GPU", 32, "595")), \
                    patch.object(preflight, "memory_gib", return_value=251), \
                    patch.object(preflight, "query_acceleration", return_value={"gpu_access": True}), \
                    patch.object(preflight.shutil, "disk_usage", return_value=types.SimpleNamespace(free=60.9*1024**3)), \
                    patch.object(sys, "argv", ["preflight", "--manifest", str(selected), "--model-dir", tmp]):
                self.assertEqual(preflight.main(), 1)
                with patch("foxhunter_profiles.verify_one", return_value=("cached", "ok")):
                    plan = plan_downloads(manifest, root, "size")
                self.assertEqual(plan["total_bytes"], 0)
                selected.write_text(json.dumps(plan))
                self.assertEqual(preflight.main(), 0)

            # Keep the real file checks, but use a tiny local stand-in for the 63 GB cache.
            (root/"required").write_bytes(b"ok")
            plan["cached"] = [dict(path="required", size=2)]
            selected.write_text(json.dumps(plan))
            with patch.dict("os.environ", {"H3_LICKING_LIPS": "0"}), \
                    patch.object(sys, "argv", ["download", "--manifest", str(selected), "--root", tmp,
                                               "--ready-loras", str(ready)]), \
                    patch.object(downloader.subprocess, "run", side_effect=subprocess.CalledProcessError(22, "403")), \
                    patch.object(downloader.subprocess, "Popen") as mandatory:
                downloader.main()
                mandatory.assert_not_called()
                self.assertEqual(ready.read_text(), "")
                (root/"required").write_bytes(b"x")
                with self.assertRaisesRegex(RuntimeError, "Incomplete FoxHunter model"):
                    downloader.main()

    def test_optional_403_and_wrong_hash_skip_only_failed_rows(self):
        manifest = select("all", extra_loras="1")
        first, furry, *_, last = manifest["optional_loras"]
        with tempfile.TemporaryDirectory() as tmp, patch("download_foxhunter_models.subprocess.run") as run:
            root = Path(tmp)
            run.side_effect = subprocess.CalledProcessError(22, "HTTP 403")
            self.assertIsNone(optional_lora(furry, root))
            self.assertFalse((root / furry["path"]).exists())
            partial = root / (furry["path"] + ".part")
            partial.write_bytes(b"broken")
            run.side_effect = None
            self.assertIsNone(optional_lora(dict(furry, size=6), root))
            self.assertFalse((root / furry["path"]).exists())
        wf = seed_workflow(manifest, [first["path"], last["path"]])
        validate(wf, self.manifest)
        rows = next(n for n in wf["nodes"] if n["id"] == 554)["widgets_values"][0]["loras"]
        self.assertEqual(["loras/" + row["name"] for row in rows[1:]], [first["path"], last["path"]])
        wf = seed_workflow(manifest, [])
        validate(wf, self.manifest)
        self.assertEqual(len(next(n for n in wf["nodes"] if n["id"] == 554)["widgets_values"][0]["loras"]), 1)

    def test_public_downloads_are_disjoint_and_verified_once(self):
        groups = download_groups(self.manifest)
        self.assertEqual(set(groups), {"ranges", "xet"})
        files = [f for group in groups.values() for f in group["files"]]
        self.assertCountEqual(files, public_manifest(self.manifest)["files"])
        self.assertGreater(groups["ranges"]["total_bytes"], 13_000_000_000)
        self.assertGreater(groups["xet"]["total_bytes"], 15_000_000_000)
        self.assertTrue(all(f["verify_sha256"] for f in groups["ranges"]["files"]))
        self.assertFalse(any("source_url" in f for f in groups["xet"]["files"]))

    def test_private_lora_is_excluded_from_public_parallel_manifest(self):
        public = public_manifest(self.manifest)
        self.assertEqual(len(public["files"]), 8)
        self.assertEqual(public["total_bytes"], sum(f["size"] for f in public["files"]))
        self.assertFalse(any(f.get("auth") == "hf" for f in public["files"]))
        self.assertTrue(any("10Eros_Max" in f["path"] for f in public["files"]))

    def test_private_lora_location_is_pinned_and_safe(self):
        asset = next(f for f in self.manifest["files"] if f.get("auth") == "hf")
        validate_asset(asset)
        for change in ({"path": "loras/../bad.safetensors"},
                       {"source_path": "../bad.safetensors"},
                       {"source_repo_id": "https://huggingface.co/bad"},
                       {"sha256": "0"}):
            with self.subTest(change=change), self.assertRaises((ValueError, KeyError)):
                validate_asset({**asset, **change})

    def test_private_hf_lora_download_verifies_before_publish(self):
        (ROOT / ".test-tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".test-tmp") as temporary:
            root = Path(temporary)
            header = json.dumps({"test.weight": {
                "dtype": "F32", "shape": [1], "data_offsets": [0, 4]
            }}).encode()
            payload = len(header).to_bytes(8, "little") + header + b"\0" * 4
            cached = root / "cached.safetensors"
            cached.write_bytes(payload)
            asset = {
                "path": "loras/MINIMAX/test.safetensors", "auth": "hf",
                "source_repo_id": "example/test", "source_path": "test.safetensors",
                "source_revision": "main", "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
            fake_hub = types.SimpleNamespace(
                HfApi=lambda **_: types.SimpleNamespace(
                    model_info=lambda *_args, **_kwargs: types.SimpleNamespace(sha="a" * 40)
                ),
                hf_hub_download=lambda **_: cached,
            )
            with patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
                download_private_hf(asset, root, "not-logged-token", 1)
            self.assertEqual((root / asset["path"]).read_bytes(), payload)
            self.assertFalse((root / "loras/MINIMAX/test.safetensors.part").exists())

    def test_small_easy_use_compat_nodes(self):
        self.assertEqual(NODE_CLASS_MAPPINGS["easy seed"]().doit(42), (42,))
        choice = NODE_CLASS_MAPPINGS["easy ifElse"]()
        self.assertEqual(choice.check_lazy_status(True, None, "other"), ["on_true"])
        self.assertEqual(choice.choose(True, "yes", "no"), ("yes",))
        self.assertEqual(choice.choose(False, "yes", "no"), ("no",))

    def test_missing_lora_is_rejected(self):
        workflow = copy.deepcopy(self.workflow)
        next(n for n in workflow["nodes"] if n["id"] == 554)["widgets_values"][0]["loras"][0]["name"] = "missing.safetensors"
        with self.assertRaises(AssertionError):
            validate(workflow, self.manifest)

    def test_missing_model_is_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["files"] = manifest["files"][:-1]
        manifest["total_bytes"] = sum(item["size"] for item in manifest["files"])
        with self.assertRaises(AssertionError):
            validate(self.workflow, manifest)

    def test_rife_extraction_uses_only_model_member(self):
        (ROOT / ".test-tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".test-tmp") as temporary:
            root = Path(temporary)
            archive = root / "rife.zip"
            model = b"R" * 1_000_001
            with zipfile.ZipFile(archive, "w") as bundle:
                bundle.writestr("RIFEv4.26_0921/train_log/flownet.pkl", model)
                bundle.writestr("../../should-not-extract.txt", "no")
            destination = root / "models/rife/flownet.pkl"
            extract(archive, destination)
            self.assertEqual(destination.read_bytes(), model)
            self.assertFalse((root / "should-not-extract.txt").exists())


if __name__ == "__main__":
    unittest.main()
