"""Offline contracts, including the two-row HTTP sequence (no GPU needed)."""
import asyncio
import importlib.util
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from foxhunter_batch_gui import build_prompt, run_batch, upload


def exported_fixture(*, mosaic=False):
    # Pull node classes and nested execution IDs from the shipped canvas. This
    # is a focused API-format fixture, not a recording or GPU execution.
    wf = json.loads((ROOT / "workflows/foxhunter_seed_hunter_v3.json").read_text(encoding="utf-8"))
    graphs = {g["id"]: g for g in wf["definitions"]["subgraphs"]}
    ns = {str(n["id"]): n for n in wf["nodes"]}
    nested = {f"{k}:{n['id']}": n for k, sg in ns.items() if sg["type"] in graphs
              for n in graphs[sg["type"]]["nodes"]}
    ns.update(nested)
    api = {k: {"class_type": n["type"], "inputs": {}} for k, n in ns.items()}
    api["5"]["inputs"].update({"ref_images.ref_image_1": ["417", 1], "ref_videos.ref_video_0": ["417", 9],
                               "prompt": ["365", 0], "vae": ["171:2", 0], "clip": ["171:3", 0]})
    api["604"]["inputs"].update(samples=["600", 0], model=["605", 0])
    api["600"]["inputs"].update(input_1=["125:12", 1], input_2=["133:129", 1], input_3=["143:139", 1])
    api["133:129"]["inputs"].update(noise=["133:128", 0])
    api["34"]["inputs"].update(save_output=False)
    if mosaic:
        links = {e[0]: [str(e[1]), e[2]] for e in wf["links"]}
        api["642"]["inputs"] = ns["642"]["widgets_values_named"]
        for key in ("643", "644", "645", "646", "647", "649"):
            api[key]["inputs"] = {p["name"]: links[p["link"]] for p in ns[key]["inputs"]}
        api["34"]["inputs"]["images"] = links[ns["34"]["inputs"][0]["link"]]
    else:
        # Legacy exports have no settings, filter, or report.
        for key in ("642", "643", "644", "645", "646", "647", "649"):
            del api[key]
    del api["459"]  # standard (RefMods bypassed) export
    del api["272"]  # FIRST FRAME bypassed
    api.pop("630", None)  # also cover exports from before LOOP was added
    return api


class BatchTests(unittest.TestCase):
    def test_mosaic_keeps_one_final_filter_after_decode_or_loop_trim(self):
        template = exported_fixture(mosaic=True)
        template["637"]["inputs"]["enabled"] = True
        for setting in ("OFF", "Fast", "Precision", "Ultra"):
            template["642"]["inputs"].update(mode=setting, coverage_preset="WIDE", confidence=.23, block_size=13)
            for enabled in (False, True):
                template["630"] = {"class_type": "FoxHunterLoopToggle", "inputs": {"enabled": enabled}}
                for mode in ("auto", "i2va", "ref2va", "loop"):
                    with self.subTest(setting=setting, enabled=enabled, mode=mode):
                        loop = mode == "loop" or (mode == "auto" and enabled)
                        graph = build_prompt(template, "new.png", "shot", "out", mode=mode)
                        self.assertEqual(graph["642"], template["642"])
                        self.assertEqual(graph["643"]["inputs"], {
                            "mosaic": ["642", 0], "images": ["900009" if loop else "900002", 0], "loop": loop})
                        self.assertEqual(graph["34"]["inputs"]["images"], ["643", 0])
                        self.assertEqual(graph["34"]["inputs"]["audio"], ["900009", 1] if loop else ["900003", 0])
                        self.assertEqual(graph["649"]["inputs"], {"source": ["643", 1]})
                        self.assertTrue({"630", "633", "644", "645", "646", "647"}.isdisjoint(graph))
        self.assertEqual(template["643"]["inputs"]["images"], ["633", 0])

    def test_mosaic_does_not_fall_back_to_uncensored_export_on_broken_wiring(self):
        for missing in ("642", "643", "link"):
            template = exported_fixture(mosaic=True)
            template["642"]["inputs"]["mode"] = "Precision"
            if missing == "link":
                template["34"]["inputs"]["images"] = ["633", 0]
            else:
                del template[missing]
            with self.assertRaisesRegex(ValueError, "モザイク"):
                build_prompt(template, "new.png", "shot", "out")

    def test_mosaic_detection_report_reaches_batch_status(self):
        template = exported_fixture(mosaic=True)
        template["642"]["inputs"]["mode"] = "Fast"
        events = []

        def request(base, path, data=None):
            if path == "/queue":
                return {"queue_running": [], "queue_pending": []}
            if path == "/prompt":
                self.assertEqual(data["prompt"]["649"]["inputs"]["source"], ["643", 1])
                return {"prompt_id": "job"}
            self.assertEqual(path, "/history/job")
            return {"job": {"status": {"status_str": "success", "completed": True},
                            "outputs": {"34": {"gifs": [{"type": "output", "filename": "ok.mp4"}]},
                                        "649": {"text": ["AutoMosaic Fast · check"]}}}}

        run_batch(template, [dict(image="a.png", prompt="test")], "test",
                  lambda *event: events.append(event), request=request)
        self.assertEqual(events[-1], (0, "保存済み", "ok.mp4\nAutoMosaic Fast · check"))

    def test_seed_attention_is_kept_on_preview_2_only_in_every_batch_mode(self):
        template = exported_fixture()
        # API export with #106 bypassed, both original sparse nodes enabled
        # and a separate upscale LoRA. #641's optional legacy input is lazy.
        template["402"]["inputs"]["model"] = ["554", 0]
        template["553"]["inputs"]["model"] = ["554", 0]
        template["403"]["inputs"]["model"] = ["553", 0]
        template["133:130"]["inputs"]["model"] = ["641", 0]
        template["135:29"]["inputs"]["model"] = ["403", 0]
        template["639"]["inputs"]["model"] = ["553", 0]
        template["637"]["inputs"]["enabled"] = True
        for method in ("OFF", "Sol-Attn", "Sol-Attn2"):
            settings = {"model": ["554", 0], "legacy": ["402", 0], "method": method, "beta": 1.6}
            template["641"] = {"class_type": "FoxHunterSeedAttention", "inputs": settings}
            for mode in ("auto", "i2va", "ref2va", "loop"):
                with self.subTest(method=method, mode=mode):
                    graph = build_prompt(template, "new.png", "shot", "out", mode=mode)
                    self.assertEqual(graph["641"]["inputs"], settings)
                    self.assertEqual(graph["133:130"]["inputs"]["model"], ["641", 0])
                    self.assertEqual(graph["402"]["inputs"]["model"], ["554", 0])
                    self.assertEqual(graph["135:29"]["inputs"]["model"], ["403", 0])
                    self.assertEqual(graph["403"]["inputs"]["model"], ["553", 0])
                    self.assertEqual(graph["553"]["inputs"]["model"], ["554", 0])
                    if mode != "loop":
                        self.assertEqual(graph["639"]["inputs"]["model"], ["553", 0])
        del template["641"]["inputs"]["legacy"]
        graph = build_prompt(template, "new.png", "shot", "out")
        self.assertNotIn("402", graph)
        self.assertEqual(graph["641"]["inputs"]["method"], "Sol-Attn2")

    def test_old_export_keeps_its_original_preview_model(self):
        template = exported_fixture()
        template.pop("641", None)
        template["133:130"]["inputs"]["model"] = ["554", 0]
        graph = build_prompt(template, "a.png", "A", "out")
        self.assertEqual(graph["133:130"]["inputs"]["model"], ["554", 0])
        self.assertNotIn("641", graph)

    def test_hq_rebuilds_the_ref_and_routes_only_sample_2_in_both_modes(self):
        template = exported_fixture()
        template["637"]["inputs"].update(enabled=True, loop=["630", 0])
        template["638"]["inputs"]["positive"] = ["471", 0]
        template["639"]["inputs"].update(model=["554", 0], noise=["640", 0],
                                        baseline=["600", 0], positive=["471", 0])
        for mode in ("i2va", "ref2va"):
            graph = build_prompt(template, "new.png", "shot", "out", mode=mode)
            self.assertFalse(graph["637"]["inputs"]["loop"])
            self.assertEqual(graph["638"]["inputs"]["positive"], ["5", 0])
            self.assertEqual(graph["639"]["inputs"]["baseline"], ["133:129", 1])
            self.assertEqual(graph["639"]["inputs"]["positive"], ["638", 0])
            self.assertEqual(graph["639"]["inputs"]["legacy"], ["135:26", 0])
            self.assertEqual(graph["900002"]["class_type"], "FoxHunterLinearDecode")
            self.assertEqual(graph["900003"]["inputs"]["samples"], ["639", 0])
            self.assertEqual(graph["133:130"]["inputs"]["conditioning"],
                             ["900006" if mode == "i2va" else "638", 0])
            if mode == "i2va":
                self.assertEqual(graph["900006"]["inputs"]["positive"], ["638", 0])
            self.assertFalse({"417", "471", "600"} & graph.keys())
        self.assertNotIn("639", build_prompt(template, "new.png", "loop", "out", mode="loop"))
        template["637"]["inputs"]["enabled"] = False
        self.assertNotIn("639", build_prompt(template, "new.png", "old", "out", mode="i2va"))

    def test_only_sample2_to_upscaled_av_and_file(self):
        template = exported_fixture()
        graph = build_prompt(template, "pics/two.png", "row two", "out/two")
        self.assertEqual({k for k,v in graph.items() if v["class_type"] == "SamplerCustomAdvanced"}, {"133:129", "135:26"})
        self.assertEqual(graph["604"]["inputs"]["samples"], ["133:129", 1])
        self.assertEqual(graph["135:26"]["inputs"]["latent_image"], ["604", 0])
        for name, vae in (("images", "171:2"), ("audio", "171:1")):
            key, _ = graph["34"]["inputs"][name]
            self.assertEqual(graph[key]["inputs"], {"samples":["135:26",0], "vae":[vae,0]})
        self.assertTrue(graph["34"]["inputs"]["save_output"])
        self.assertEqual(graph["900001"]["inputs"]["image"], "pics/two.png")
        self.assertEqual(graph["5"]["inputs"]["prompt"], "row two")
        self.assertEqual([k for k in graph["5"]["inputs"] if k.startswith("ref_")], ["ref_images.ref_image_0"])
        self.assertNotIn("417", graph)
        self.assertNotIn("MiniMaxH3AddGuide", {n["class_type"] for n in graph.values()})
        self.assertFalse(template["34"]["inputs"]["save_output"])
        self.assertEqual(graph["133:129"]["inputs"]["sigmas"], ["22:7", 0])
        template["459"] = {"class_type":"MiniMaxH3RefModApply", "inputs":{"mods":["458",0]}}
        with_mod = build_prompt(template, "a.png", "A", "test")
        self.assertEqual(with_mod["135:29"]["inputs"]["conditioning"], ["459",0])
        self.assertIn("458", with_mod)

    def test_first_frame_is_local_to_each_row_and_first_pass(self):
        template = exported_fixture()
        template["272"] = {"class_type":"MiniMaxH3AddGuide", "inputs":{
            "image":["274",0], "frame_idx":0, "positive":["459",0], "latent":["254",0]}}
        template["274"]["inputs"]["image"] = ["417", 0]
        template["459"] = {"class_type":"MiniMaxH3RefModApply", "inputs":{"mods":["458",0]}}
        template["133:130"]["inputs"]["conditioning"] = ["272",0]
        for name in ("one.png", "two.jpg"):
            graph = build_prompt(template, name, name, "out")
            self.assertTrue({"272","274","417","254","279"}.isdisjoint(graph))
            self.assertEqual(graph["900001"]["inputs"]["image"], name)
            self.assertEqual(graph["5"]["inputs"]["ref_images.ref_image_0"], ["900001",0])
            guide, = [k for k,n in graph.items() if n["class_type"] == "MiniMaxH3AddGuide"]
            self.assertEqual(graph["133:130"]["inputs"]["conditioning"], [guide,0])
            self.assertEqual(graph["135:29"]["inputs"]["conditioning"], ["459",0])
            self.assertEqual(graph[guide]["inputs"], {"positive":["459",0], "image":["900005",0],
                "frame_idx":0, "latent":["5",1], "vae":["171:2",0]})
            size = graph["900004"]["inputs"]
            resize = graph["900005"]["inputs"]
            self.assertEqual(size["image"], resize["image"])
            self.assertEqual(resize["image"], ["900001",0])
            self.assertEqual((resize["width"], resize["height"]), (["900004",0], ["900004",1]))
        self.assertEqual(template["272"]["inputs"]["image"], ["274",0])
        ref_only = build_prompt(template, "a.png", "A", "out", mode="ref2va")
        self.assertEqual(ref_only["133:130"]["inputs"]["conditioning"], ["459",0])
        self.assertNotIn("900006", ref_only)

    def test_loop_guides_both_passes_and_finishes_only_final_av(self):
        template = exported_fixture()
        template["630"] = {"class_type":"FoxHunterLoopToggle", "inputs":{"enabled":True}}
        template["272"] = {"class_type":"MiniMaxH3AddGuide", "inputs":{"image":["417",0]}}
        for guider, guide in (("133:130", "631"), ("135:29", "632")):
            template[guider]["inputs"]["conditioning"] = [guide, 0]
            template[guide] = {"class_type":"FoxHunterLoopGuide", "inputs":{
                "enabled":["630",0], "image":["417",0]}}
        template["633"] = {"class_type":"FoxHunterLoopFinish", "inputs":{"enabled":["630",0]}}
        template["34"]["inputs"].update(images=["633",0], audio=["633",1], trim_to_audio=["630",0])
        for name, base in (("one.png", "5"), ("two.jpg", "459")):
            if base == "459":
                template["459"] = {"class_type":"MiniMaxH3RefModApply", "inputs":{"mods":["458",0]}}
            graph = build_prompt(template, name, name, "out")
            self.assertTrue({"272","417","630","631","632","633"}.isdisjoint(graph))
            self.assertIs(graph["34"]["inputs"]["trim_to_audio"], True)
            self.assertEqual(graph["900001"]["inputs"]["image"], name)
            self.assertEqual(graph["5"]["inputs"]["ref_images.ref_image_0"], ["900001",0])
            for guider, latent in (("133:130", ["5",1]), ("135:29", ["604",0])):
                guide, slot = graph[guider]["inputs"]["conditioning"]
                self.assertEqual(slot, 0)
                self.assertEqual(graph[guide], {"class_type":"FoxHunterLoopGuide", "inputs":{
                    "positive":[base,0], "image":["900001",0], "enabled":True,
                    "latent":latent, "vae":["171:2",0]}})
            if base == "459":
                self.assertEqual(graph["459"]["inputs"]["conditioning"], ["5",0])
            self.assertEqual(graph["604"]["inputs"]["samples"], ["133:129",1])
            finish, = [k for k,n in graph.items() if n["class_type"] == "FoxHunterLoopFinish"]
            save = graph["34"]["inputs"]
            self.assertEqual((save["images"], save["audio"]), ([finish,0], [finish,1]))
            self.assertEqual(graph[finish]["inputs"], {"images":["900002",0], "audio":["900003",0],
                                                      "fps":24.0, "enabled":True})
            self.assertEqual(save["frame_rate"], 24)
            for decoder in ("900002", "900003"):
                self.assertEqual(graph[decoder]["inputs"]["samples"], ["135:26",0])
        self.assertEqual(template["34"]["inputs"]["images"], ["633",0])
        self.assertEqual(template["631"]["inputs"]["image"], ["417",0])

    def test_loop_selection_and_overrides(self):
        template = exported_fixture()
        def classes(mode="auto"):
            graph = build_prompt(template, "a.png", "A", "out", mode=mode)
            return [n["class_type"] for n in graph.values()]

        self.assertEqual(classes("loop").count("FoxHunterLoopGuide"), 2)
        template["630"] = {"class_type":"FoxHunterLoopToggle", "inputs":{"enabled":False}}
        self.assertNotIn("FoxHunterLoopFinish", classes())
        self.assertIn("FoxHunterLoopFinish", classes("loop"))
        template["272"] = {"class_type":"MiniMaxH3AddGuide", "inputs":{}}
        self.assertIn("MiniMaxH3AddGuide", classes())
        template["630"]["inputs"]["enabled"] = True
        template["34"]["inputs"]["trim_to_audio"] = ["630",0]
        self.assertIn("FoxHunterLoopFinish", classes())
        for mode in ("ref2va", "i2va"):
            nodes = classes(mode)
            self.assertNotIn("FoxHunterLoopGuide", nodes)
            self.assertNotIn("FoxHunterLoopFinish", nodes)
            self.assertNotIn("FoxHunterLoopToggle", nodes)
            self.assertEqual("MiniMaxH3AddGuide" in nodes, mode == "i2va")
        template["630"]["inputs"]["enabled"] = ["7",0]
        with self.assertRaisesRegex(ValueError, "LOOP"):
            classes()
        template["900009"] = {"class_type":"LoadImage", "inputs":{}}
        with self.assertRaisesRegex(ValueError, "Batch"):
            classes("loop")

    def test_invalid_export_is_not_queued(self):
        template = exported_fixture()
        template["272"] = None
        with self.assertRaisesRegex(ValueError, "FIRST FRAME"):
            build_prompt(template, "a.png", "a", "x")
        del template["272"]
        del template["133:129"]
        with self.assertRaisesRegex(ValueError, "Preview #2"):
            build_prompt(template, "a.png", "a", "x")

    def test_http_upload_serial_save_barrier_and_stop(self):
        for outcome in ("success", "oom", "no_file", "cancel"):
            with self.subTest(outcome=outcome):
                prompts, completed, releases, uploads, status, polled = [], [], [], [], [], set()
                class Server(BaseHTTPRequestHandler):
                    def reply(self, value=None):
                        self.send_response(200); self.end_headers()
                        if value is not None:
                            self.wfile.write(json.dumps(value).encode())

                    def do_POST(self):
                        raw = self.rfile.read(int(self.headers["Content-Length"]))
                        if self.path == "/upload/image":
                            uploads.append(raw)
                            return self.reply({"subfolder":"batch", "name":"a.png"})
                        if self.path == "/free":
                            releases.append(len(completed))
                            return self.reply()
                        assert self.path == "/prompt"
                        assert len(prompts) == len(completed), "second prompt sent before first saved"
                        prompts.append(json.loads(raw)["prompt"])
                        self.reply({"prompt_id":str(len(prompts))})

                    def do_GET(self):
                        if self.path == "/queue":
                            running = [[0,str(len(prompts))]] if len(prompts) > len(completed) and outcome != "cancel" else []
                            return self.reply({"queue_running":running, "queue_pending":[]})
                        assert self.path.startswith("/history/")
                        job = self.path.rsplit("/", 1)[-1]
                        if outcome == "cancel" or job not in polled:
                            polled.add(job)
                            return self.reply({})
                        if outcome == "oom":
                            return self.reply({job:{"status":{"completed":False, "status_str":"error",
                                "messages":[["execution_error", {"exception_message":"OOM"}]]}}})
                        completed.append(job)
                        self.reply({job:{"status":{"completed":True,"status_str":"success"},
                                         "outputs":{"34":{"gifs":[{"filename":"result.mp4",
                                             "type":"temp" if outcome == "no_file" else "output"}]}}}})

                    def log_message(self, *args):
                        pass
                with HTTPServer(("127.0.0.1", 0), Server) as server:
                    t = threading.Thread(target=server.serve_forever, daemon=True); t.start()
                    try:
                        base = f"http://127.0.0.1:{server.server_port}"
                        with tempfile.TemporaryDirectory() as d:
                            p = Path(d) / "同名.png"; p.write_bytes(b"fake-test-only")
                            self.assertEqual(upload(base, p), "batch/a.png")
                        self.assertIn(b'Content-Disposition: form-data; name="image"', uploads[0])
                        rows = [{"image":"batch/a.png", "prompt":"one"}, {"image":"b.png","prompt":"two"}]
                        run_batch(exported_fixture(), rows, base, lambda *event: status.append(event),
                                  pause=lambda _: None, mode="i2va")
                    finally:
                        server.shutdown(); t.join()
                if outcome == "success":
                    for graph in prompts:
                        self.assertEqual(graph["900006"]["inputs"]["positive"], ["5",0])
                        self.assertEqual(graph["900006"]["inputs"]["frame_idx"], 0)
                        self.assertEqual(graph["135:29"]["inputs"]["conditioning"], ["5",0])
                    self.assertEqual([g["5"]["inputs"]["prompt"] for g in prompts], ["one","two"])
                    self.assertEqual([g["900001"]["inputs"]["image"] for g in prompts], ["batch/a.png","b.png"])
                    self.assertEqual(releases,[1])
                    self.assertEqual([i for i, s, _ in status if s == "保存済み"], [0,1])
                else:
                    self.assertEqual(len(prompts), 1)
                    self.assertEqual(status[-1][:2], (0, "停止"))
                    self.assertEqual(releases, [])


@unittest.skipUnless(importlib.util.find_spec("aiohttp"), "aiohttp is part of the ComfyUI runtime")
class PodPanelTests(unittest.IsolatedAsyncioTestCase):
    async def test_server_runs_without_browser_and_rejects_second_start(self):
        from aiohttp import web
        from aiohttp.test_utils import TestClient, TestServer
        from types import SimpleNamespace
        sys.path.insert(0, str(ROOT / "custom_nodes"))
        from foxhunter_compat.batch_routes import register

        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "in.png").write_bytes(b"mock")
            app = web.Application()
            routes = web.RouteTableDef()
            register(SimpleNamespace(routes=routes), tmp)
            posted = asyncio.Event()
            finish = asyncio.Event()
            @routes.post("/prompt")
            async def create(request):
                prompt = (await request.json())["prompt"]
                self.assertEqual(prompt["900001"]["inputs"]["image"], "in.png")
                self.assertEqual(prompt["900006"]["inputs"]["frame_idx"], 0)
                posted.set()
                return web.json_response({"prompt_id":"fake"})

            @routes.get("/history/fake")
            async def history(request):
                await asyncio.wait_for(finish.wait(), 5)
                return web.json_response({"fake":{"status":{"completed":True,"status_str":"success"},
                    "outputs":{"34":{"gifs":[{"filename":"final.mp4","type":"output"}]}}}})

            app.add_routes(routes)
            async with TestClient(TestServer(app)) as client:
                row = {"image":"in.png","prompt":"a"}
                graph = exported_fixture()
                bad = await client.post("/foxhunter/batch", json={"rows":[dict(row, image="../other.png")],"graph":graph})
                self.assertEqual(bad.status, 400)
                invalid = await client.post("/foxhunter/batch", json={"rows":[row],"graph":graph,"mode":"unknown"})
                self.assertEqual(invalid.status, 400)
                res = await client.post("/foxhunter/batch", json={"rows":[row],"graph":graph,"mode":"i2va"})
                self.assertEqual(res.status, 200)
                job = (await res.json())["id"]
                await asyncio.wait_for(posted.wait(), 5)
                second = await client.post("/foxhunter/batch", json={"rows":[row],"graph":graph})
                self.assertEqual(second.status, 409)
                finish.set()
                for _ in range(100):
                    state = await (await client.get("/foxhunter/batch/current")).json()
                    if not state["running"]:
                        break
                    await asyncio.sleep(.02)
                self.assertEqual(state["id"], job)
                self.assertEqual(state["mode"], "i2va")
                self.assertEqual(state["rows"][0]["state"], "保存済み")


if __name__ == "__main__":
    unittest.main()
