"""Sequential FoxHunter runner. No GPU libraries and no additional dependencies."""

import copy
import json
import re
import time
import uuid
from urllib.error import HTTPError
from urllib.request import Request, urlopen

PERFECT = {"bridge": "A - AV Bridge", "circular": "B - Circular Padding", "time": "C - Circular Time"}
COMPARISONS = {"compare": ("bridge", "circular"), "compare_bc": ("circular", "time"),
               "compare_abc": ("bridge", "circular", "time")}


def resolve_mode(template, mode="auto"):
    """Explicit batch modes override 00; LOOP takes priority over FIRST FRAME."""
    switch = template.get("3")
    if isinstance(switch, dict) and switch.get("class_type") == "FoxHunterLoopMethod":
        if mode == "auto":
            mode = next((k for k, v in PERFECT.items() if switch.get("inputs", {}).get("method") == v), None)
        if mode not in PERFECT and mode not in COMPARISONS:
            raise ValueError("04では A / B / C または比較方式を指定してください。")
        branches = COMPARISONS.get(mode, (mode,))
        duration = template["2"]["inputs"]["duration"]
        if mode != "bridge" and duration in ("5 s (A only)", "13.5 s (A only)"):
            raise ValueError("5秒・13.5秒はA専用です。")
        if "bridge" in branches and duration in ("14.875 s (B only)", "14.875 s (B / C)"):
            raise ValueError("14.875秒はB/C専用です。")
        if "time" in branches and "33" in template:
            ports = template["33"].get("inputs", {})
            if ports.get("c_images") != ["46", 0] or ports.get("c_audio") != ["46", 1]:
                raise ValueError("Cは新しい04で利用できます。ワークフロー一覧から開き直してください。")
        return mode
    if mode not in ("auto", "i2va", "ref2va", "loop"):
        raise ValueError("一括生成のモードは auto / i2va / ref2va / loop を指定してください。")
    if mode != "auto":
        return mode
    toggle = template.get("630")
    if isinstance(toggle, dict) and toggle.get("class_type") == "FoxHunterLoopToggle":
        enabled = toggle.get("inputs", {}).get("enabled")
        if not isinstance(enabled, bool):
            raise ValueError("LOOP (#630) を判定できません。一括生成のモードを手動で選択してください。")
        if enabled:
            return "loop"
    # The compiled 00 export omits #272 when FIRST FRAME is bypassed.
    if "272" not in template:
        return "ref2va"
    guide = template["272"]
    if not isinstance(guide, dict) or guide.get("class_type") != "MiniMaxH3AddGuide":
        raise ValueError("FIRST FRAME (#272) を判定できません。I2VA または Ref2VA を選択してください。")
    return "i2va"


def _mosaic_filter(graph, perfect):
    """Accept pre-mosaic exports; never silently prune a configured filter."""
    settings, key = ("50", "51") if perfect else ("642", "643")
    save = graph.get("34", {}).get("inputs", {})
    classes = {"FoxHunterMosaicSettings", "FoxHunterMosaic", "FoxHunterMosaicPreview"}
    if save.get("images") != [key, 0] and not any(
            isinstance(node, dict) and node.get("class_type") in classes for node in graph.values()):
        return None
    panel = graph.get(settings, {})
    node = graph.get(key, {})
    if (panel.get("class_type") != "FoxHunterMosaicSettings" or not panel.get("inputs", {}).get("mode")
            or node.get("class_type") != "FoxHunterMosaic"
            or node.get("inputs", {}).get("mosaic") != [settings, 0] or save.get("images") != [key, 0]):
        raise ValueError(f"モザイク設定 #{settings} → #{key} → 保存 #34 の配線を確認してください。")
    return key


def build_prompt(template, image, prompt, prefix, *, mode="auto"):
    """Work from the *compiled* FoxHunter graph, retaining sampler/model settings."""
    if not isinstance(template, dict) or isinstance(template.get("nodes"), list):
        raise ValueError("通常のワークフローJSONではなく Export (API) で保存したJSONを指定してください。")
    mode = resolve_mode(template, mode)
    graph = copy.deepcopy(template)
    mosaic = _mosaic_filter(graph, mode in PERFECT)
    if mode in PERFECT:
        for key, kind in (("1", "LoadImage"), ("2", "FoxHunterLoopPlan"), ("33", "FoxHunterPerfectSelect"),
                          ("35", "FoxHunterPerfectFinish"), ("34", "VHS_VideoCombine")):
            if graph.get(key, {}).get("class_type") != kind:
                raise ValueError("04の標準配線を確認してください: " + kind)
        graph["1"]["inputs"]["image"] = image
        graph["2"]["inputs"]["prompt"] = prompt
        graph["3"]["inputs"]["method"] = PERFECT[mode]
        graph["34"]["inputs"].update(filename_prefix=prefix + "_" + mode, save_output=True)
        graph.pop("36", None)  # no temporary two-cycle movie during bulk jobs
        if mosaic:
            graph[mosaic]["inputs"].update(images=["35", 0], loop=True)
            if graph.get("52", {}).get("class_type") == "FoxHunterMosaicPreview":
                graph.pop("52")
            for key in ("47", "48"):
                graph[key]["inputs"]["images"] = [mosaic, 0]
        return graph
    if mode in COMPARISONS:
        raise ValueError("比較生成は方式ごとに1件ずつ送信してください。")

    def inputs(key, kind):
        node = graph.get(key)
        if not isinstance(node, dict) or node.get("class_type") != kind:
            raise ValueError(f"{key} ({kind}) がありません。FoxHunterで Preview #2 と Final Upscale Pass をON、Single PassをOFFにしてください。")
        return node["inputs"]

    ref = inputs("5", "MiniMaxH3ReferenceToVideo")
    first = inputs("133:129", "SamplerCustomAdvanced")
    legacy = graph.get("604", {}).get("class_type") == "MiniMaxH3LatentUpscaleWithModel"
    scale = inputs("604", "MiniMaxH3LatentUpscaleWithModel" if legacy else "FoxHunterUpscale")
    second = inputs("135:26", "SamplerCustomAdvanced")
    save = inputs("34", "VHS_VideoCombine")
    # Prevent referencing the previous row's media or its prompt editor.
    for key in list(ref):
        if key.startswith(("ref_images.", "ref_videos.", "ref_video_audios.", "ref_audios.")):
            del ref[key]
    if any(str(key) in graph for key in range(900001, 900010 if mode == "loop" else 900007)):
        raise ValueError("Batch用ノードIDが既に使用されています")
    graph["900001"] = {"class_type": "LoadImage", "inputs": {"image": image}}
    ref.update({"prompt": prompt, "ref_images.ref_image_0": ["900001", 0]})
    # Use the same video/audio VAEs as the shipped workflow even if a virtual
    # 'Anything Everywhere' wire wasn't present when exporting from the UI.
    for key, node in (("vae", "171:2"), ("audio_vae", "171:1")):
        if key not in ref:
            inputs(node, "VAELoader")
            ref[key] = [node, 0]
    conditioning = ["5", 0]
    if graph.get("459", {}).get("class_type") == "MiniMaxH3RefModApply":
        inputs("459", "MiniMaxH3RefModApply")["conditioning"] = conditioning
        conditioning = ["459", 0]
    # Override the canvas LOOP state for an explicit row mode. Rebuild the
    # picture-only HQ wiring here, not from the previously loaded media.
    profile = graph.get("637", {})
    hq = (mode != "loop" and profile.get("class_type") == "FoxHunterLinearProfile"
          and profile["inputs"].get("enabled") is True)
    if hq:
        profile["inputs"]["loop"] = False
        inputs("638", "FoxHunterLinearReference").update(
            positive=conditioning, profile=["637", 0], picture="Picture 1")
        conditioning = ["638", 0]
    # Never feed the upscaler keyframes encoded at stage-one resolution.
    upscale_conditioning = conditioning
    if mode == "loop":
        for key, latent in (("900007", ["5", 1]), ("900008", ["604", 0])):
            graph[key] = {"class_type": "FoxHunterLoopGuide", "inputs": {
                "positive": conditioning, "latent": latent, "vae": ref["vae"],
                "enabled": True, "image": ["900001", 0],
            }}
        conditioning, upscale_conditioning = ["900007", 0], ["900008", 0]
    elif mode == "i2va":
        # Rebuild 276 -> 274 -> 272 from the row, even when the template
        # was exported with the guide bypassed. Do not retain loader media.
        graph["900004"] = {"class_type": "GetImageSize", "inputs": {"image": ["900001", 0]}}
        graph["900005"] = {"class_type": "ImageResizeKJv2", "inputs": {
            "image": ["900001", 0], "width": ["900004", 0], "height": ["900004", 1],
            "upscale_method": "lanczos", "keep_proportion": "crop", "pad_color": "0, 0, 0",
            "crop_position": "center", "divisible_by": 32, "device": "cpu",
        }}
        graph["900006"] = {"class_type": "MiniMaxH3AddGuide", "inputs": {
            "positive": conditioning, "latent": ["5", 1], "vae": ref["vae"],
            "image": ["900005", 0], "frame_idx": 0,
        }}
        conditioning = ["900006", 0]
    inputs("133:130", "BasicGuider")["conditioning"] = conditioning
    inputs("135:29", "BasicGuider")["conditioning"] = upscale_conditioning
    first.update(guider=["133:130", 0], latent_image=["5", 1])
    # These two inputs are supplied by Use Everywhere in the canvas. Some API
    # exports omit virtual wires; the normal FoxHunter video-settings subgraph
    # provides the same sampler/sigmas (the voice-only scheduler is not used).
    for key, src, kind in (("sampler", "22:6", "KSamplerSelect"), ("sigmas", "22:7", "BasicScheduler")):
        if key not in first:
            inputs(src, kind)
            first[key] = [src, 0]
    scale["samples"] = ["133:129", 1]  # #2 denoised_output, not sampler #1 or #3
    second.update(guider=["135:29", 0], latent_image=["604", 0])
    finished = ["135:26", 0]
    if hq:
        finish = inputs("639", "FoxHunterLinearFinish")
        finish.update(profile=["637", 0], legacy=finished, baseline=scale["samples"],
                      positive=upscale_conditioning, vae=ref["vae"])
        finished = ["639", 0]
    for node, kind, vae_key in (("900002", "FoxHunterLinearDecode" if hq else "VAEDecode", "vae"),
                                ("900003", "VAEDecodeAudio", "audio_vae")):
        graph[node] = {"class_type": kind, "inputs": {"samples": finished, "vae": ref[vae_key]}}
    save.update(images=["900002", 0], audio=["900003", 0], frame_rate=24,
                format="video/h264-mp4", filename_prefix=prefix, save_output=True,
                pingpong=False, loop_count=0)
    if mode == "loop" or save.get("trim_to_audio") == ["630", 0]:
        save["trim_to_audio"] = mode == "loop"
    if mode == "loop":
        graph["900009"] = {"class_type": "FoxHunterLoopFinish", "inputs": {
            "images": save["images"], "audio": save["audio"],
            "fps": float(save["frame_rate"]), "enabled": True,
        }}
        save.update(images=["900009", 0], audio=["900009", 1])
    if mosaic:
        # Always follow this row's mode, not the previous canvas's #630.
        graph[mosaic]["inputs"].update(images=save["images"], loop=mode == "loop")
        save["images"] = [mosaic, 0]
    for key in ("meta_batch", "vae"):
        save.pop(key, None)

    needed = {}
    def visit(key):
        if key in needed:
            return
        entry = graph[key]
        needed[key] = entry
        for value in entry["inputs"].values():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[1], int) and isinstance(value[0], str):
                if value[0] not in graph:
                    raise ValueError(f"参照先ノード {value[0]} がありません。API形式で再出力してください。")
                visit(value[0])
    visit("34")
    if mosaic and graph.get("649", {}).get("class_type") == "PreviewAny":
        graph["649"]["inputs"]["source"] = [mosaic, 1]
        visit("649")
    if {k for k, n in needed.items() if n["class_type"] == "SamplerCustomAdvanced"} != {"133:129", "135:26"}:
        raise ValueError("サンプル2＋第2パス以外のサンプラーに依存しています")
    return needed


def call(base, path, payload=None):
    req = Request(base + path, data=None if payload is None else json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"} if payload is not None else {})
    try:
        with urlopen(req, timeout=60) as response:
            data = response.read()
            return json.loads(data) if data else {}
    except HTTPError as e:
        raise RuntimeError(f"{path}: HTTP {e.code}: {e.read(1600).decode(errors='replace')}") from e


def await_mp4(base, job, request, pause):
    missing = 0
    while True:
        row = request(base, "/history/" + job).get(job)
        if row is not None:
            status = row.get("status", {})
            if status.get("status_str") != "success" or not status.get("completed"):
                messages = [v.get("exception_message", k) for k, v in status.get("messages", [])
                            if k in ("execution_error", "execution_interrupted")]
                raise RuntimeError("; ".join(messages) or "ComfyUIで生成失敗／中断")
            outputs = row.get("outputs", {})
            for f in outputs.get("34", {}).get("gifs", []):
                if f.get("type") == "output" and f.get("filename", "").lower().endswith(".mp4"):
                    path = "/".join(x for x in (f.get("subfolder"), f["filename"]) if x)
                    for key in ("649", "53"):
                        note = outputs.get(key, {}).get("text", [])
                        if (note and isinstance(note[0], str) and note[0].startswith("AutoMosaic ")
                                and not note[0].startswith("AutoMosaic OFF")):
                            path += "\n" + note[0]
                    result = outputs.get("49", {}).get("text", [])
                    if result and isinstance(result[0], str) and result[0].startswith("[04 "):
                        return path + "\n" + result[0]
                    return path
            raise RuntimeError("Final Video の保存済みMP4を確認できません")
        queue = request(base, "/queue")
        present = any(item[1] == job for name in ("queue_pending", "queue_running") for item in queue[name])
        missing = 0 if present else missing + 1
        if missing >= 3:
            raise RuntimeError("ジョブがキューと履歴から消えました。再投入せず停止します")
        pause(2)


def run_batch(template, rows, base, report, request=call, pause=time.sleep, *, mode="auto"):
    # Never retry a POST: a dropped reply may already have queued a paid render.
    run_id = uuid.uuid4().hex[:12]
    for i, row in enumerate(rows):
        try:
            if i:
                queue = request(base, "/queue")
                if not queue["queue_running"] and not queue["queue_pending"]:
                    # Private Pod: ask the worker to release cached results/models.
                    # No /interrupt or queue clearing, including on failures.
                    request(base, "/free", {"free_memory": True, "unload_models": True})
            stem = re.sub(r"[^\w-]+", "_", row.get("label") or row["image"].rsplit("/", 1)[-1].rsplit(".", 1)[0])[:48]
            prefix = f"foxhunter_batch/{run_id}/{i+1:03}_{stem}"
            current = row["mode"] if mode in COMPARISONS else mode
            graph = build_prompt(template, row["image"], row["prompt"], prefix, mode=current)
            report(i, "送信中", "")
            extra = {"extra_pnginfo": {"workflow": {"extra": {
                "VHS_KeepIntermediate": False, "VHS_MetadataImage": False}}}}
            job = request(base, "/prompt", {"prompt": graph, "extra_data": extra})["prompt_id"]
            report(i, "生成中", job)
            file = await_mp4(base, job, request, pause)
            report(i, "保存済み", file)
        except Exception as exc:
            report(i, "停止", str(exc))
            return
