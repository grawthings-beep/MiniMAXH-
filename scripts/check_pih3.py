"""Validate the derived graph against the pinned weight manifest and optional live ComfyUI."""
import json
import sys
from pathlib import Path

from prepare_pih3 import ADAPTER


def check(graph, manifest, installed=None):
    nodes = {node["id"]: node for node in graph["nodes"]}
    links = {link[0]: link for link in graph["links"]}
    assert len(nodes) == len(graph["nodes"]) and len(links) == len(graph["links"])
    assert all(n["mode"] == 0 for n in nodes.values())
    for ident, a, ao, b, bi, _ in links.values():
        assert ident in nodes[a]["outputs"][ao]["links"]
        assert nodes[b]["inputs"][bi]["link"] == ident
    for n in nodes.values():
        for slot, s in enumerate(n["inputs"]):
            if s["link"] is not None:
                assert links[s["link"]][3:5] == [n["id"], slot]
        for slot, s in enumerate(n["outputs"]):
            assert all(links[link][1:3] == [n["id"], slot] for link in s["links"])

    def upstream(dest, name):
        slot = next(i for i in nodes[dest]["inputs"] if i["name"] == name)
        return links[slot["link"]][1:3]

    assert upstream(34, "model") == [1, 0]
    assert upstream(6, "first_frame") == [23, 0] and upstream(23, "image") == [21, 0]
    assert upstream(6, "length") == [32, 1] and upstream(32, "values.a") == [31, 0]
    assert upstream(11, "sigmas") == [8, 0] and upstream(11, "latent_image") == [6, 1]
    assert upstream(12, "samples") == [11, 0] and upstream(13, "samples") == [11, 0]
    assert upstream(14, "images") == [12, 0] and upstream(14, "audio") == [13, 0]
    assert upstream(15, "video") == [14, 0]
    assert nodes[8]["widgets_values"] == [4, 0, 1, 0.5]
    assert nodes[34]["widgets_values"] == [ADAPTER, 1]
    assert nodes[31]["widgets_values"] == [5] and nodes[14]["widgets_values"][0] == 24
    assert nodes[10]["widgets_values"] == [42, "increment"]
    assert len([n for n in nodes.values() if n["type"] == "SamplerCustomAdvanced"]) == 1
    assert not any(n["type"] == "VAEDecode" for n in nodes.values())
    folders = {1: "diffusion_models", 3: "text_encoders", 4: "vae", 5: "vae", 34: "loras"}
    assert {f'{d}/{nodes[i]["widgets_values"][0]}' for i, d in folders.items()} == {
        a["path"] for a in manifest["files"]
    }
    assert sum(a["size"] for a in manifest["files"]) == manifest["total_bytes"]
    if installed is not None:
        missing = sorted({n["type"] for n in nodes.values()} - installed.keys())
        if missing:
            raise ValueError(f"ComfyUI did not register: {missing}")


if __name__ == "__main__":
    check(*(json.loads(Path(p).read_text(encoding="utf-8")) for p in sys.argv[1:]))
    print("[pih3] Serialized graph, model manifest and available node classes verified")
