#!/usr/bin/env python3
"""Fail the image build when a FoxFur workflow node did not register."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from verify_foxhunter import REQUIRED_CUSTOM_TYPES
from prepare_foxhunter_workflow import MOSAIC_DEFAULTS
from build_foxhunter_extend import build as build_extend
from build_foxhunter_swap import build as build_swap
from build_foxhunter_perfect import build as build_perfect
from build_foxhunter_mosaic import build as build_mosaic
from build_foxhunter_anime import build as build_anime, FILES


def check_ports(nodes, registered):
    for node in nodes:
        schema = registered[node["type"]]
        inputs = schema["input"]
        ports = {**inputs.get("required", {}), **inputs.get("optional", {})}
        # Settings and the 04/05 loop flag are positional widgets, not
        # connected sockets. A missing/reordered mode could silently use OFF.
        if node["type"] == "FoxHunterMosaicSettings":
            order = schema.get("input_order", {}).get("required", list(inputs["required"]))
            if order != list(MOSAIC_DEFAULTS):
                raise ValueError(f"Unexpected mosaic settings order: {order}")
        if node["type"] in ("FoxHunterMosaic", "FoxHunterMosaicVideo"):
            if ports.get("loop", [None])[0] != "BOOLEAN":
                raise ValueError(f"Missing BOOLEAN flag: {node['type']}.loop")
        for port in node["inputs"]:
            name = port["name"]
            # Comfy V3 autogrow inputs are expanded by the frontend.
            if name == "ref_images.ref_image_0" and "ref_images" in ports:
                continue
            if name not in ports or (ports[name][0] != "*" and port["type"] not in ports[name][0].split(",")):
                raise ValueError(f"Unexpected input {node['type']}.{name}: {ports.get(name)}")
        if [out["type"] for out in node["outputs"]] != schema["output"]:
            raise ValueError(f"Unexpected outputs {node['type']}: {schema['output']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object-info", required=True, type=Path)
    parser.add_argument("--workflow", required=True, type=Path)
    args = parser.parse_args()
    registered = json.loads(args.object_info.read_text(encoding="utf-8"))
    workflow = json.loads(args.workflow.read_text(encoding="utf-8"))
    subgraph_ids = {graph["id"] for graph in workflow["definitions"]["subgraphs"]}
    needed = {node["type"] for node in workflow["nodes"]}
    extend = build_extend()["nodes"]
    needed.update(node["type"] for node in extend)
    needed.update(node["type"] for node in build_swap(with_lips=True)["nodes"])
    perfect = build_perfect()["nodes"]
    needed.update(node["type"] for node in perfect)
    mosaic = build_mosaic()["nodes"]
    needed.update(node["type"] for node in mosaic)
    anime = [build_anime(variant) for variant in FILES]
    needed.update(node["type"] for graph in anime for node in graph["nodes"])
    for graph in workflow["definitions"]["subgraphs"]:
        needed.update(node["type"] for node in graph["nodes"])
    needed -= subgraph_ids | {"MarkdownNote", "Note"}
    missing = sorted(needed - registered.keys())
    if missing:
        raise SystemExit("[foxhunter] missing runtime node registrations: " + ", ".join(missing))
    assert REQUIRED_CUSTOM_TYPES <= registered.keys()
    for nodes in (perfect, mosaic):
        check_ports((node for node in nodes if node["type"] != "MarkdownNote"), registered)
    check_ports((node for node in workflow["nodes"] if 630 <= node["id"] <= 649 or node["id"] == 189), registered)
    check_ports((node for node in extend if 54 <= node["id"] <= 68 or node["id"] in (9, 15, 42, 52)), registered)
    for graph in anime:
        check_ports(graph["nodes"], registered)
    print(f"[foxhunter] all {len(needed)} executable node IDs registered")


if __name__ == "__main__":
    main()
