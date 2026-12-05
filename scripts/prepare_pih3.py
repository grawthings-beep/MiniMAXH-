"""Derive the single first-frame/4-step trial from Lakonik's pinned KJ-Sol graph.

The upstream node sockets/widget formats are preserved. No 2-step adapter,
optional style LoRA, last image, or disabled output is needed at runtime.
"""
import argparse
import json
from pathlib import Path

NAME = "01_piH3_15_4step_DWD_Image_to_AV.json"
ADAPTER = "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors"
SOURCE = "workflows/pi-H3-1_5-DWD-KJ-Sol.json"
PROMPT = ("integrated_multimodal_description: A single continuous shot begins with the supplied image. "
          "The character glances toward a faint knock offscreen, turns back, and smiles briefly. "
          "Preserve the face, costume and rendering of the opening frame.\n\n"
          "overall_soundscape: One quiet knock, a little clothing movement, and soft room tone. No dialogue.\n\n"
          "non_diegetic_music: N/A")


def build(source):
    wf = json.loads(source.read_text(encoding="utf-8"))
    nodes = {n["id"]: n for n in wf["nodes"]}
    groups = {g["id"]: g for g in wf.pop("definitions")["subgraphs"]}
    adapter = next(n for n in groups[nodes[39]["type"]]["nodes"] if n["id"] == 34)
    if adapter["widgets_values"] != [ADAPTER, 1]:
        raise ValueError("Unexpected upstream 4-step adapter")
    nodes[34] = adapter
    for n in groups[nodes[40]["type"]]["nodes"]:
        nodes[n["id"]] = n
    for i in (17, 22, 24, 33, 39, 40):
        del nodes[i]
    nodes[21].update(mode=0, title="01 | First frame - upload your image")
    nodes[21]["widgets_values"][0] = ""
    nodes[23].update(mode=0, title="Match image to video canvas")
    nodes[6].update(title="02 | Full prompt - replace the example")
    nodes[6]["widgets_values"][0] = PROMPT
    nodes[30]["widgets_values"][1] = 0.40
    nodes[8]["widgets_values"] = [4, 0, 1, 0.5]
    nodes[10].update(title="Candidate seed - increment for each queued run")
    nodes[10]["widgets_values"] = [42, "increment"]
    nodes[15]["widgets_values"][0] = "piH3_15/AV"
    nodes[15].update(title="03 | Result - MP4 with generated audio")
    # Inputs together at the left. All positions refer to the same top-level canvas.
    nodes[21]["pos"] = [30, 40]
    nodes[6]["pos"] = [370, 40]
    nodes[30]["pos"] = [30, 450]
    nodes[31]["pos"] = [30, 680]
    nodes[32]["pos"] = [370, 730]
    nodes[23]["pos"] = [370, 560]
    for i, y in ((1,40), (34,190), (3,370), (4,550), (5,700)):
        nodes[i]["pos"] = [860, y]
    for i in (19, 20, 8, 7, 9, 10):
        nodes[i]["pos"][0] = 1210
    for i in (11, 12, 13, 14):
        nodes[i]["pos"][0] = 1590
    nodes[15]["pos"] = [2070, 40]
    wf["groups"] = []
    wf["extra"]["ds"] = {"scale": 0.65, "offset": [30, 90]}
    links = [link for link in wf["links"] if link[1] in nodes and link[3] in nodes]
    links.extend([[51, 1, 0, 34, 0, "MODEL"], [52, 34, 0, 19, 0, "MODEL"],
                  [53, 31, 0, 32, 0, "FLOAT"], [54, 32, 1, 6, 7, "INT"]])
    # Rebuild both socket directions after flattening subgraphs/removing branches.
    for n in nodes.values():
        for s in n.get("inputs", []):
            s["link"] = None
        for s in n.get("outputs", []):
            s["links"] = []
    for link, a, ao, b, bi, _ in links:
        nodes[a]["outputs"][ao]["links"].append(link)
        nodes[b]["inputs"][bi]["link"] = link
    wf.update(id="c474051d-4025-4bf1-872c-a64734609261", nodes=list(nodes.values()),
              links=links, last_link_id=54, last_node_id=max(nodes))
    return wf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("piflow", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_bytes((json.dumps(build(args.piflow / SOURCE), indent=2, ensure_ascii=False) + "\n").encode())
