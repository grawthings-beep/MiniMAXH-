"""Expose the same editable Pixaroma LoRA stack in FoxHunter 04 as in 00."""

from foxhunter_profiles import seed_workflow, select


def add_loop_loras(add, key, model, extra_loras="0", ready_loras=None):
    # Reuse the verified-file filter without inheriting 00 HQ's LoRA switch.
    manifest = select("base", extra_loras=extra_loras, model=model)
    seed = seed_workflow(manifest, ready_loras, for_loop=True)
    source = next(n for n in seed["nodes"] if n["id"] == 554 and n["type"] == "PixaromaLoraLoader")
    # Nodes 2.0 puts the 68px toolbar inside the node. Reserve space before
    # laying out the following nodes, even when every optional LoRA is ready.
    node = add(key, source["type"], "⑤ LoRA選択  ·  A / B / C 共通  ·  行ごとに ON / OFF",
               source["size"][1] + 68, source["widgets_values"],
               ["MODEL", "CLIP", "triggers:STRING"], ["model:MODEL", "clip:CLIP"])
    node["inputs"][1]["shape"] = 7  # optional CLIP; model-only as in 00
    node["properties"] = source["properties"]
    node["widgets_values_named"] = source["widgets_values_named"]
    return node
