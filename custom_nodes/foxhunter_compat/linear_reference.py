"""Opt-in 00/01 character retention from an already encoded native picture."""
from .perfect_reference import FoxHunterPerfectReference


def apply_reference(conditioning, strength, picture_index):
    """Keep native refs and their prompt numbering; append only the auto RefMod.

    00 uses Picture 1. In 01 Picture 1 is the **guide**, never the character
    fallback if the optional Picture 2 is absent. The two workflows also allow
    non-picture media and manual RefMods alongside the native picture(s).
    """
    if not conditioning or strength == 0:
        return conditioning
    if not 0 < strength <= 1:
        raise ValueError("FoxHunter: RefMod strength must be between 0 and 1.")
    if not isinstance(picture_index, int) or picture_index < 0:
        raise ValueError("FoxHunter: expected a zero-based picture index.")

    # A manual Apply node (or a previous auto pass) takes precedence.
    if any(ref.get("refmod") for _, meta in conditioning for ref in meta.get("minimax_refs", ())):
        return conditioning

    result = list(conditioning)
    changed = False
    for i, (embedding, meta) in enumerate(conditioning):
        refs = meta.get("minimax_refs", ())
        pictures = [ref for ref in refs if ref.get("kind") == "image"]
        if picture_index >= len(pictures):
            continue
        # Reuse 04's aspect-preserving 256-token adapter. Its input is a
        # temporary single-picture view; never replace the user's native refs.
        selected = [[embedding, {"minimax_refs": [pictures[picture_index]]}]]
        augmented, = FoxHunterPerfectReference().apply(selected, True, strength)
        added = augmented[0][1]["minimax_refs"][1:]
        result[i] = [embedding, {**meta, "minimax_refs": [*refs, *added]}]
        changed = True
    return result if changed else conditioning
