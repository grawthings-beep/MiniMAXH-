"""SAM 3.1 Object Multiplex point propagation, isolated from Comfy's torch state."""
import numpy as np
import cv2

if __package__:
    from .mosaic_detect import crop
    from .mosaic_track import match
else:
    from mosaic_detect import crop
    from mosaic_track import match


def prompts(seed, x0, y0, width, height):
    # A true interior point even for non-convex masks; negative points around
    # the instance discourage segmentation of the whole person.
    mask = np.pad(seed.mask.astype(np.uint8), 1)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    y, x = np.unravel_index(dist.argmax(), dist.shape)
    a, b, c, d = seed.box
    pixels = [(a+x-1, b+y-1)]
    margin = max(3, min(seed.mask.shape)//5)
    pixels.extend([(a-margin, (b+d)//2), (c+margin, (b+d)//2),
                   ((a+c)//2, b-margin), ((a+c)//2, d+margin)])
    points = [[float(px-x0+.5)/width, float(py-y0+.5)/height] for px, py in pixels
              if x0 <= px < x0+width and y0 <= py < y0+height]
    return points, [1] + [0] * (len(points)-1)


def load_tracker(path):
    from sam3.model_builder import build_sam3_multiplex_video_predictor
    predictor = build_sam3_multiplex_video_predictor(
        checkpoint_path=str(path), compile=False, use_fa3=False, async_loading_frames=False)
    return predictor.model


def _propagate(model, frames, indices, expected):
    """Start on a detected instance. Reversed indices give an independent backward pass."""
    import torch
    from PIL import Image
    boxes = [expected[i].box for i in indices]
    height, width = frames.shape[1:3]
    pad = max(48, max(max(c-a, d-b) for a, b, c, d in boxes))
    x = max(min(b[0] for b in boxes)-pad, 0)
    y = max(min(b[1] for b in boxes)-pad, 0)
    end_x = min(max(b[2] for b in boxes)+pad, width)
    end_y = min(max(b[3] for b in boxes)+pad, height)
    seed = expected[indices[0]]
    points, labels = prompts(seed, x, y, end_x-x, end_y-y)
    # Use the pinned model API: the generic predictor's start_session passes
    # offload_state_to_cpu, which multiplex init_state does not accept.
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = model.init_state(resource_path=[Image.fromarray(frames[i, y:end_y, x:end_x])
                                                for i in indices],
                                 offload_video_to_cpu=True, async_loading_frames=False)
        try:
            # In the pinned multiplex implementation, point prompts only run
            # partial propagation. _build_sam2_output drops even fresh masks
            # for frames not already in this cache (normally seeded by text).
            for offset in range(len(indices)):
                state["cached_frame_outputs"].setdefault(offset, {})
            model.add_prompt(inference_state=state, frame_idx=0, obj_id=1,
                             points=torch.tensor(points, dtype=torch.float32),
                             point_labels=torch.tensor(labels, dtype=torch.int32),
                             rel_coordinates=True)
            for offset, out in model.propagate_in_video(inference_state=state, start_frame_idx=0,
                                                        reverse=False):
                if out is None or not 0 <= offset < len(indices):
                    continue
                for oid, mask in zip(out["out_obj_ids"], out["out_binary_masks"]):
                    if int(oid) != 1:
                        continue
                    if mask.shape != (end_y-y, end_x-x):
                        raise ValueError("Unexpected SAM 3.1 mask geometry")
                    item = crop(seed.label, seed.confidence, mask, x, y)
                    if item is not None:
                        yield indices[offset], item
        finally:
            state.clear()


def _compatible(candidate, expected):
    if candidate is None or candidate.label != expected.label:
        return False
    area = np.count_nonzero(candidate.mask) / max(1, np.count_nonzero(expected.mask))
    return .65 <= area <= 1.55 and match(candidate, expected) >= .30


def refine_track(model, frames, track, gaps, *, loop, ultra):
    """Only propagate inside bounded missing runs; never expand an observed contour."""
    count = len(frames)
    indices = sorted(track)
    if loop and len(indices) > 1:
        indices.append(indices[0] + count)
    expected = {**track, **gaps}
    accepted = {}
    for a, b in zip(indices, indices[1:]):
        if b == a+1 or (a+1) % count not in gaps:
            continue
        clip = [i % count for i in range(a, b+1)]
        if not all(i in gaps for i in clip[1:-1]):
            continue
        if track[clip[0]].confidence < track[clip[-1]].confidence:
            clip.reverse()
        # Anchor validation rejects a point prompt that segmented a person instead.
        def predict(order):
            result = dict(_propagate(model, frames, order, expected))
            if not _compatible(result.get(order[0]), expected[order[0]]):
                return {}
            return result

        primary = predict(clip)
        secondary = predict(clip[::-1]) if ultra else {}
        for i in clip[1:-1]:
            item = primary.get(i)
            if not _compatible(item, gaps[i]):
                continue
            if ultra:
                other = secondary.get(i)
                if not _compatible(other, gaps[i]) or match(item, other) < .50:
                    continue
                item = max((item, other), key=lambda candidate: match(candidate, gaps[i]))
            accepted[i] = item
    return accepted
