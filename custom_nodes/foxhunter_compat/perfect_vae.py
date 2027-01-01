"""Lossless temporal work sharing for aligned 04 loops on stock H3 only."""


def _stock_h3(vae):
    model = getattr(vae, "first_stage_model", None)
    if model is None:
        return False
    try:
        from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
        from comfy.sd import VAE
    except ImportError:
        return False

    # Sol uses the same outer class but attends over the whole video.
    # Reject replacement codecs, changed temporal parameters, and wrappers.
    return (type(vae) is VAE and type(model) is MiniMaxH3VideoVAE
            and getattr(vae, "format_encoded", None) is None
            and getattr(model, "noncausal", None) is False
            and getattr(model, "clip_length", None) == 17
            and getattr(model, "vae_ratio", None) == 16
            and getattr(model, "vae_ratio_t", None) == 4
            and getattr(model, "tokens_chunk_size", None) == 5
            and getattr(model, "token_drop", None) == 3
            and getattr(model, "token_overlap", None) == 2
            and getattr(model, "frame_pre_padding", None) == 3
            and getattr(model, "frame_overlap", None) == 5)


def encode_ring(images, vae, windows):
    """Reproduce all full windows, or return None to use the regular path."""
    import torch

    n, h, w, _ = images.shape
    if n % 17 or not windows or not _stock_h3(vae):
        return None
    first = windows[0][0]
    cursor = first
    for origin, length, kept in windows:
        if (origin != cursor or origin % 17 or kept < 34 or kept % 17
                or length != kept + 2 * 17 + 5):
            return None
        cursor += kept - 17
    if cursor - first != n:
        return None

    # encode_temporal processes independent 17-frame clips. Each hop owns
    # a disjoint range of those clips, but the final five padded input frames
    # are window-specific: keep their two tokens separate from the ring.
    parts = []
    for origin, length, kept in windows:
        idx = torch.arange(origin, origin + length) % n
        hop = kept - 17
        part = vae.encode(images.index_select(0, torch.cat((idx[:hop], idx[-5:])))).cpu()
        if part.shape != (1, 24, hop // 17 * 5 + 2, h // 16, w // 16):
            return None
        parts.append(part)

    ring = torch.cat([part[:, :, :-2] for part in parts], dim=2)
    encoded = []
    for (origin, length, _), part in zip(windows, parts):
        start = (origin - first) // 17 * 5
        idx = (torch.arange((length - 5) // 17 * 5) + start) % ring.shape[2]
        encoded.append(torch.cat((ring.index_select(2, idx), part[:, :, -2:]), dim=2))
    return encoded
