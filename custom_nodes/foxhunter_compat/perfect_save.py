"""04: repeat a completed AV cycle only at the final VHS export."""


class FoxHunterLoopRepeat:
    PLAYS = ("1", "3", "5", "10")
    CATEGORY = "FoxHunter/loop"
    RETURN_TYPES = ("AUDIO", "INT")
    RETURN_NAMES = ("audio", "loop_count")
    FUNCTION = "repeat"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",), "audio": ("AUDIO",),
            "fps": ("FLOAT", {"forceInput": True}),
            "plays": (list(cls.PLAYS), {"default": "1", "tooltip": "保存するMP4の総再生回数。映像と音声を一緒に繰り返します。"}),
        }}

    def repeat(self, images, audio, fps, plays="1"):
        import torch

        if plays not in self.PLAYS:
            raise ValueError("FoxHunter 04: plays must be 1, 3, 5 or 10.")
        if fps not in (24, 48) or not len(images):
            raise ValueError("FoxHunter 04: expected a complete 24 or 48 fps video cycle.")
        wave, rate = audio["waveform"], audio["sample_rate"]
        # All 04 durations land on whole PCM samples, including after RIFE.
        if (rate <= 0 or wave.ndim != 3 or wave.shape[0] != 1 or not wave.shape[1]
                or wave.shape[-1] * fps != len(images) * rate or not wave.is_floating_point()
                or not torch.isfinite(wave).all()):
            raise ValueError("FoxHunter 04: audio must cover exactly one video cycle.")

        # VHS loops the original images in FFmpeg, counting *extra* passes.
        # Send one continuous float32 PCM stream so AAC is encoded only once.
        count = int(plays)
        wave = wave.detach().to(device="cpu", dtype=torch.float32)
        if count > 1:
            wave = wave.repeat(1, 1, count)
        return dict(audio, waveform=wave), count - 1
