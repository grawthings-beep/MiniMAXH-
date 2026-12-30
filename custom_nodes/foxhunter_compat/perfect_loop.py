"""04 control nodes. Never request the inactive sampler's outputs."""
from .anime import FoxHunterAnimeCanvas


class FoxHunterLoopPlan:
    # Length is the joint latent grid, not the delivered frame count. Shared
    # periods advance 51 frames at a time to land on both H3's 17-frame grid
    # and the 40 Hz audio clock. B/C have no valid A bridge at 357 frames;
    # its virtual bridge length is checked before either sampler is requested.
    LENGTHS = {"6.375 s": (192, 158), "4.25 s": (141, 107),
               "8.5 s": (243, 209), "5 s (A only)": (158, 158),
               "10.625 s": (294, 260), "12.75 s": (345, 311),
               "13.5 s (A only)": (362, 362), "14.875 s (B / C)": (396, 362)}
    LEGACY = {"14.875 s (B only)": "14.875 s (B / C)"}

    @classmethod
    def VALIDATE_INPUTS(cls, duration):
        return True if cls.LEGACY.get(duration, duration) in cls.LENGTHS else "04: unsupported duration"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "duration": (list(cls.LENGTHS), {"tooltip": "3方式共通は最長12.75秒。B/Cは14.875秒まで。長尺は低MP・拡大OFFから。"}),
            "megapixels": ("FLOAT", {"default": 0.50, "min": 0.2, "max": 1.0, "step": 0.05}),
            "prompt": ("STRING", {"multiline": True}),
        }}

    CATEGORY = "FoxHunter/loop"
    RETURN_TYPES = ("INT", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = ("width", "height", "bridge_length", "circular_length", "prompt")
    FUNCTION = "plan"

    def plan(self, image, duration, megapixels, prompt):
        if len(image) != 1:
            raise ValueError("04: 参照には静止画1枚を選んでください。")
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("04: 動きのプロンプトを入力してください。")
        width, height, _ = FoxHunterAnimeCanvas().size(image, megapixels, 5)
        return width, height, *self.LENGTHS[self.LEGACY.get(duration, duration)], prompt


class FoxHunterLoopMethod:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"method": (["A - AV Bridge", "B - Circular Padding", "C - Circular Time"],)}}

    CATEGORY = "FoxHunter/loop"
    RETURN_TYPES = ("FOX_METHOD",)
    FUNCTION = "pick"

    def pick(self, method):
        return (method,)


class FoxHunterPerfectSelect:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "method": ("FOX_METHOD",),
            "bridge_length": ("INT", {"forceInput": True}),
            "a_images": ("IMAGE", {"lazy": True}),
            "a_audio": ("AUDIO", {"lazy": True}),
            "b_images": ("IMAGE", {"lazy": True}),
            "b_audio": ("AUDIO", {"lazy": True}),
        }, "optional": {
            "c_images": ("IMAGE", {"lazy": True}),
            "c_audio": ("AUDIO", {"lazy": True}),
        }}

    CATEGORY = "FoxHunter/loop"
    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("images", "audio", "filename_prefix")
    FUNCTION = "select"

    @staticmethod
    def _branch(method, bridge_length):
        branch = method[0].lower()
        if branch not in ("a", "b", "c"):
            raise ValueError("04: unknown loop method")
        if branch != "a" and bridge_length in (158, 362):
            raise ValueError("04: 5秒・13.5秒はA専用です。")
        if branch == "a" and bridge_length > 362:
            raise ValueError("04 A: 14.875秒はB/C専用です。")
        return branch

    def check_lazy_status(self, method, bridge_length, **values):
        branch = self._branch(method, bridge_length)
        if branch == "c" and values and not {"c_images", "c_audio"} <= values.keys():
            raise ValueError("04 C: Cの配線がありません。ワークフロー一覧から新しい04を開いてください。")
        return [key for key in (branch + "_images", branch + "_audio") if values.get(key) is None]

    def select(self, method, bridge_length, a_images=None, a_audio=None, b_images=None, b_audio=None,
               c_images=None, c_audio=None):
        branch = self._branch(method, bridge_length)
        images, audio, name = {"a": (a_images, a_audio, "A_Bridge"),
                               "b": (b_images, b_audio, "B_Circular"),
                               "c": (c_images, c_audio, "C_Circular_Time")}[branch]
        if images is None or audio is None:
            raise ValueError("04: 選択した方式が未接続です。新しい04を開いてください。")
        # The A-only lengths use a 40-frame core between 39-frame handles.
        expected = bridge_length - (38 if bridge_length in (158, 362) else 39)
        if len(images) != expected:
            raise ValueError("04: delivered frames do not match the selected loop length")
        return images, audio, "FoxHunter/04_" + name


class FoxHunterLoopCheck:
    CATEGORY = "FoxHunter/loop"
    RETURN_TYPES = ("STRING", "AUDIO")
    RETURN_NAMES = ("report", "audio")
    FUNCTION = "check"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "audio": ("AUDIO",),
                             "fps": ("FLOAT", {"forceInput": True}), "method": ("FOX_METHOD",)}}

    def check(self, images, audio, fps, method):
        from .perfect_quality import audit_loop

        report = audit_loop(images, audio, fps, method)
        print("[foxhunter 04] " + report, flush=True)
        # Pass through untouched, so even running only the save group audits
        # the single finished cycle without invalidating it on a plays change.
        return report, audio
