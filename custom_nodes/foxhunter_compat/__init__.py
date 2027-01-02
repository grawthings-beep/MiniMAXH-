"""FoxHunter file-backed extension and two Easy-Use compatibility nodes.

This avoids installing the entire Easy-Use pack (and its unrelated diffusion
dependencies) into the isolated FoxFur container.
"""
from .extend import (FoxHunterAppendVideo, FoxHunterVideoTail, FoxHunterExtendPlan,
                     FoxHunterExtendSelect, FoxHunterGuidePreview)
from .linear import FoxHunterLinearProfile, FoxHunterLinearReference, FoxHunterLinearFinish, FoxHunterLinearDecode
from .handoff import FoxHunterMotionContext, FoxHunterSaveTail, FoxHunterRefineContext
from .loop_guide import FoxHunterLoopToggle, FoxHunterLoopGuide
from .loop_finish import FoxHunterLoopFinish
from .perfect_loop import FoxHunterLoopCheck, FoxHunterLoopMethod, FoxHunterLoopPlan, FoxHunterPerfectSelect
from .perfect_time import FoxHunterTimeEncoder, FoxHunterTimeDecode
from .perfect_save import FoxHunterLoopRepeat
from .perfect_bridge import FoxHunterAVBridge, FoxHunterBridgeFinish
from .perfect_finish import FoxHunterPerfectFinish
from .perfect_reference import FoxHunterPerfectReference
from .perfect_speed import FoxHunterLoopPreset, FoxHunterLoopFinishPlan
from .perfect_accel import FoxHunterFinishAttention
from .perfect_attention import FoxHunterLoopAttention
from .perfect_sol2 import FoxHunterGenerationAttention, FoxHunterSeedAttention
from .mosaic import FoxHunterMosaic, FoxHunterMosaicPreview, FoxHunterMosaicSettings
from .mosaic_video import FoxHunterMosaicVideo
from .refine import FoxHunterRefineSigmas, FoxHunterUpscaleChoice, FoxHunterUpscale
from .swap import FoxHunterSwapClip, FoxHunterSwapPrompt

class FoxEasySeed:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"seed": ("INT", {"default": 0, "min": 0, "max": 2**64 - 1})}}

    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("seed",)
    FUNCTION = "doit"
    CATEGORY = "FoxHunter/compat"

    def doit(self, seed=0):
        return (seed,)


class FoxEasyIfElse:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"boolean": ("BOOLEAN", {"default": True})},
                "optional": {"on_true": ("*", {"lazy": True}),
                             "on_false": ("*", {"lazy": True})}}

    RETURN_TYPES = ("*",)
    RETURN_NAMES = ("*",)
    FUNCTION = "choose"
    CATEGORY = "FoxHunter/compat"

    @classmethod
    def check_lazy_status(cls, boolean=True, on_true=None, on_false=None):
        if boolean and on_true is None:
            return ["on_true"]
        if not boolean and on_false is None:
            return ["on_false"]

    @classmethod
    def choose(self, boolean=True, on_true=None, on_false=None):
        return (on_true if boolean else on_false,)


from .anime import FoxHunterAnimeCanvas, FoxHunterDeropeSwitch

NODE_CLASS_MAPPINGS = {"easy seed": FoxEasySeed, "easy ifElse": FoxEasyIfElse,
                       "FoxHunterLinearProfile": FoxHunterLinearProfile,
                       "FoxHunterLinearReference": FoxHunterLinearReference,
                       "FoxHunterLinearFinish": FoxHunterLinearFinish,
                       "FoxHunterLinearDecode": FoxHunterLinearDecode,
                       "FoxHunterAnimeCanvas": FoxHunterAnimeCanvas,
                       "FoxHunterDeropeSwitch": FoxHunterDeropeSwitch,
                       "FoxHunterMotionContext": FoxHunterMotionContext,
                       "FoxHunterExtendPlan": FoxHunterExtendPlan,
                       "FoxHunterExtendSelect": FoxHunterExtendSelect,
                       "FoxHunterGuidePreview": FoxHunterGuidePreview,
                       "FoxHunterRefineContext": FoxHunterRefineContext,
                       "FoxHunterSaveTail": FoxHunterSaveTail,
                       "FoxHunterLoopToggle": FoxHunterLoopToggle,
                       "FoxHunterLoopGuide": FoxHunterLoopGuide,
                       "FoxHunterLoopFinish": FoxHunterLoopFinish,
                       "FoxHunterLoopMethod": FoxHunterLoopMethod,
                       "FoxHunterLoopPlan": FoxHunterLoopPlan,
                       "FoxHunterPerfectSelect": FoxHunterPerfectSelect,
                       "FoxHunterTimeEncoder": FoxHunterTimeEncoder,
                       "FoxHunterTimeDecode": FoxHunterTimeDecode,
                       "FoxHunterLoopCheck": FoxHunterLoopCheck,
                       "FoxHunterLoopRepeat": FoxHunterLoopRepeat,
                       "FoxHunterAVBridge": FoxHunterAVBridge,
                       "FoxHunterBridgeFinish": FoxHunterBridgeFinish,
                       "FoxHunterPerfectFinish": FoxHunterPerfectFinish,
                       "FoxHunterPerfectReference": FoxHunterPerfectReference,
                       "FoxHunterLoopPreset": FoxHunterLoopPreset,
                       "FoxHunterLoopFinishPlan": FoxHunterLoopFinishPlan,
                       "FoxHunterFinishAttention": FoxHunterFinishAttention,
                       "FoxHunterLoopAttention": FoxHunterLoopAttention,
                       "FoxHunterGenerationAttention": FoxHunterGenerationAttention,
                       "FoxHunterSeedAttention": FoxHunterSeedAttention,
                       "FoxHunterMosaicSettings": FoxHunterMosaicSettings,
                       "FoxHunterMosaic": FoxHunterMosaic,
                       "FoxHunterMosaicPreview": FoxHunterMosaicPreview,
                       "FoxHunterMosaicVideo": FoxHunterMosaicVideo,
                       "FoxHunterRefineSigmas": FoxHunterRefineSigmas,
                       "FoxHunterUpscaleChoice": FoxHunterUpscaleChoice,
                       "FoxHunterUpscale": FoxHunterUpscale,
                       "FoxHunterSwapClip": FoxHunterSwapClip,
                       "FoxHunterSwapPrompt": FoxHunterSwapPrompt,
                       "FoxHunterVideoTail": FoxHunterVideoTail,
                       "FoxHunterAppendVideo": FoxHunterAppendVideo}
NODE_DISPLAY_NAME_MAPPINGS = {
    "easy seed": "EasySeed (FoxHunter compatibility)",
    "easy ifElse": "If else (FoxHunter compatibility)",
}

WEB_DIRECTORY = "./web"

# Unit tests also import the legacy nodes without ComfyUI installed.
try:
    from server import PromptServer
except ModuleNotFoundError as exc:
    if exc.name != "server":
        raise
else:
    import folder_paths
    from .lbh_2d import MinimaxH3LatentUpscalerNode2D
    from .batch_routes import register
    register(PromptServer.instance, folder_paths.get_input_directory())

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
