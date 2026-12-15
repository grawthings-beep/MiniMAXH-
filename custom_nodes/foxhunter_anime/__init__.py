"""Register the new cadence separately: workflow 00 uses the original node."""
from .cadence import AnimeCadence
from .satsuei import AnimeSatsueiFinish

NODE_CLASS_MAPPINGS = {
    "FoxHunterAnimeCadenceV2": AnimeCadence,
    "AnimeSatsueiFinish": AnimeSatsueiFinish,
}
