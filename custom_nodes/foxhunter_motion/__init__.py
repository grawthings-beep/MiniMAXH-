"""Only the MAINodes motion primitives used by 03. No server extensions."""
from .motion import TIMESMEAR_CLASS_MAPPINGS

NODE_CLASS_MAPPINGS = {
    name: TIMESMEAR_CLASS_MAPPINGS[name]
    for name in ("H3JerkOracle", "H3TimeSmear", "H3V2VInit", "H3InjectSchedule", "H3ExactRecover")
}
