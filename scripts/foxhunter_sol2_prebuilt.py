"""FoxHunter replacement for NVlabs/Sana SM120 build.resolve; no runtime JIT."""
from pathlib import Path


def resolve(name):
    if name not in ("prep", "core", "dense_core"):
        raise ValueError(name)
    return Path(__file__).resolve().with_name(name + ".so"), "", []
