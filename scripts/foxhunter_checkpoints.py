"""Shared 00/01 first-pass presets; 02 and Anime use their own checkpoints."""
from typing import NamedTuple

from prepare_foxhunter_workflow import EROS


DEFAULT_MODEL = "eros-beta5"
SINGULARITY_REPO = "https://huggingface.co/OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA"
SINGULARITY_REV = "b1ffe8934a645a78b09271f6082681fd0544c2c7"


class Checkpoint(NamedTuple):
    title: str
    filename: str
    steps: int
    audio_shift: int
    size: int
    sha256: str


CHECKPOINTS = {
    DEFAULT_MODEL: Checkpoint(
        "Eros Max  ·  beta5", EROS, 8, 7, 13_997_668_774,
        "a8067999c65594b462d581c02b8a0573dd42d9812a14c586150a947c13388f2e"),
    "singularity-v3-turbo": Checkpoint(
        "Singularity V3 × Eros  ·  TurboFusion 8",
        "Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_TurboFusion8s_pruned_int8_convrot.safetensors",
        8, 3, 21_054_892_728,
        "2299f7312f8e639581881c02a4579d3a1270f1540dacb264a4a39dd2e33f7d0e"),
    # RAW is not distilled. 20 steps is our base preset, not an 8-step Turbo bake.
    "singularity-v3-raw": Checkpoint(
        "Singularity V3 × Eros  ·  RAW 20",
        "Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_pruned_int8_convrot.safetensors",
        20, 3, 21_054_892_664,
        "0935e5a57b5a16b61e14d752dd8cda52c722db056d2a25be1f07cdbae1ae37d8"),
}


def select_checkpoint(base, model):
    if model not in CHECKPOINTS:
        raise ValueError("H3_FOXHUNTER_MODEL must be one of: " + ", ".join(CHECKPOINTS))
    if model == DEFAULT_MODEL:
        return
    preset = CHECKPOINTS[model]
    original, = (f for f in base["files"] if f["path"] == "diffusion_models/" + EROS)
    base["files"][base["files"].index(original)] = {
        "path": "diffusion_models/" + preset.filename,
        "source_url": f"{SINGULARITY_REPO}/resolve/{SINGULARITY_REV}/{preset.filename}",
        "source_license_url": SINGULARITY_REPO,
        "size": preset.size, "sha256": preset.sha256, "verify_sha256": True,
    }
    base["total_bytes"] = sum(f["size"] for f in base["files"])
    base["foxhunter_model"] = model
