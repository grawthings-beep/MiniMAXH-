"""Acquire only requested mosaic assets. No weight or token is baked into Docker."""
import os
import sys
from pathlib import Path

import download_auto_mosaic as archive

SAM_REV = "daa63191845a41281374e725f4c9e51c7a824460"
SAM_NAME = "sam3.1_multiplex.pt"
SAM_SIZE = 3502755717
SAM_SHA256 = "0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6"
YOLO = "ntd11_anime_nsfw_segm_v5.pt"


def ensure(mode):
    if mode not in ("Fast", "Precision", "Ultra"):
        raise ValueError("unknown mosaic mode")
    root = Path(os.environ.get("COMFYUI_MODEL_DIR", "/opt/ComfyUI/models"))
    spec = Path(__file__).resolve().parents[1] / "manifests/auto_mosaic.json"
    item = archive.load_spec(spec)
    directory = root / "auto_mosaic"
    zip_path = root / item["path"]
    if not zip_path.is_file():
        os.environ["AUTO_MOSAIC_MANIFEST"] = str(spec)
        os.environ["AUTO_MOSAIC_REQUIRED"] = "1"
        archive.main()
    archive.verify_archive(zip_path, int(item["size_bytes"]), item["sha256"])
    # Do not trust a pre-existing .pt with merely the expected byte count.
    archive.extract_verified_member(zip_path, YOLO, directory / YOLO)
    if mode == "Fast":
        return directory
    from huggingface_hub import hf_hub_download
    sam = directory / SAM_NAME
    if not sam.is_file() or sam.stat().st_size != SAM_SIZE or archive.sha256(sam) != SAM_SHA256:
        token = os.environ.get("HF_TOKEN", "").strip()
        if not token:
            raise RuntimeError("SAM 3.1 requires HF_TOKEN and gated access to facebook/sam3.1")
        try:
            hf_hub_download(repo_id="facebook/sam3.1", filename=SAM_NAME, revision=SAM_REV,
                            local_dir=directory, token=token, force_download=sam.exists())
        except Exception:
            raise RuntimeError("SAM 3.1 download failed; check HF_TOKEN, facebook/sam3.1 access and disk space") from None
        if sam.stat().st_size != SAM_SIZE or archive.sha256(sam) != SAM_SHA256:
            raise RuntimeError("SAM 3.1 size or SHA256 mismatch")
    return directory


if __name__ == "__main__":
    ensure(sys.argv[1])
