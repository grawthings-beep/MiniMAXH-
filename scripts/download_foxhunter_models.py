#!/usr/bin/env python3
"""Download public FoxHunter weights and the private LoRA in parallel."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import tempfile
from pathlib import Path


def public_manifest(manifest: dict) -> dict:
    public = {**manifest}
    public["files"] = [item for item in manifest["files"] if item.get("auth") != "hf"]
    public["total_bytes"] = sum(int(item["size"]) for item in public["files"])
    return public


def download_groups(manifest: dict) -> dict[str, dict]:
    """Separate transfer backends so neither waits on or retries the other's files."""
    public = public_manifest(manifest)
    groups = {}
    for label, direct in (("ranges", True), ("xet", False)):
        files = [f for f in public["files"] if ("source_url" in f) == direct]
        if files:
            groups[label] = {**public, "files": files, "total_bytes": sum(f["size"] for f in files)}
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    private_assets = [item for item in manifest["files"] if item.get("auth") == "hf"]
    if os.environ.get("H3_LICKING_LIPS", "auto") not in ("auto", "1", "0"):
        raise ValueError("H3_LICKING_LIPS must be auto, 1 or 0")
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token and private_assets:
        raise ValueError("HF_TOKEN with access to uwgm/illustrious is required")
    # Fail before starting the large public downloads when the private mirror
    # cannot be read by this Pod's token.
    from huggingface_hub import HfApi

    try:
        for private_asset in private_assets:
            info = HfApi(token=token).model_info(
                private_asset["source_repo_id"], revision=private_asset["source_revision"], token=token
            )
            if private_asset["source_path"] not in {item.rfilename for item in info.siblings or []}:
                raise ValueError("LoRA file missing")
    except Exception:
        raise RuntimeError(
            "HF_TOKEN cannot read the requested private LoRA in uwgm/illustrious; "
            "public model downloads were not started"
        ) from None
    scripts = Path(__file__).resolve().parent
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="foxhunter-public-") as temporary:
        jobs = {}
        for label, group in download_groups(manifest).items():
            path = Path(temporary) / f"{label}.json"
            path.write_text(json.dumps(group), encoding="utf-8")
            env = dict(os.environ, MODEL_MANIFEST=str(path), COMFYUI_MODEL_DIR=str(args.root))
            jobs[label] = subprocess.Popen(["bash", str(scripts / "download_models.sh")], env=env)
        jobs["lora"] = subprocess.Popen([
            sys.executable, str(scripts / "download_foxhunter_hf.py"),
            "--manifest", str(args.manifest), "--root", str(args.root),
        ])
        status = {name: job.wait() for name, job in jobs.items()}
        if any(status.values()):
            raise RuntimeError(f"FoxHunter downloads failed {status}; ComfyUI will not start")
        # Each child has already verified its disjoint manifest (including pinned
        # SHA256). Recheck completeness without reading another 14-34 GB.
        for item in manifest["files"]:
            dest = args.root / item["path"]
            if not dest.is_file() or dest.stat().st_size != item["size"]:
                raise RuntimeError(f"Incomplete FoxHunter model: {item['path']}")
    print(f"[foxhunter] parallel downloads + verification: {time.monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"[foxhunter] {error}", file=sys.stderr)
        raise SystemExit(1) from None
