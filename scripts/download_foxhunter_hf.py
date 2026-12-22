#!/usr/bin/env python3
"""Fetch FoxHunter's private HF LoRA without putting HF_TOKEN in logs or URLs."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path, PurePosixPath

from download_lora import inspect_safetensors
from verify_models import verify_one
from foxhunter_profiles import LIPS


def validate_asset(asset: dict) -> None:
    path = PurePosixPath(asset["path"])
    source = PurePosixPath(asset["source_path"])
    if (len(path.parts) != 3 or path.parts[:2] != ("loras", "MINIMAX")
            or not re.fullmatch(r"[A-Za-z0-9_.-]+\.safetensors", path.name)):
        raise ValueError("Private HF asset must be a LoRA in loras/MINIMAX")
    if (len(source.parts) != 1 or source.name != path.name
            or not re.fullmatch(r"[A-Za-z0-9_.-]+\.safetensors", source.name)):
        raise ValueError("Private HF source filename does not match the LoRA destination")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", asset["source_repo_id"]):
        raise ValueError("Invalid private HF repository ID")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", asset["source_revision"]):
        raise ValueError("Invalid private HF revision")
    if int(asset["size"]) <= 0 or not re.fullmatch(r"[0-9a-f]{64}", asset["sha256"]):
        raise ValueError("Private HF LoRA needs a pinned size and SHA256")


def checked(root: Path, asset: dict) -> bool:
    path = root / asset["path"]
    if verify_one(root, asset, "sha256")[1] != "ok":
        return False
    try:
        inspect_safetensors(path)
    except (ValueError, RuntimeError, UnicodeError):
        return False
    return True


def download(asset: dict, root: Path, token: str, retries: int) -> None:
    validate_asset(asset)
    destination = root / asset["path"]
    if not destination.resolve().is_relative_to(root.resolve()):
        raise ValueError("Private HF LoRA destination escapes the model directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    if destination.is_symlink() or partial.is_symlink():
        raise ValueError("Private HF LoRA download paths must not be symlinks")
    if checked(root, asset):
        print(f"[foxhunter-hf] {destination.name} already verified", flush=True)
        return
    if not token or any(ord(c) < 32 for c in token):
        raise ValueError("HF_TOKEN with access to the selected HF repository is required")

    from huggingface_hub import HfApi, hf_hub_download

    for attempt in range(1, retries + 1):
        try:
            revision = asset["source_revision"]
            if not re.fullmatch("[0-9a-f]{40}", revision):
                revision = HfApi(token=token).model_info(
                    asset["source_repo_id"], revision=revision, token=token
                ).sha
            print(f"[foxhunter-hf] {destination.name}: attempt {attempt}/{retries}, revision {revision}", flush=True)
            cached = hf_hub_download(
                repo_id=asset["source_repo_id"], filename=asset["source_path"],
                revision=revision, token=token,
            )
            shutil.copyfile(cached, partial)
            if not checked(root, dict(asset, path=str(PurePosixPath(asset["path"]).with_name(partial.name)))):
                raise ValueError("Private HF LoRA size, SHA256 or safetensors verification failed")
            os.replace(partial, destination)
            print(f"[foxhunter-hf] {destination.name} ready; size and SHA256 verified", flush=True)
            return
        except Exception:
            # HF exceptions can include signed URLs or account details. Never print them.
            if attempt == retries:
                raise RuntimeError(
                    "Private HF LoRA download failed; check HF_TOKEN repository access "
                    "and that the supplied file matches the pinned SHA256"
                ) from None
            time.sleep(3 * attempt)


def download_lips(root, token, retries, mode):
    """Resolve main once on the Pod, then verify the exact LFS object from that commit."""
    if mode == "0":
        return
    if mode not in ("auto", "1"):
        raise ValueError("H3_LICKING_LIPS must be auto, 1 or 0")
    try:
        if not token:
            raise ValueError("HF_TOKEN missing")
        from huggingface_hub import get_hf_file_metadata, hf_hub_url

        repo = "uwgm/nikke-civitai-backup"
        name = Path(LIPS).name
        metadata = get_hf_file_metadata(hf_hub_url(repo, name, revision="main"), token=token)
        if not re.fullmatch("[0-9a-f]{40}", metadata.commit_hash or ""):
            raise ValueError("Missing HF commit")
        asset = dict(path="loras/" + LIPS, source_path=name, source_repo_id=repo,
                     source_revision=metadata.commit_hash, size=metadata.size, sha256=metadata.etag)
        validate_asset(asset)
        download(asset, root, token, retries)
        return "loras/" + LIPS
    except Exception:
        message = "LickingLips unavailable: check HF_TOKEN access to uwgm/nikke-civitai-backup and file integrity"
        if mode == "1":
            raise RuntimeError(message) from None
        print(f"[foxhunter-hf] {message}; continuing without the optional LoRA", flush=True)


def download_private(manifest, root):
    token = os.environ.get("HF_TOKEN", "").strip()
    retries = max(1, int(os.environ.get("DOWNLOAD_RETRIES", "3")))
    for item in manifest["files"]:
        if item.get("auth") == "hf":
            download(item, root, token, retries)
    return download_lips(root, token, retries, os.environ.get("H3_LICKING_LIPS", "auto"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    download_private(manifest, args.root)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("[foxhunter-hf] ERROR: private LoRA setup failed; ComfyUI will not start", file=sys.stderr)
        raise SystemExit(1) from None
