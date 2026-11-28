"""Pinned Kromoss DMD2 adapter for native, unmerged MOSS inference."""
from __future__ import annotations

from . import moss_dmd, settings, transfers

REPO = "lodestones/Kromoss"
REVISION = "f2267fbae7c038441b8d3bd8b7c90f2107ce58f4"
FILENAME = "experimental/opd-priming-8-steps-dmd2-lora_cfg-static.safetensors"
LEGACY_FILENAME = "8-steps-dmd2-lora.safetensors"
FILE_SIZE = 1_189_176_800
SHA256 = "1e5cab4428f38b21b398ba2afd017b49e8f9523f9a3a1984187638d95b80feff"
LORA_NAME = "kromoss-dmd2/experimental/opd-priming-8-steps-dmd2-lora_cfg-static"
LEGACY_LORA_NAME = "kromoss-dmd2/8-steps-dmd2-lora"
STRENGTH = 1.0


def path():
    primary = settings.LORA_DIR / "kromoss-dmd2" / FILENAME
    legacy = settings.LORA_DIR / "kromoss-dmd2" / LEGACY_FILENAME
    if not primary.is_file() and legacy.is_file():
        return legacy
    return primary


def active_lora_name():
    p = path()
    if p.name == LEGACY_FILENAME:
        return LEGACY_LORA_NAME
    return LORA_NAME


def strip_tag(prompt):
    cleaned = moss_dmd.strip_tag(prompt, LORA_NAME)
    return moss_dmd.strip_tag(cleaned, LEGACY_LORA_NAME)


def ready():
    return moss_dmd.ready(path(), FILE_SIZE)


def install(log=print):
    log("Downloading / verifying the Kromoss OPD-priming DMD2 adapter (1.19 GB)…")
    target_parent = settings.LORA_DIR / "kromoss-dmd2"
    transfers.hf_hub_download(repo_id=REPO, filename=FILENAME,
                              revision=REVISION, local_dir=str(target_parent))
    require()
    log("Installed. In Images → Kromoss, select DMD2 fast (8 steps).")


def require():
    if not ready():
        raise ValueError("Download the Kromoss · DMD2 8-step adapter in Models first.")
    moss_dmd.validate(path())

