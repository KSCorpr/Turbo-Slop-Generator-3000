"""Pinned Reference Fidelity image-editing LoRA by banyenbkk for MiniMax H3 Image."""
from __future__ import annotations

from . import model_store, moss_dmd, settings, transfers

REPO = "banyenbkk/H3_Image_Reference_Fidelity"
REVISION = "7672768a1e39058e2c93c28322a8f651ac321200"
FILENAME = "H3_Image_Fidelity_E10.safetensors"
FILE_SIZE = 149_192_784
SHA256 = "4d4487dddc3b61f11765e963b6b24afafa8820a7de72bb08c2bcf7cea4ec3844"
LORA_NAME = "h3-image-fidelity/" + FILENAME.removesuffix(".safetensors")
STRENGTH = 1.0


def path():
    return settings.LORA_DIR / (LORA_NAME + ".safetensors")


def strip_tag(prompt):
    return moss_dmd.strip_tag(prompt, LORA_NAME)


def ready():
    return moss_dmd.ready(path(), FILE_SIZE)


def install(log=print):
    log("Downloading / verifying banyenbkk's H3 Image Reference Fidelity LoRA (E10, 149 MB)…")
    transfers.hf_hub_download(
        repo_id=REPO,
        filename=FILENAME,
        revision=REVISION,
        local_dir=str(path().parent),
    )
    if not ready() or model_store.digest(path(), transfers._check_cancelled) != SHA256:
        raise RuntimeError("H3 Image Reference Fidelity LoRA failed verification. Run Install / repair again.")
    log("Installed. In Images → MiniMax H3 Image, choose Reference Fidelity LoRA (LCM, 6 steps).")


def require():
    if not ready():
        raise ValueError("Download MiniMax H3 Image · Reference Fidelity LoRA in Models first.")
