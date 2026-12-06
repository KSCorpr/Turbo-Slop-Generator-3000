"""Pinned 2-step pDMD distillation LoRA by akhaliq for MiniMax H3 Image."""
from __future__ import annotations

from . import model_store, moss_dmd, settings, transfers

REPO = "akhaliq/minimax-h3-image-pdmd-2step"
REVISION = "ef1e3b9a237fc7a57ba4d07174ecca397d695d8a"
FILENAME = "minimax_h3_pdmd_2nfe_comfyui.safetensors"
FILE_SIZE = 1_956_194_168
SHA256 = "5feaeef13df31f98f36364a95e7ce9e8ff0afd71570d1c53d7c3be599e3a0f22"
LORA_NAME = "h3-image-pdmd-2step/" + FILENAME.removesuffix(".safetensors")
STRENGTH = 1.0
FLOW_SHIFT = 12.0


def path():
    return settings.LORA_DIR / (LORA_NAME + ".safetensors")


def strip_tag(prompt):
    return moss_dmd.strip_tag(prompt, LORA_NAME)


def ready():
    return moss_dmd.ready(path(), FILE_SIZE)


def install(log=print):
    log("Downloading / verifying akhaliq's MiniMax H3 Image pDMD 2-step LoRA (1.96 GB)…")
    transfers.hf_hub_download(
        repo_id=REPO,
        filename=FILENAME,
        revision=REVISION,
        local_dir=str(path().parent),
    )
    if not ready() or model_store.digest(path(), transfers._check_cancelled) != SHA256:
        raise RuntimeError("MiniMax H3 Image pDMD 2-step LoRA failed verification. Run Install / repair again.")
    log("Installed. In Images → MiniMax H3 Image, choose pDMD fast (Euler, 2 steps).")


def require():
    if not ready():
        raise ValueError("Download MiniMax H3 Image · pDMD 2-step LoRA in Models first.")
