"""Pinned Krea 2 Realism V2 LoRA by RudySen for Krea 2 Turbo."""
from __future__ import annotations

from . import model_store, moss_dmd, settings, transfers

REPO = "RudySen/Krea2-realism-V2"
REVISION = "ad6f07e426303e7087d215362dbc057b0073dca3"
FILENAME = "Krea2-realism-V2.safetensors"
FILE_SIZE = 1_562_410_344
SHA256 = "fb0048ce3340adc2842ccfcc1a9a61a9773b6628b01ae5a2e139ca9c679e715d"
LORA_NAME = "krea2-realism-v2/" + FILENAME.removesuffix(".safetensors")
STRENGTH = 1.0


def path():
    return settings.LORA_DIR / (LORA_NAME + ".safetensors")


def strip_tag(prompt):
    return moss_dmd.strip_tag(prompt, LORA_NAME)


def ready():
    return moss_dmd.ready(path(), FILE_SIZE)


def install(log=print):
    log("Downloading / verifying RudySen's Krea 2 Realism V2 LoRA (1.56 GB)…")
    transfers.hf_hub_download(repo_id=REPO, filename=FILENAME, revision=REVISION,
                              local_dir=str(path().parent))
    if not ready() or model_store.digest(path(), transfers._check_cancelled) != SHA256:
        raise RuntimeError("Krea 2 Realism V2 LoRA failed verification. Run Install / repair again.")
    log("Installed. In Images → Krea 2 Turbo, choose Realism V2 LoRA (8 steps).")


def require():
    if not ready():
        raise ValueError("Download Krea 2 Turbo · Realism V2 LoRA in Models first.")
