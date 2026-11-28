"""Pinned Kandinsky 6.0 VSR 2.0 (distilled 2-step) artifacts and download helpers."""
from __future__ import annotations

import json
from pathlib import Path

from . import addons, transfers

ADDON = "vsr2"
MODEL_REPO = "kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers"
MODEL_REVISION = "97dec7ebe8b617aecbaac1938d265c7b6cdb35a3"
DIFFUSERS_SPEC = "diffusers>=0.42.0,<1"
VALID_SCALES = (2, 2.25, 4)
DEFAULT_SCALE = 2
DEFAULT_STEPS = 2

# Exact Diffusers bundle files (~17.45 GB total: 3.19 GB DiT + 7.31 GB Latent Upscaler + 6.96 GB K-VAE).
FILES: dict[str, int] = {
    "model_index.json": 359,
    "scheduler/scheduler_config.json": 231,
    "latent_upscaler/config.json": 2258,
    "latent_upscaler/diffusion_pytorch_model.safetensors": 7_308_101_968,
    "transformer/config.json": 1214,
    "transformer/diffusion_pytorch_model.safetensors": 3_187_645_192,
    "vae/config.json": 569,
    "vae/diffusion_pytorch_model.safetensors": 6_955_556_660,
}


def model_dir() -> Path:
    return addons.root(ADDON) / "models"


def weights_ready() -> bool:
    root = model_dir()
    return all(
        (root / name).is_file() and (root / name).stat().st_size == size
        for name, size in FILES.items()
    )


def ready() -> bool:
    try:
        marker = json.loads(
            (addons.root(ADDON) / "installed.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return False
    return (
        addons.ready(ADDON)
        and marker.get("revision") == MODEL_REVISION
        and marker.get("pipeline") == "Kandinsky6SRPipeline"
        and weights_ready()
    )


def download_models(log=print) -> None:
    for filename, size in FILES.items():
        log("Kandinsky VSR 2.0: " + filename)
        path = Path(
            transfers.hf_hub_download(
                repo_id=MODEL_REPO,
                filename=filename,
                revision=MODEL_REVISION,
                local_dir=str(model_dir()),
            )
        )
        if path.stat().st_size != size:
            raise RuntimeError("Incomplete Kandinsky VSR 2.0 file: " + filename)
