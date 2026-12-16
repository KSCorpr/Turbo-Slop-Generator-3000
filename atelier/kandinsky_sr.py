"""Pinned Kandinsky ImageSR 2.0 artifacts and download helpers (no Torch import)."""
from __future__ import annotations

import json
from pathlib import Path

from . import addons, settings, transfers

SOURCE_REPO = "kandinskylab/kandinsky-image-sr"
SOURCE_COMMIT = "6c2405796cf7576b0cffff27acd103d667b91ca8"
MODEL_REPO = "kandinskylab/Kandinsky-ImageSR-2.0"
MODEL_REVISION = "7d5b5ed7def0b45b98f398c0b295a6b1658863db"

# Official MIT Kandinsky ImageSR 2.0 GGUF Q8_0 (3.95 GiB DiT + 0.16 GiB FLUX.1-schnell VAE = 4.11 GiB).
# Runs natively in sd.cpp via DGL (PR #2455+, 100% VRAM-resident on 11-12 GB GPUs, 43.14 dB PSNR vs BF16,
# supports x1 native enhancement, x2, x4, and all 26 baked creativity timesteps 0..8).
GGUF_REPO = "kandinskylab/Kandinsky-ImageSR-2.0-GGUF"
GGUF_REVISION = "a7404c7cee2ea0d3dc216dd181102543dc906f5c"
GGUF_DIT_FILE = "Kandinsky-ImageSR-2.0-x1-Q8_0.gguf"
GGUF_VAE_FILE = "vae/diffusion_pytorch_model.safetensors"
GGUF_FILES: dict[str, int] = {
    GGUF_DIT_FILE: 4_243_504_000,
    GGUF_VAE_FILE: 167_666_902,
}

CATALOG_VARIANTS: tuple[tuple[str, str], ...] = (
    ("Native sd.cpp · GGUF Q8_0 (4.1 GB · 100% VRAM · ×1/×2/×4 · recommended)", "gguf"),
    ("Legacy Diffusers · BF16 (10.4 GB · isolated venv · StrataRing)", "diffusers"),
)

# Exact legacy Diffusers bundle files (10.42 GB total: 5B baked Kandinsky 5 transformer
# + Apache-2.0 FLUX.1-schnell AutoencoderKL). Public MIT + Apache-2.0 release.
FILES: dict[str, int] = {
    "model_index.json": 455,
    "transformer/config.json": 628,
    "transformer/diffusion_pytorch_model.safetensors.index.json": 90_362,
    "transformer/diffusion_pytorch_model-00001-of-00003.safetensors": 4_988_839_016,
    "transformer/diffusion_pytorch_model-00002-of-00003.safetensors": 4_993_423_840,
    "transformer/diffusion_pytorch_model-00003-of-00003.safetensors": 268_045_424,
    "vae/config.json": 824,
    "vae/diffusion_pytorch_model.safetensors": 167_666_902,
}

# Calibrated flow timesteps from kandinsky_image_sr.pipeline.CREATIVITY_TIMESTEPS
# (all 26 values are baked into both the official GGUF Q8_0 and sd.cpp kandinsky_imagesr.hpp).
# Creativity level 0..8; level 4 is the default per factor (x1=0.05, x2=0.15, x4=0.244).
CREATIVITY_TIMESTEPS: dict[int, tuple[float, ...]] = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}
DEFAULT_CREATIVITY = 4


def model_dir() -> Path:
    return addons.root("kandinsky-sr") / "models"


def gguf_dir() -> Path:
    return settings.model_repo_dir(GGUF_REPO)


def gguf_dit_path() -> Path:
    return gguf_dir() / GGUF_DIT_FILE


def gguf_vae_path() -> Path:
    """Return the native GGUF repo's FLUX VAE, or reuse the identical legacy VAE if present."""
    primary = gguf_dir() / GGUF_VAE_FILE
    expected_size = GGUF_FILES[GGUF_VAE_FILE]
    if primary.is_file() and primary.stat().st_size == expected_size:
        return primary
    legacy = model_dir() / GGUF_VAE_FILE
    if legacy.is_file() and legacy.stat().st_size == expected_size:
        return legacy
    return primary


def gguf_ready() -> bool:
    dit = gguf_dit_path()
    vae = gguf_vae_path()
    return (
        dit.is_file()
        and dit.stat().st_size == GGUF_FILES[GGUF_DIT_FILE]
        and vae.is_file()
        and vae.stat().st_size == GGUF_FILES[GGUF_VAE_FILE]
    )


def weights_ready() -> bool:
    root = model_dir()
    return all(
        (root / name).is_file() and (root / name).stat().st_size == size
        for name, size in FILES.items()
    )


def ready() -> bool:
    try:
        marker = json.loads(
            (addons.root("kandinsky-sr") / "installed.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return False
    return (
        addons.ready("kandinsky-sr")
        and marker.get("commit") == SOURCE_COMMIT
        and marker.get("revision") == MODEL_REVISION
        and (addons.root("kandinsky-sr") / "source" / "src" / "kandinsky_image_sr" / "pipeline.py").is_file()
        and weights_ready()
    )


def any_ready() -> bool:
    return gguf_ready() or ready()


def download_gguf(log=print) -> dict[str, Path]:
    """Download official Kandinsky ImageSR 2.0 GGUF Q8_0 (3.95 GiB) + FLUX VAE (0.16 GiB)."""
    target_dir = gguf_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}

    dit_dest = gguf_dit_path()
    dit_size = GGUF_FILES[GGUF_DIT_FILE]
    if dit_dest.is_file() and dit_dest.stat().st_size == dit_size:
        log(f"Kandinsky ImageSR 2.0 GGUF Q8_0: already installed — {dit_dest.name}")
        out["dit"] = dit_dest
    else:
        log(f"Downloading Kandinsky ImageSR 2.0 GGUF Q8_0 (~3.95 GiB): {GGUF_REPO} / {GGUF_DIT_FILE}")
        dit_path = Path(
            transfers.hf_hub_download(
                repo_id=GGUF_REPO,
                filename=GGUF_DIT_FILE,
                revision=GGUF_REVISION,
                local_dir=str(target_dir),
            )
        )
        if dit_path.stat().st_size != dit_size:
            raise RuntimeError("Incomplete Kandinsky ImageSR 2.0 file: " + GGUF_DIT_FILE)
        out["dit"] = dit_path

    vae_existing = gguf_vae_path()
    vae_size = GGUF_FILES[GGUF_VAE_FILE]
    if vae_existing.is_file() and vae_existing.stat().st_size == vae_size:
        log(f"Kandinsky ImageSR 2.0 FLUX VAE: already installed — {vae_existing.name}")
        out["vae"] = vae_existing
    else:
        log(f"Downloading Kandinsky ImageSR 2.0 FLUX VAE (~0.16 GiB): {GGUF_REPO} / {GGUF_VAE_FILE}")
        vae_path = Path(
            transfers.hf_hub_download(
                repo_id=GGUF_REPO,
                filename=GGUF_VAE_FILE,
                revision=GGUF_REVISION,
                local_dir=str(target_dir),
            )
        )
        if vae_path.stat().st_size != vae_size:
            raise RuntimeError("Incomplete Kandinsky ImageSR 2.0 file: " + GGUF_VAE_FILE)
        out["vae"] = vae_path

    return out


def download_models(log=print) -> None:
    for filename, size in FILES.items():
        log("Kandinsky ImageSR 2.0: " + filename)
        path = Path(
            transfers.hf_hub_download(
                repo_id=MODEL_REPO,
                filename=filename,
                revision=MODEL_REVISION,
                local_dir=str(model_dir()),
            )
        )
        if path.stat().st_size != size:
            raise RuntimeError("Incomplete Kandinsky ImageSR 2.0 file: " + filename)
