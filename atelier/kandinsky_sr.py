"""Pinned Kandinsky ImageSR 2.0 & Flash 2B artifacts and download helpers (no Torch import)."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from . import addons, settings, transfers

# kandinsky-image-sr 1.2.0: supports Original 4B (accelerated) AND Flash 2B (GGUF/ConvRot + TAEF1).
SOURCE_REPO = "kandinskylab/kandinsky-image-sr"
SOURCE_COMMIT = "f36d13393a9383f0139f2c38a23bcacade159d01"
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

# Official MIT Kandinsky ImageSR 2.0 Flash 2B · GGUF Q8_0 (2.20 GB DiT + configs + shared FLUX VAE).
# Shared latent grid with 31x31 sliding neighborhood attention, wavelet color correction, x1/x2/x4.
FLASH_REPO = "kandinskylab/Kandinsky-ImageSR-2.0-Flash"
FLASH_REVISION = "18fa6a871d88c80bc02c92cfe36e8d8eaf98bff6"
FLASH_GGUF_REPO = "kandinskylab/Kandinsky-ImageSR-2.0-Flash-GGUF"
FLASH_GGUF_REVISION = "4c1adf1eac12d9a48734c28583c834aa9fb77a6d"
FLASH_GGUF_FILE = "Kandinsky-ImageSR-2.0-Flash-Q8_0.gguf"
FLASH_GGUF_SIZE = 2_198_999_776
FLASH_BASE_FILES: dict[str, int] = {
    "model_index.json": 477,
    "transformer/config.json": 2_346,
    "vae/config.json": 824,
    "vae/diffusion_pytorch_model.safetensors": 167_666_902,
}

# Official MIT Kandinsky ImageSR 2.0 Flash 2B · INT8 ConvRot (1.93 GiB DiT + shared 0.16 GiB FLUX VAE).
# Runs 100% natively in sd.cpp via DGL (PR #2678, build 1281+): zero PyTorch venv, native CUDA 31x31
# neighborhood attention on a shared latent grid, tiled VAE, and wavelet low-frequency color lock.
FLASH_CONVROT_REPO = "kandinskylab/Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot"
FLASH_CONVROT_REVISION = "b20680de1a5f756a0fa0c4f25683c656460263e2"
FLASH_CONVROT_FILE = "Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot.safetensors"
FLASH_CONVROT_SIZE = 2_077_009_336

# Optional tiny autoencoder for ultra-fast Flash preview (~9.8 MB, MIT).
TAEF1_REPO = "madebyollin/taef1"
TAEF1_REVISION = "b1b2d00e9e440cfbf3dedb34266864da86016ceb"
TAEF1_FILES: dict[str, int] = {
    "config.json": 660,
    "diffusion_pytorch_model.safetensors": 9_848_636,
}

CATALOG_VARIANTS: tuple[tuple[str, str], ...] = (
    ("Native sd.cpp · 4B GGUF Q8_0 (4.1 GB · 100% VRAM · ×1/×2/×4 · best for 8K)", "gguf"),
    ("Native sd.cpp · Flash 2B INT8 ConvRot (2.1 GB · zero venv · wavelet color · ×1/×2/×4 · fastest)", "flash-sdcpp"),
    ("Flash 2B · PyTorch GGUF Q8_0 (2.2 GB · optional TAEF1 preview · ×1/×2/×4)", "flash-gguf"),
    ("Legacy Diffusers · 4B BF16 (10.4 GB · isolated venv · StrataRing)", "diffusers"),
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


def flash_model_dir() -> Path:
    return settings.model_repo_dir(FLASH_REPO)


def flash_gguf_dir() -> Path:
    return settings.model_repo_dir(FLASH_GGUF_REPO)


def flash_gguf_path() -> Path:
    return flash_gguf_dir() / FLASH_GGUF_FILE


def flash_native_dir() -> Path:
    return settings.model_repo_dir(FLASH_CONVROT_REPO)


def flash_native_dit_path() -> Path:
    return flash_native_dir() / FLASH_CONVROT_FILE


def taef1_dir() -> Path:
    return settings.model_repo_dir(TAEF1_REPO)


def gguf_vae_path() -> Path:
    """Return the native GGUF repo's FLUX VAE, or reuse an identical local VAE if present."""
    primary = gguf_dir() / GGUF_VAE_FILE
    expected_size = GGUF_FILES[GGUF_VAE_FILE]
    if primary.is_file() and primary.stat().st_size == expected_size:
        return primary
    for candidate in (flash_model_dir() / GGUF_VAE_FILE, model_dir() / GGUF_VAE_FILE):
        if candidate.is_file() and candidate.stat().st_size == expected_size:
            return candidate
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


def flash_native_ready() -> bool:
    dit = flash_native_dit_path()
    vae = gguf_vae_path()
    return (
        dit.is_file()
        and dit.stat().st_size == FLASH_CONVROT_SIZE
        and vae.is_file()
        and vae.stat().st_size == GGUF_FILES[GGUF_VAE_FILE]
    )


def taef1_ready() -> bool:
    root = taef1_dir()
    return all(
        (root / name).is_file() and (root / name).stat().st_size == size
        for name, size in TAEF1_FILES.items()
    )


def flash_weights_ready() -> bool:
    gguf_file = flash_gguf_path()
    if not (gguf_file.is_file() and gguf_file.stat().st_size == FLASH_GGUF_SIZE):
        return False
    base = flash_model_dir()
    return all(
        (base / name).is_file() and (base / name).stat().st_size == size
        for name, size in FLASH_BASE_FILES.items()
    )


def _read_marker() -> dict:
    try:
        data = json.loads((addons.root("kandinsky-sr") / "installed.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def flash_ready() -> bool:
    marker = _read_marker()
    return (
        addons.ready("kandinsky-sr")
        and marker.get("commit") == SOURCE_COMMIT
        and marker.get("flash_gguf_revision") == FLASH_GGUF_REVISION
        and (addons.root("kandinsky-sr") / "source" / "src" / "kandinsky_image_sr" / "fast.py").is_file()
        and flash_weights_ready()
    )


def weights_ready() -> bool:
    root = model_dir()
    return all(
        (root / name).is_file() and (root / name).stat().st_size == size
        for name, size in FILES.items()
    )


def ready() -> bool:
    marker = _read_marker()
    return (
        addons.ready("kandinsky-sr")
        and marker.get("commit") == SOURCE_COMMIT
        and marker.get("revision") == MODEL_REVISION
        and (addons.root("kandinsky-sr") / "source" / "src" / "kandinsky_image_sr" / "pipeline.py").is_file()
        and weights_ready()
    )


def any_ready() -> bool:
    return gguf_ready() or flash_native_ready() or flash_ready() or ready()


def _reuse_existing_flux_vae(dest: Path, expected_size: int) -> bool:
    if dest.is_file() and dest.stat().st_size == expected_size:
        return True
    for candidate in (gguf_dir() / GGUF_VAE_FILE, model_dir() / GGUF_VAE_FILE, flash_model_dir() / GGUF_VAE_FILE):
        if candidate == dest:
            continue
        if candidate.is_file() and candidate.stat().st_size == expected_size:
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(candidate, dest)
            except OSError:
                shutil.copyfile(candidate, dest)
            return True
    return False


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


def download_flash_native(log=print) -> dict[str, Path]:
    """Download official Kandinsky ImageSR 2.0 Flash 2B INT8 ConvRot (1.93 GiB) + shared FLUX VAE (0.16 GiB)."""
    target_dir = flash_native_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}

    dit_dest = flash_native_dit_path()
    if dit_dest.is_file() and dit_dest.stat().st_size == FLASH_CONVROT_SIZE:
        log(f"Kandinsky Flash 2B INT8 ConvRot: already installed — {dit_dest.name}")
        out["dit"] = dit_dest
    else:
        log(
            f"Downloading Kandinsky Flash 2B INT8 ConvRot (~1.93 GiB): "
            f"{FLASH_CONVROT_REPO} / {FLASH_CONVROT_FILE}"
        )
        dit_path = Path(
            transfers.hf_hub_download(
                repo_id=FLASH_CONVROT_REPO,
                filename=FLASH_CONVROT_FILE,
                revision=FLASH_CONVROT_REVISION,
                local_dir=str(target_dir),
            )
        )
        if dit_path.stat().st_size != FLASH_CONVROT_SIZE:
            raise RuntimeError("Incomplete Kandinsky ImageSR 2.0 Flash file: " + FLASH_CONVROT_FILE)
        out["dit"] = dit_path

    vae_existing = gguf_vae_path()
    vae_size = GGUF_FILES[GGUF_VAE_FILE]
    if vae_existing.is_file() and vae_existing.stat().st_size == vae_size:
        log(f"Kandinsky Flash 2B FLUX VAE: reused existing — {vae_existing.name}")
        out["vae"] = vae_existing
    else:
        vae_dir = gguf_dir()
        vae_dir.mkdir(parents=True, exist_ok=True)
        log(f"Downloading Kandinsky Flash 2B FLUX VAE (~0.16 GiB): {GGUF_REPO} / {GGUF_VAE_FILE}")
        vae_path = Path(
            transfers.hf_hub_download(
                repo_id=GGUF_REPO,
                filename=GGUF_VAE_FILE,
                revision=GGUF_REVISION,
                local_dir=str(vae_dir),
            )
        )
        if vae_path.stat().st_size != vae_size:
            raise RuntimeError("Incomplete Kandinsky ImageSR 2.0 file: " + GGUF_VAE_FILE)
        out["vae"] = vae_path

    return out


def download_flash_gguf(log=print) -> dict[str, Path]:
    """Download Flash 2B GGUF Q8_0 (2.20 GB) + minimal Flash configs/VAE (no 4.07 GB BF16 DiT)."""
    base_dir = flash_model_dir()
    base_dir.mkdir(parents=True, exist_ok=True)
    gguf_root = flash_gguf_dir()
    gguf_root.mkdir(parents=True, exist_ok=True)

    for filename, size in FLASH_BASE_FILES.items():
        dest = base_dir / filename
        if filename == GGUF_VAE_FILE and _reuse_existing_flux_vae(dest, size):
            log(f"Kandinsky Flash 2B: reused existing FLUX VAE ({dest.name}).")
            continue
        if dest.is_file() and dest.stat().st_size == size:
            log(f"Kandinsky Flash 2B: already installed — {filename}")
            continue
        log(f"Downloading Kandinsky Flash 2B config/VAE: {FLASH_REPO} / {filename}")
        path = Path(
            transfers.hf_hub_download(
                repo_id=FLASH_REPO,
                filename=filename,
                revision=FLASH_REVISION,
                local_dir=str(base_dir),
            )
        )
        if path.stat().st_size != size:
            raise RuntimeError("Incomplete Kandinsky ImageSR 2.0 Flash file: " + filename)

    dit_dest = flash_gguf_path()
    if dit_dest.is_file() and dit_dest.stat().st_size == FLASH_GGUF_SIZE:
        log(f"Kandinsky Flash 2B GGUF Q8_0: already installed — {dit_dest.name}")
    else:
        log(f"Downloading Kandinsky Flash 2B GGUF Q8_0 (~2.20 GB): {FLASH_GGUF_REPO} / {FLASH_GGUF_FILE}")
        dit_path = Path(
            transfers.hf_hub_download(
                repo_id=FLASH_GGUF_REPO,
                filename=FLASH_GGUF_FILE,
                revision=FLASH_GGUF_REVISION,
                local_dir=str(gguf_root),
            )
        )
        if dit_path.stat().st_size != FLASH_GGUF_SIZE:
            raise RuntimeError("Incomplete Kandinsky ImageSR 2.0 Flash file: " + FLASH_GGUF_FILE)
        dit_dest = dit_path

    return {"model_dir": base_dir, "weights": dit_dest}


def download_taef1(log=print) -> Path:
    """Download optional TAEF1 tiny autoencoder (~9.8 MB) for offline Flash fast previews."""
    root = taef1_dir()
    root.mkdir(parents=True, exist_ok=True)
    for filename, size in TAEF1_FILES.items():
        dest = root / filename
        if dest.is_file() and dest.stat().st_size == size:
            continue
        log(f"Downloading optional TAEF1 fast preview VAE: {TAEF1_REPO} / {filename}")
        path = Path(
            transfers.hf_hub_download(
                repo_id=TAEF1_REPO,
                filename=filename,
                revision=TAEF1_REVISION,
                local_dir=str(root),
            )
        )
        if path.stat().st_size != size:
            raise RuntimeError("Incomplete TAEF1 file: " + filename)
    return root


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
