"""LTX-2.5 22B Audio+Video weight catalog (100% ungated, SHA-256 verified).

Uses Unsloth Dynamic 2.0 GGUFs (Distilled 8+3 step & Dev 20-step), conv video
VAE, stereo audio VAE, and x2 spatial latent upscaler from
``unsloth/LTX-2.5-GGUF``, paired with the ungated Q4_K_M/Q6_K-projection
Gemma 4 12B LTX-2.5 text encoder from ``Rootport/Nz-Gemma4-12B-LTX25``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import hardware, model_store, settings, transfers


@dataclass(frozen=True)
class Weight:
    repo: str
    revision: str
    filename: str
    sha: str
    size_gb: float = 0.0

    def path(self) -> Path:
        return settings.model_repo_dir(self.repo) / self.filename


@dataclass(frozen=True)
class VariantSpec:
    key: str
    label: str
    weight: Weight
    distilled: bool
    default_steps: int
    default_cfg: float


UNSLOTH_REPO = "unsloth/LTX-2.5-GGUF"
UNSLOTH_REV = "ac3c540c6025903784336e99b2dc179385c4c3b7"

ENCODER_REPO = "Rootport/Nz-Gemma4-12B-LTX25"
ENCODER_REV = "22cd8d692a6be282c4f0d4d7c9d8bd60267664eb"

SHARED_WEIGHTS: dict[str, Weight] = {
    "text_encoder": Weight(
        ENCODER_REPO,
        ENCODER_REV,
        "TextEncoder/LTX-2.5-gemma4-12b-text-encoder-Q4_K_M.gguf",
        "4e69e4a33065c856e039fb4c1b78adffae582c4da14b633224136a7e7e30fb90",
        9.23,
    ),
    "vae": Weight(
        UNSLOTH_REPO,
        UNSLOTH_REV,
        "vae/ltx-2.5-video-vae-conv-bf16.safetensors",
        "685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d",
        1.45,
    ),
    "audio_vae": Weight(
        UNSLOTH_REPO,
        UNSLOTH_REV,
        "vae/ltx-2.5-audio-vae-bf16.safetensors",
        "c52733d37f6a7fb7949c3dc0fb468c6cb2169e4d836983a73babb9f0d54837a5",
        0.36,
    ),
    "upscaler": Weight(
        UNSLOTH_REPO,
        UNSLOTH_REV,
        "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        "eb5a71fe4068ee87ccdb1c3aa635e547ca76bd2d30ae20ae889f2c325c0677e8",
        1.00,
    ),
}

DIFFUSION_SPECS: dict[str, VariantSpec] = {
    "distilled-q3": VariantSpec(
        key="distilled-q3",
        label="Distilled · UD-Q3_K_XL (12.0 GB · 8 steps · Recommended 11–12 GB)",
        weight=Weight(
            UNSLOTH_REPO,
            UNSLOTH_REV,
            "distilled/ltx-2.5-22b-distilled-UD-Q3_K_XL.gguf",
            "252fef358340eba8d8a0427641b56e1d034ad1f4f8c307a507b7b265a0f8ff22",
            12.00,
        ),
        distilled=True,
        default_steps=8,
        default_cfg=1.0,
    ),
    "distilled-q4": VariantSpec(
        key="distilled-q4",
        label="Distilled · UD-Q4_K_XL (14.0 GB · 8 steps · Max Distilled HQ)",
        weight=Weight(
            UNSLOTH_REPO,
            UNSLOTH_REV,
            "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf",
            "55442750eb0013d94fffaa4dadb577c5f4dc07107ec04389d41444f6e517d980",
            14.00,
        ),
        distilled=True,
        default_steps=8,
        default_cfg=1.0,
    ),
    "distilled-q2": VariantSpec(
        key="distilled-q2",
        label="Distilled · UD-Q2_K_XL (9.5 GB · 8 steps · Fastest / Low VRAM)",
        weight=Weight(
            UNSLOTH_REPO,
            UNSLOTH_REV,
            "distilled/ltx-2.5-22b-distilled-UD-Q2_K_XL.gguf",
            "d6fdc7e117f1a9780bdbe15c898d63c12a7d747847f54b276b69a6be5ce3c57d",
            9.50,
        ),
        distilled=True,
        default_steps=8,
        default_cfg=1.0,
    ),
    "dev-q3": VariantSpec(
        key="dev-q3",
        label="Dev · UD-Q3_K_XL (12.0 GB · 20 steps · CFG 3.0 + Negative)",
        weight=Weight(
            UNSLOTH_REPO,
            UNSLOTH_REV,
            "ltx-2.5-22b-dev-UD-Q3_K_XL.gguf",
            "3eeda1ee43fb4520b90431e44798d45dd1c593b300499a529961619d794b9370",
            12.00,
        ),
        distilled=False,
        default_steps=20,
        default_cfg=3.0,
    ),
    "dev-q4": VariantSpec(
        key="dev-q4",
        label="Dev · UD-Q4_K_XL (14.0 GB · 20 steps · Max Dev Quality)",
        weight=Weight(
            UNSLOTH_REPO,
            UNSLOTH_REV,
            "ltx-2.5-22b-dev-UD-Q4_K_XL.gguf",
            "3a21f3e8172ac01096e915030139ecbbd1aacc762e232cdb0cd4346c0f7cd9ab",
            14.00,
        ),
        distilled=False,
        default_steps=20,
        default_cfg=3.0,
    ),
}

DEFAULT_VARIANT = "distilled-q3"
VARIANTS: tuple[tuple[str, str], ...] = tuple((spec.label, spec.key) for spec in DIFFUSION_SPECS.values())
PACKAGE = "video:ltx-2.5"
SHARED_SIZE_GB = round(sum(w.size_gb for w in SHARED_WEIGHTS.values()), 2)


def get_spec(variant: str) -> VariantSpec:
    if variant not in DIFFUSION_SPECS:
        raise ValueError(f"Unknown LTX-2.5 variant: {variant}. Choose a listed variant.")
    return DIFFUSION_SPECS[variant]


def parts(variant: str = DEFAULT_VARIANT, *, include_audio: bool = True, include_upscaler: bool = True) -> dict[str, Weight]:
    spec = get_spec(variant)
    out: dict[str, Weight] = {
        "diffusion_model": spec.weight,
        "text_encoder": SHARED_WEIGHTS["text_encoder"],
        "vae": SHARED_WEIGHTS["vae"],
    }
    if include_audio:
        out["audio_vae"] = SHARED_WEIGHTS["audio_vae"]
    if include_upscaler:
        out["upscaler"] = SHARED_WEIGHTS["upscaler"]
    return out


def total_size_gb(variant: str = DEFAULT_VARIANT, *, include_audio: bool = True, include_upscaler: bool = True) -> float:
    return round(sum(w.size_gb for w in parts(variant, include_audio=include_audio, include_upscaler=include_upscaler).values()), 2)


def ready(variant: str = DEFAULT_VARIANT, *, include_audio: bool = True, include_upscaler: bool = True) -> bool:
    if variant not in DIFFUSION_SPECS:
        return False
    return all(
        w.path().is_file() and model_store.known(w.path(), w.sha)
        for w in parts(variant, include_audio=include_audio, include_upscaler=include_upscaler).values()
    )


def any_ready() -> bool:
    return any(ready(key, include_audio=False, include_upscaler=False) for key in DIFFUSION_SPECS)


def preferred(prefs: dict | None = None) -> str:
    """Prefer already-installed weights first; otherwise pick best fit for 11-12 GB."""
    for key in DIFFUSION_SPECS:
        if ready(key, include_audio=False, include_upscaler=False):
            return key
    prefs = settings.load_prefs() if prefs is None else prefs
    card = hardware.select_gpu(hardware.detect_gpus(), settings.generation_gpu_index(prefs))
    if card and card.vram_gb >= 15.5:
        return "distilled-q4"
    return DEFAULT_VARIANT


def verified(
    variant: str = DEFAULT_VARIANT,
    *,
    include_audio: bool = True,
    include_upscaler: bool = True,
    download: bool = False,
    check=lambda: None,
    log=print,
) -> dict[str, Path]:
    """Verify SHA-256 once per file fingerprint (or download pinned ungated weights)."""
    files: dict[str, Path] = {}
    for role, w in parts(variant, include_audio=include_audio, include_upscaler=include_upscaler).items():
        check()
        path = w.path()
        if not model_store.known(path, w.sha):
            if path.is_file():
                log(f"Checking {w.filename}")
                if model_store.digest(path, check) == w.sha:
                    model_store.remember(path, w.sha)
                    files[role] = path
                    continue
                if not download:
                    raise ValueError(f"Unexpected SHA-256 for {w.filename}. Repair the LTX-2.5 pack.")
            if download:
                log(f"LTX-2.5 · {role} · {w.filename} ({w.size_gb:.2f} GB)")
                transfers.hf_hub_download(
                    repo_id=w.repo,
                    filename=w.filename,
                    revision=w.revision,
                    local_dir=str(settings.model_repo_dir(w.repo)),
                )
            if not path.is_file():
                raise ValueError(f"{w.filename} is missing. Install the LTX-2.5 pack first.")
            if not model_store.known(path, w.sha):
                log(f"Checking {w.filename}")
                if model_store.digest(path, check) != w.sha:
                    raise ValueError(f"Unexpected SHA-256 for {w.filename}. Repair the LTX-2.5 pack.")
                model_store.remember(path, w.sha)
        files[role] = path
    return files
