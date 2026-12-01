"""PBR Material Map Generator catalog, material presets, and optional AI weights.

Two complementary engines share one tab (`Tools & 3D → PBR Maps`):
1. Fast analytical engine (0 download, full native 2K/4K/8K resolution, seamless-safe)
2. Optional AI PBR decomposition via public, non-gated Marigold FP16 pipelines:
   - `prs-eth/marigold-iid-appearance-v1-1` (de-lit Albedo, Roughness, Metallic)
   - `prs-eth/marigold-normals-v1-1` (neural surface Normals → Frankot-Chellappa Bump)

Both repositories share the identical SD2 FP16 VAE and CLIP text encoder; downloading
via `atelier.transfers.hf_hub_download` hardlinks the shared blobs automatically
(~4.31 GB total on disk).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import addons, transfers

IID_REPO = "prs-eth/marigold-iid-appearance-v1-1"
IID_REVISION = "e7280a0a0fc5a0df0b36050882b3d8b77da22fd9"

NORMALS_REPO = "prs-eth/marigold-normals-v1-1"
NORMALS_REVISION = "09cfdd258cb281fa006cf1afcd2284376d16687d"

DIFFUSERS_SPEC = "diffusers>=0.32,<0.36"

# Only download FP16 safetensors + lightweight config/tokenizer files (~2.58 GB per repo,
# ~4.31 GB deduplicated across both repos because VAE & text_encoder are identical).
FP16_FILES: tuple[str, ...] = (
    "model_index.json",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
)

DEFAULT_AI_STEPS = 4
DEFAULT_AI_RESOLUTION = 768


@dataclass(frozen=True)
class MaterialPreset:
    key: str
    label: str
    delight_strength: float
    bump_contrast: float
    normal_strength: float
    detail_preserve: float
    roughness_bias: float
    roughness_contrast: float
    metallic_bias: float
    specular_strength: float
    reflection_strength: float
    invert_bump: bool = False
    invert_roughness: bool = False


PRESETS: dict[str, MaterialPreset] = {
    "balanced": MaterialPreset(
        key="balanced",
        label="Auto / Balanced",
        delight_strength=0.45,
        bump_contrast=1.0,
        normal_strength=1.8,
        detail_preserve=0.60,
        roughness_bias=0.65,
        roughness_contrast=1.0,
        metallic_bias=0.10,
        specular_strength=1.0,
        reflection_strength=1.0,
    ),
    "stone": MaterialPreset(
        key="stone",
        label="Stone / Brick / Concrete",
        delight_strength=0.55,
        bump_contrast=1.35,
        normal_strength=2.4,
        detail_preserve=0.70,
        roughness_bias=0.78,
        roughness_contrast=1.15,
        metallic_bias=0.0,
        specular_strength=0.70,
        reflection_strength=0.55,
    ),
    "wood": MaterialPreset(
        key="wood",
        label="Wood / Bark / Organic",
        delight_strength=0.45,
        bump_contrast=1.15,
        normal_strength=2.0,
        detail_preserve=0.65,
        roughness_bias=0.65,
        roughness_contrast=1.10,
        metallic_bias=0.0,
        specular_strength=0.85,
        reflection_strength=0.75,
    ),
    "metal": MaterialPreset(
        key="metal",
        label="Metal / Brushed / Painted",
        delight_strength=0.50,
        bump_contrast=0.95,
        normal_strength=1.5,
        detail_preserve=0.55,
        roughness_bias=0.30,
        roughness_contrast=1.25,
        metallic_bias=0.75,
        specular_strength=1.35,
        reflection_strength=1.40,
    ),
    "fabric": MaterialPreset(
        key="fabric",
        label="Fabric / Leather / Weave",
        delight_strength=0.40,
        bump_contrast=1.10,
        normal_strength=1.6,
        detail_preserve=0.75,
        roughness_bias=0.82,
        roughness_contrast=0.90,
        metallic_bias=0.0,
        specular_strength=0.60,
        reflection_strength=0.45,
    ),
    "glossy": MaterialPreset(
        key="glossy",
        label="Glossy / Ceramic / Plastic",
        delight_strength=0.55,
        bump_contrast=0.75,
        normal_strength=1.1,
        detail_preserve=0.45,
        roughness_bias=0.22,
        roughness_contrast=1.20,
        metallic_bias=0.05,
        specular_strength=1.25,
        reflection_strength=1.35,
    ),
}

PRESET_CHOICES: tuple[tuple[str, str], ...] = tuple(
    (p.label, p.key) for p in PRESETS.values()
)


def addon_root() -> Path:
    return addons.root("pbr")


def models_dir() -> Path:
    return addon_root() / "models"


def iid_dir() -> Path:
    return models_dir() / "marigold-iid-appearance"


def normals_dir() -> Path:
    return models_dir() / "marigold-normals"


def models_ready() -> bool:
    return all(
        (folder / filename).is_file()
        for folder in (iid_dir(), normals_dir())
        for filename in FP16_FILES
    )


def ready() -> bool:
    return addons.ready("pbr") and models_ready()


def download_models(log=print) -> None:
    for label, repo, revision, target in (
        ("Marigold IID Appearance v1-1 (Albedo / Roughness / Metallic)", IID_REPO, IID_REVISION, iid_dir()),
        ("Marigold Normals v1-1 (Surface Normals)", NORMALS_REPO, NORMALS_REVISION, normals_dir()),
    ):
        target.mkdir(parents=True, exist_ok=True)
        log(f"Downloading {label} (FP16 safetensors)…")
        for filename in FP16_FILES:
            transfers.hf_hub_download(
                repo_id=repo,
                filename=filename,
                revision=revision,
                local_dir=str(target),
            )
