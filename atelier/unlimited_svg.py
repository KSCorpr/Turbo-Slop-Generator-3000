"""Unlimited-SVG (Baidu ERNIE Multimodal Team) catalog, presets, and pinned weights.

Converts any raster image (CAD drawings, diagrams, charts, logos, flat design,
illustrations, or photos) into structured, multi-layer editable SVG code using
DeepSeek-OCR's DeepEncoder (2048 x 2048 global view -> 1,024 vision tokens) and a
sparse MoE decoder activating only ~0.5B parameters per token (MIT license).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import addons, transfers

REPO = "baidu/Unlimited-SVG"
REVISION = "b639846504cd82058351bd2db65da17c4a848b6c"

# Exact pinned files required for local Transformers inference (~6.68 GB total, MIT license).
FILES: tuple[str, ...] = (
    "config.json",
    "configuration.json",
    "configuration_deepseek_v2.py",
    "conversation.py",
    "deepencoder.py",
    "model-00001-of-000001.safetensors",
    "model.safetensors.index.json",
    "modeling_deepseekv2.py",
    "modeling_unlimitedsvg.py",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)

DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 20000


@dataclass(frozen=True)
class SvgPreset:
    key: str
    label: str
    temperature: float
    max_tokens: int


PRESETS: dict[str, SvgPreset] = {
    "cad": SvgPreset(
        key="cad",
        label="CAD / Diagram / Logo (deterministic · temp 0.0)",
        temperature=0.0,
        max_tokens=20000,
    ),
    "illustration": SvgPreset(
        key="illustration",
        label="Illustration / Flat design (temp 0.2)",
        temperature=0.2,
        max_tokens=24000,
    ),
    "photo": SvgPreset(
        key="photo",
        label="Photo / Natural scene (temp 0.6)",
        temperature=0.6,
        max_tokens=30000,
    ),
}

PRESET_CHOICES: tuple[tuple[str, str], ...] = tuple(
    (p.label, p.key) for p in PRESETS.values()
)


def addon_root() -> Path:
    return addons.root("unlimited-svg")


def model_dir() -> Path:
    return addon_root() / "models" / "Unlimited-SVG"


def models_ready() -> bool:
    root = model_dir()
    return all((root / filename).is_file() for filename in FILES)


def ready() -> bool:
    return addons.ready("unlimited-svg") and models_ready()


def download_models(log=print) -> None:
    target = model_dir()
    target.mkdir(parents=True, exist_ok=True)
    log("Downloading Baidu Unlimited-SVG weights (~6.68 GB · MIT license)…")
    for filename in FILES:
        transfers.hf_hub_download(
            repo_id=REPO,
            filename=filename,
            revision=REVISION,
            local_dir=str(target),
        )
