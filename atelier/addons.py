"""Paths and pinned versions for optional, isolated media tools."""
from __future__ import annotations

import os
from pathlib import Path
from . import settings

SEED_COMMIT = "4490bd1f482e026674543386bb2a4d176da245b9"
SEED_CONVROT_COMMIT = "439e00a44564d6dd402d26c28ae14cc2ec1e4075"
COMFY_CONVROT_COMMIT = "7f7fd918ed0815c5d5ef2ccfe44bfc8e72cfd217"
COMFYUI_BACKEND_COMMIT = "8b0f107157b58f9ec79a19fb3182e78cb30f0a23"
COMFYUI_GGUF_COMMIT = "6ea2651e7df66d7585f6ffee804b20e92fb38b8a"
COMFYUI_PIXELHEAD_COMMIT = "04bba693d528513acc3487250e8302a7819c8021"
KREA2_PIXELHEAD_REPO = "pocis/Krea-2-PixelHead"
KREA2_PIXELHEAD_REVISION = "99f49d61ff239a4bac3d0e682e11532edeca3822"
KREA2_PIXELHEAD_FILE = "krea2_pixel_head_bf16.safetensors"
KREA2_PIXELHEAD_SIZE = 55_188_272
BRUSH_VERSION = "v0.3.0"
ADDON_NAMES = ("seedvr2", "seedvr2-convrot", "vosr", "steppe", "kandinsky-sr", "vsr2", "pbr", "comfyui-backend", "splat", "sam2", "image-splats")
SAM2_REPO = "facebook/sam2.1-hiera-small"
SAM2_REVISION = "ee5bba1d82bb8749febdf90f45e84b687142ba03"
SEED_MODELS = {
    "3b": "seedvr2_ema_3b-Q8_0.gguf",
    "7b": "seedvr2_ema_7b-Q4_K_M.gguf",
}
SEED_CONVROT_MODELS = {
    "3b-w4a8": "seedvr2_3b_convrot_w4a8.safetensors",
    "3b-int8": "seedvr2_3b_convrot_int8.safetensors",
    "7b-w4a8": "seedvr2_7b_convrot_w4a8.safetensors",
    "7b-int8": "seedvr2_7b_convrot_int8.safetensors",
    "7b-sharp-w4a8": "seedvr2_7b_sharp_convrot_w4a8.safetensors",
    "7b-sharp-int8": "seedvr2_7b_sharp_convrot_int8.safetensors",
}


def seed_addon(model: str) -> str:
    if model in SEED_CONVROT_MODELS:
        return "seedvr2-convrot"
    if model in SEED_MODELS:
        return "seedvr2"
    raise ValueError("Choose a listed SeedVR2 model.")


def root(name: str) -> Path:
    if name not in ADDON_NAMES:
        raise ValueError("Unknown add-on")
    return settings.ROOT / "tools_repo" / name


def python(name: str) -> Path:
    return root(name) / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def brush() -> Path | None:
    folder = root("splat") / "brush"
    # The pinned v0.3.0 archive uses an underscore, despite its hyphenated
    # package/archive name. Keep the other spellings for existing installs.
    names = (("brush_app.exe", "brush-app.exe", "brush.exe") if os.name == "nt"
             else ("brush_app", "brush-app", "brush"))
    for name in names:
        found = sorted(p for p in folder.rglob(name) if p.is_file()) if folder.exists() else []
        if found:
            return found[0]
    return None


def ready(name: str) -> bool:
    return (root(name) / "installed.json").is_file() and python(name).is_file()
