"""Vintage photograph restoration & colorization powered by Fibo 2.0 Edit Turbo.

Implements the workflows from the Fibo 2 restoration & colorization guide:
- Optional automatic scanner-border trimming (pale/stained or black margins)
  so edge artifacts do not confuse the reference encoder.
- Optimal ~1 MP (<= 1.3 MP) x16 pre-resizing to avoid Fibo's high-res (>1.3 MP)
  degradation while preserving aspect ratio.
- Calibrated presets for 1950s Technicolor 4K film restoration (8 steps, CFG 1.3,
  Euler + negative prompt) and fast 4-step natural restorations (LCM / SGM Uniform).
- Runs transparently on either the active sd.cpp engine or the ComfyUI backend.
"""
from __future__ import annotations

import math
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageOps

from .. import downloader, registry, settings
from . import generate as gen_engine

MODEL_ID = "fibo2-edit-turbo"
MAX_OPTIMAL_PIXELS = 1_250_000
TARGET_OPTIMAL_PIXELS = 1_048_576


@dataclass(frozen=True)
class RestorePreset:
    key: str
    label: str
    steps: int
    cfg_scale: float
    sampler: str
    scheduler: str
    prompt: str
    negative: str
    auto_crop_default: bool = True


PRESETS: dict[str, RestorePreset] = {
    "hitchcock_technicolor": RestorePreset(
        key="hitchcock_technicolor",
        label="🎨 Hitchcock Technicolor 4K (8 steps, CFG 1.3 · Euler)",
        steps=8,
        cfg_scale=1.3,
        sampler="euler",
        scheduler="auto",
        prompt=(
            "Remove all thin hairs, fibers, scratches, dust, and surface stains, "
            "and colorize this black-and-white photograph into a vivid 1950s "
            "Technicolor 4K film restoration with deep cinematic contrast, rich "
            "shadows, warm lifelike skin tones, and deeply saturated colors. "
            "Strictly preserve the exact original framing, camera distance, faces, "
            "clothing, and existing background surfaces completely unaltered."
        ),
        negative=(
            "hallucinated details, altered background, added objects, monochrome, "
            "sepia, gray cast, washed-out, faded colors, crushed blacks, scratches, "
            "hairs, dust, stains, altered faces, distorted features, zoomed out, cropped"
        ),
        auto_crop_default=True,
    ),
    "natural_people": RestorePreset(
        key="natural_people",
        label="🌿 Natural Color · People (4 steps, CFG 1.0 · LCM / SGM Uniform)",
        steps=4,
        cfg_scale=1.0,
        sampler="lcm",
        scheduler="sgm_uniform",
        prompt=(
            "reduce the saturation. Restore and colorize this old photograph as a "
            "clean, sharp colour photo. Remove every scratch, white line, dust "
            "spot, crease and stain, fill in the missing areas, and bring back "
            "the faded detail in the faces. Colour it with natural, true-to-life "
            "colours: warm natural skin tones. Keep the people, their faces, their "
            "expressions, their poses and the framing exactly unchanged"
        ),
        negative="",
        auto_crop_default=True,
    ),
    "natural_scenery": RestorePreset(
        key="natural_scenery",
        label="🏞️ Natural Restore · Scenery / No People (4 steps, CFG 1.0 · LCM / SGM Uniform)",
        steps=4,
        cfg_scale=1.0,
        sampler="lcm",
        scheduler="sgm_uniform",
        prompt=(
            "Restore and colorize this old photograph as a clean, sharp colour "
            "photo. Remove every scratch, white line, dust spot, crease and stain, "
            "and bring back the faded detail. fix the tears and creases in the "
            "image. fill in the missing areas."
        ),
        negative="",
        auto_crop_default=True,
    ),
    "extend_borders": RestorePreset(
        key="extend_borders",
        label="🖼️ Extend Black Borders (4 steps, CFG 1.0 · LCM / SGM Uniform)",
        steps=4,
        cfg_scale=1.0,
        sampler="lcm",
        scheduler="sgm_uniform",
        prompt="replace the black section on the sides with an extension of the content in the image",
        negative="",
        auto_crop_default=False,
    ),
}

RESIZE_MODES: tuple[tuple[str, str], ...] = (
    ("Optimal ~1.0 MP (≤ 1.25 MP, ×16 · sharpest Fibo restoration)", "optimal_1mp"),
    ("High ~1.5 MP (max 1536 px side, ×16 · fine portrait detail)", "balanced_1536"),
    ("Source resolution (aligned ×16)", "native_x16"),
)


def detect_scanner_borders(image: Image.Image, max_frac: float = 0.18) -> tuple[int, int, int, int]:
    """Return a conservative (left, top, right, bottom) crop box trimming uniform bright/dark borders."""
    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    h, w, _ = arr.shape
    if h < 192 or w < 192:
        return (0, 0, w, h)

    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    row_mean = lum.mean(axis=1)
    row_std = lum.std(axis=1)
    col_mean = lum.mean(axis=0)
    col_std = lum.std(axis=0)

    def _is_border(m: float, s: float) -> bool:
        return s <= 12.0 and (m >= 238.0 or m <= 16.0)

    max_y = int(h * max_frac)
    max_x = int(w * max_frac)

    top = 0
    while top < max_y and (h - top) > 128 and _is_border(float(row_mean[top]), float(row_std[top])):
        top += 1
    bottom = h
    while (h - bottom) < max_y and (bottom - top) > 128 and _is_border(float(row_mean[bottom - 1]), float(row_std[bottom - 1])):
        bottom -= 1
    left = 0
    while left < max_x and (w - left) > 128 and _is_border(float(col_mean[left]), float(col_std[left])):
        left += 1
    right = w
    while (w - right) < max_x and (right - left) > 128 and _is_border(float(col_mean[right - 1]), float(col_std[right - 1])):
        right -= 1

    return (left, top, right, bottom)


def target_dimensions(
    width: int,
    height: int,
    resize_mode: str = "optimal_1mp",
) -> tuple[int, int]:
    """Compute Fibo 2 x16-aligned dimensions obeying the chosen megapixel cap."""
    w = max(16, int(width))
    h = max(16, int(height))

    if resize_mode == "optimal_1mp":
        area = w * h
        if area > MAX_OPTIMAL_PIXELS:
            scale = math.sqrt(TARGET_OPTIMAL_PIXELS / area)
            w = max(256, int(round(w * scale)))
            h = max(256, int(round(h * scale)))
    elif resize_mode == "balanced_1536":
        longest = max(w, h)
        if longest > 1536:
            scale = 1536.0 / longest
            w = max(256, int(round(w * scale)))
            h = max(256, int(round(h * scale)))
    elif resize_mode != "native_x16":
        raise ValueError(f"Unknown vintage restore resize mode: {resize_mode}")

    # Fibo 2 requires positive dimensions aligned to 16 px.
    def _align16(val: int) -> int:
        return max(256, ((val + 8) // 16) * 16)

    tw = _align16(w)
    th = _align16(h)
    while resize_mode == "optimal_1mp" and (tw * th) > 1_300_000 and max(tw, th) > 256:
        if tw >= th and tw > 256:
            tw -= 16
        elif th > 256:
            th -= 16
        else:
            break
    return tw, th


def prepare_image(
    image: Image.Image,
    *,
    auto_crop_borders: bool = True,
    resize_mode: str = "optimal_1mp",
) -> tuple[Image.Image, dict]:
    """Normalize orientation, optionally trim scanner borders, and resize cleanly to x16 grid."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    orig_size = rgb.size
    crop_box = (0, 0, rgb.width, rgb.height)
    trimmed = False
    if auto_crop_borders:
        box = detect_scanner_borders(rgb)
        if box != crop_box:
            rgb = rgb.crop(box)
            crop_box = box
            trimmed = True

    tw, th = target_dimensions(rgb.width, rgb.height, resize_mode=resize_mode)
    if rgb.size != (tw, th):
        rgb = rgb.resize((tw, th), Image.Resampling.LANCZOS)

    info = {
        "orig_size": orig_size,
        "cropped": trimmed,
        "cropped_size": (crop_box[2] - crop_box[0], crop_box[3] - crop_box[1]),
        "target_size": (tw, th),
    }
    return rgb, info


def is_ready(prefs: dict | None = None) -> bool:
    prefs = prefs if prefs is not None else settings.load_prefs()
    model = registry.get_base_model(MODEL_ID, prefs)
    return bool(model and registry.model_is_ready(model))


def install_model(diffusion_variant: str | None = None, log=print) -> None:
    prefs = dict(settings.load_prefs())
    if diffusion_variant:
        mf = dict(prefs.get("model_files") or {})
        fibo_files = dict(mf.get(MODEL_ID) or {})
        fibo_files["diffusion"] = diffusion_variant
        mf[MODEL_ID] = fibo_files
        prefs["model_files"] = mf
        settings.save_prefs(prefs)
    model = registry.get_base_model(MODEL_ID, prefs)
    if model is None:
        raise RuntimeError("Fibo 2.0 Edit Turbo configuration is missing from config/models.yaml.")
    for line in downloader.download_model(model, log=log):
        log(line)


def restore(
    image: Image.Image,
    *,
    preset_key: str = "hitchcock_technicolor",
    prompt: str | None = None,
    negative: str | None = None,
    steps: int | None = None,
    cfg_scale: float | None = None,
    sampler: str | None = None,
    scheduler: str | None = None,
    seed: int = -1,
    auto_crop_borders: bool | None = None,
    resize_mode: str = "optimal_1mp",
    diffusion_variant: str | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[list[Path], int, dict]:
    """Run vintage restoration / colorization through Fibo 2.0 Edit Turbo."""
    if not isinstance(image, Image.Image):
        raise ValueError("Upload a photograph or scan first.")
    preset = PRESETS.get(preset_key, PRESETS["hitchcock_technicolor"])
    eff_prompt = (prompt if prompt is not None and prompt.strip() else preset.prompt).strip()
    eff_neg = (negative if negative is not None else preset.negative).strip()
    eff_steps = max(1, int(steps if steps is not None else preset.steps))
    eff_cfg = float(cfg_scale if cfg_scale is not None else preset.cfg_scale)
    eff_sampler = (sampler or preset.sampler).strip()
    eff_sched = (scheduler or preset.scheduler).strip()
    eff_crop = (
        bool(auto_crop_borders)
        if auto_crop_borders is not None
        else preset.auto_crop_default
    )
    if preset.key == "extend_borders":
        eff_crop = False

    try:
        eff_seed = int(seed)
    except (TypeError, ValueError):
        eff_seed = -1
    if eff_seed < 0:
        eff_seed = random.randint(0, 2**31 - 1)

    prepared, info = prepare_image(
        image,
        auto_crop_borders=eff_crop,
        resize_mode=resize_mode,
    )
    tw, th = info["target_size"]
    if log:
        crop_msg = (
            f"trimmed scanner borders → {info['cropped_size'][0]}×{info['cropped_size'][1]} → "
            if info["cropped"] else ""
        )
        log(
            f"Vintage restore ({preset.label}): {info['orig_size'][0]}×{info['orig_size'][1]} "
            f"{crop_msg}{tw}×{th} ({tw * th / 1e6:.2f} MP, steps={eff_steps}, "
            f"CFG={eff_cfg:g}, {eff_sampler}/{eff_sched}, seed={eff_seed})."
        )

    diff_override = None
    if diffusion_variant:
        prefs = dict(settings.load_prefs())
        mf = dict(prefs.get("model_files") or {})
        fibo_files = dict(mf.get(MODEL_ID) or {})
        fibo_files["diffusion"] = diffusion_variant
        mf[MODEL_ID] = fibo_files
        prefs["model_files"] = mf
        model_for_var = registry.get_base_model(MODEL_ID, prefs)
        if model_for_var:
            diff_override = registry.resolve_component_path(
                next(c for c in model_for_var.components if c.role == "diffusion")
            )

    settings.ensure_dirs()
    with tempfile.TemporaryDirectory(prefix="vintage-", dir=settings.TMP_DIR) as tmp:
        ref_path = Path(tmp) / "input.png"
        prepared.save(ref_path, format="PNG")
        outputs = gen_engine.generate(
            model_id=MODEL_ID,
            prompt=eff_prompt,
            negative=eff_neg,
            steps=eff_steps,
            cfg_scale=eff_cfg,
            width=tw,
            height=th,
            seed=eff_seed,
            batch_count=1,
            sampler=eff_sampler,
            schedule=eff_sched,
            flow_shift=0.0,
            ref_image=ref_path,
            diffusion_override=diff_override,
            log=log,
        )
    return outputs, eff_seed, info
