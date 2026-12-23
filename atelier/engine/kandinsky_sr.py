"""Cancellable Kandinsky ImageSR 2.0 upscaling (native sd.cpp GGUF Q8_0 + legacy Diffusers)."""
from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

from .. import addons, hardware, kandinsky_sr as artifacts, sage_attention, settings
from . import sdcpp
from .local_jobs import LocalJob

JOB = LocalJob()
IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
# Allow up to 8K (8192 x 8192 = 67.1 MP), matching the model card's 4K -> 8K benchmark
# and staying safely below sd.cpp DGL's 1 GiB float32 RGB accumulator limit (~89.4 MP).
MAX_OUTPUT_PIXELS = 70_000_000
# sd.cpp's DGL executor hard-caps total AST expression visits at 100,000 per --script
# invocation (src/dgl/executor.cpp). One upscale_tile iteration costs ~160 visits
# (~625 tiles ceiling), so chunking multi-image batches at <= 350 tiles/run keeps
# every invocation safely below the limit while preserving single-load speed on
# normal batches and saving completed images progressively.
SDCPP_DGL_MAX_TILES_PER_RUN = 350
# Native Kandinsky ImageSR 2.0 Flash 2B INT8 ConvRot requires sd.cpp PR #2678 (build 1281+).
FLASH_SDCPP_MIN_BUILD = 1281
FLASH_SDCPP_MAX_IMAGES_PER_RUN = 6
VALID_DTYPES = ("auto", "bf16", "fp16")
VALID_MEMORY_MODES = ("auto", "strata", "strata_pure", "sequential", "model", "gpu")
VALID_BACKENDS = ("auto", "sdcpp", "flash-sdcpp", "flash", "diffusers")

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_TILE_RE = re.compile(r"fold upscale_tile:\s*item\s+(\d+)/(\d+)")
_IMG_RE = re.compile(r"map upscale_image:\s*item\s+(\d+)/(\d+)")
_STEP_BAR_RE = re.compile(r"\|[=#>\-\s]+\|\s*\d+/\d+")
_NOISE_SUBSTRS = (
    "compute buffer size:",
    "free compute buffer:",
    "sampling started: method=euler, steps=1",
)


def validate_controls(scale, creativity, overlap, dtype, memory_mode, backend="auto"):
    if type(scale) is not int or scale not in (1, 2, 4):
        raise ValueError("Choose ×1 (enhance), ×2 or ×4 upscale factor.")
    if type(creativity) is not int or not 0 <= creativity <= 8:
        raise ValueError("Creativity must be an integer from 0 to 8 (4 is the calibrated default).")
    if not isinstance(overlap, (int, float)) or isinstance(overlap, bool) or not 0.0 <= float(overlap) <= 0.5:
        raise ValueError("Tile overlap must be between 0.0 and 0.5.")
    if dtype not in VALID_DTYPES:
        raise ValueError("Choose a listed precision (auto, bf16 or fp16).")
    if memory_mode not in VALID_MEMORY_MODES:
        raise ValueError("Choose a listed memory mode (auto, strata, strata_pure, sequential, model or gpu).")
    if backend not in VALID_BACKENDS:
        raise ValueError("Choose a listed engine (auto, sdcpp, flash-sdcpp, flash or diffusers).")


def target_size(size: tuple[int, int], scale: int) -> tuple[int, int]:
    width, height = (int(side) * int(scale) for side in size)
    if width < 16 or height < 16:
        raise ValueError("Kandinsky ImageSR 2.0 output must be at least 16 pixels on each side.")
    if width * height > MAX_OUTPUT_PIXELS:
        raise ValueError("Output exceeds 70 megapixels (above 8K). Use ×2 or crop the source first.")
    return width, height


def estimate_tiles(size: tuple[int, int], scale: int, overlap: float = 0.25) -> tuple[int, int, int]:
    """Return (cols, rows, total_tiles) matching the 1024 px DGL tiling grid."""
    width, height = int(size[0]), int(size[1])
    side = 1024 // int(scale)
    stride = max(1, int(math.floor(side * (1.0 - float(overlap)))))
    padded_w = max(width, side)
    padded_h = max(height, side)
    cols = 1 + (padded_w - side + stride - 1) // stride
    rows = 1 + (padded_h - side + stride - 1) // stride
    return cols, rows, cols * rows


def chunk_sdcpp_specs(
    specs: list[tuple[Path, tuple[int, int], tuple[int, int]]],
    scale: int,
    overlap: float = 0.25,
    max_tiles: int | None = None,
) -> list[list[tuple[Path, tuple[int, int], tuple[int, int]]]]:
    """Pack batch specs into DGL chunks so each sd-cli run stays within max_tiles."""
    limit = max(1, int(SDCPP_DGL_MAX_TILES_PER_RUN if max_tiles is None else max_tiles))
    chunks: list[list[tuple[Path, tuple[int, int], tuple[int, int]]]] = []
    current: list[tuple[Path, tuple[int, int], tuple[int, int]]] = []
    current_tiles = 0
    for spec in specs:
        tiles = estimate_tiles(spec[1], scale, overlap)[2]
        if current and current_tiles + tiles > limit:
            chunks.append(current)
            current = [spec]
            current_tiles = tiles
        else:
            current.append(spec)
            current_tiles += tiles
    if current:
        chunks.append(current)
    return chunks


def _format_eta(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m {rem:02d}s"
    hrs, mins = divmod(mins, 60)
    return f"{hrs}h {mins:02d}m"


def make_sdcpp_progress_logger(
    log,
    *,
    total_images: int = 1,
    image_offset: int = 0,
    clock=time.monotonic,
):
    """Wrap sd-cli verbose output into clean per-tile progress lines with ETA.

    Keeps all errors, warnings, and model loading lines while filtering per-tile
    VRAM workspace allocation spam that otherwise makes multi-tile runs look stuck.
    """
    offset = max(0, int(image_offset))
    total_imgs = max(1, int(total_images))
    state: dict[str, object] = {
        "img_idx": offset + 1,
        "img_total": total_imgs,
        "tile_idx": 0,
        "tile_total": 0,
        "tile_start": None,
        "done_tiles": 0,
        "total_tile_secs": 0.0,
    }

    def _emit(line: str) -> None:
        if not log:
            return
        cleaned = _ANSI_RE.sub("", line).strip()
        if not cleaned:
            return

        m_img = _IMG_RE.search(cleaned)
        if m_img:
            state["img_idx"] = offset + int(m_img.group(1))
            if total_imgs <= 1:
                state["img_total"] = int(m_img.group(2))
            state["tile_idx"] = 0
            state["tile_start"] = None
            log(f"Image {state['img_idx']}/{state['img_total']}…")
            return

        m_tile = _TILE_RE.search(cleaned)
        if m_tile:
            now = clock()
            if state["tile_start"] is not None and int(state["tile_idx"]) > 0:
                elapsed = max(0.0, now - float(state["tile_start"]))
                state["done_tiles"] = int(state["done_tiles"]) + 1
                state["total_tile_secs"] = float(state["total_tile_secs"]) + elapsed
            idx = int(m_tile.group(1))
            total = int(m_tile.group(2))
            state["tile_idx"] = idx
            state["tile_total"] = total
            state["tile_start"] = now
            pct = int(round((idx - 1) * 100 / total)) if total else 0
            prefix = f"Image {state['img_idx']}/{state['img_total']} · " if int(state["img_total"]) > 1 else ""
            done = int(state["done_tiles"])
            if done > 0:
                avg = float(state["total_tile_secs"]) / done
                rem = max(0, total - idx + 1)
                log(f"{prefix}Tile {idx}/{total} ({pct}%) · {avg:.1f}s/tile · ETA ~{_format_eta(avg * rem)}")
            else:
                log(f"{prefix}Tile {idx}/{total} ({pct}%)…")
            return

        # Drop remaining verbose [V] debug lines, 1/1 progress bars, and per-tile timings.
        if (
            cleaned.startswith("[V] ")
            or cleaned.startswith("[D] ")
            or any(tok in cleaned for tok in _NOISE_SUBSTRS)
            or _STEP_BAR_RE.search(cleaned)
        ):
            return
        if cleaned.startswith("[I] ") and (
            "vae_encode completed" in cleaned
            or "sample completed" in cleaned
            or "vae_decode completed" in cleaned
            or "fold upscale_tile:" in cleaned
        ):
            return
        log(cleaned)

    return _emit


def image_dimensions(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        width, height = image.size
        if image.getexif().get(274) in (5, 6, 7, 8):
            width, height = height, width
    return width, height


def _safe_prefix(stem: str) -> str:
    parts = [ch if (ch.isalnum() or ch in "-_") else "_" for ch in (stem or "")]
    cleaned = "".join(parts)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_-") or "image"


def _coerce_path(item) -> Path | None:
    if item is None:
        return None
    if isinstance(item, Path):
        return item
    if isinstance(item, str):
        stripped = item.strip()
        return Path(stripped) if stripped else None
    if isinstance(item, dict) and item.get("name"):
        return Path(str(item["name"]))
    name = getattr(item, "name", None)
    return Path(str(name)) if name else None


def collect_batch_sources(files=None, folder=None) -> list[Path]:
    """Normalize single/multi uploaded files and an optional local folder into unique image paths."""
    raw_items: list = []
    if files is not None:
        if isinstance(files, (str, Path, dict)):
            raw_items = [files]
        else:
            raw_items = list(files)

    paths: list[Path] = []
    seen: set[Path] = set()

    for item in raw_items:
        path = _coerce_path(item)
        if path is None:
            continue
        if not path.is_file() or path.suffix.lower() not in IMAGES:
            raise ValueError(
                f"Unsupported or missing image: {path.name or path}. "
                "Kandinsky ImageSR 2.0 processes still images."
            )
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            paths.append(path)

    folder_text = str(folder).strip().strip('"').strip("'") if folder is not None else ""
    if folder_text:
        folder_path = Path(folder_text).expanduser()
        if not folder_path.is_dir():
            raise ValueError(f"Batch folder not found: {folder_path}")
        folder_images = sorted(
            (p for p in folder_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGES),
            key=lambda p: p.name.casefold(),
        )
        if not folder_images and not paths:
            raise ValueError(f"No supported images found in folder: {folder_path}")
        for img_path in folder_images:
            resolved = img_path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                paths.append(img_path)

    return paths


def _allocate_output(prefix: str, ext: str, used: set[Path]) -> Path:
    candidate = sdcpp.unique_output(prefix, ext)
    if candidate not in used and not candidate.exists():
        used.add(candidate)
        return candidate
    suffix = 2
    while True:
        alt = candidate.with_name(f"{candidate.stem}-{suffix}{candidate.suffix}")
        if alt not in used and not alt.exists():
            used.add(alt)
            return alt
        suffix += 1


def _verify_output(result: Path, expected: tuple[int, int], label: str = "") -> None:
    prefix = f"{label}: " if label else ""
    if not result.is_file():
        raise RuntimeError(f"{prefix}Kandinsky ImageSR 2.0 finished without an image.")
    with Image.open(result) as upscaled:
        upscaled.verify()
    with Image.open(result) as upscaled:
        if upscaled.size != expected:
            raise RuntimeError(
                f"{prefix}Kandinsky ImageSR 2.0 returned unexpected dimensions; no image was exported."
            )


def _sdcpp_supports_dgl(sd_cli: Path | None) -> bool:
    return sd_cli is not None and "--script" in sdcpp.supported_options(sd_cli)


def _sdcpp_supports_flash_native(sd_cli: Path | None) -> bool:
    if not _sdcpp_supports_dgl(sd_cli):
        return False
    build = sdcpp.engine_build_number()
    return build is None or build >= FLASH_SDCPP_MIN_BUILD


def resolve_backend(backend: str, scale: int, sd_cli: Path | None) -> str:
    """Pick native sd.cpp 4B GGUF, native Flash 2B INT8 ConvRot, PyTorch Flash 2B, or legacy Diffusers."""
    has_gguf = artifacts.gguf_ready()
    has_flash_native = artifacts.flash_native_ready()
    has_flash = artifacts.flash_ready()
    has_dgl = _sdcpp_supports_dgl(sd_cli)
    has_flash_dgl = _sdcpp_supports_flash_native(sd_cli)
    has_diffusers = artifacts.ready()

    if backend == "sdcpp":
        if not has_dgl:
            raise sdcpp.EngineError(
                "Native Kandinsky SR 2.0 requires a recent sd.cpp build with DGL (`--script`, PR #2455+). "
                "Run update.bat --engine first."
            )
        if not has_gguf:
            raise RuntimeError(
                "Install Kandinsky ImageSR 2.0 Native sd.cpp GGUF Q8_0 (4.1 GB) from this tab or Models first."
            )
        return "sdcpp"

    if backend == "flash-sdcpp":
        if not has_flash_dgl:
            build = sdcpp.engine_build_number()
            detail = f" (current build: {build})" if build is not None else ""
            raise sdcpp.EngineError(
                f"Native Kandinsky Flash 2B INT8 ConvRot requires sd.cpp build {FLASH_SDCPP_MIN_BUILD}+ "
                f"(PR #2678){detail}. Run update.bat --engine first."
            )
        if not has_flash_native:
            raise RuntimeError(
                "Kandinsky ImageSR 2.0 Flash 2B Native INT8 ConvRot (2.1 GB) is not installed yet. "
                "Click 'Install Native Flash 2B' from this tab or Models first."
            )
        return "flash-sdcpp"

    if backend == "flash":
        if not has_flash:
            raise RuntimeError(
                "Kandinsky ImageSR 2.0 Flash 2B PyTorch GGUF Q8_0 (2.2 GB) is not installed yet. "
                "Click 'Install PyTorch Flash 2B' from this tab or Models first."
            )
        return "flash"

    if backend == "diffusers":
        if scale == 1:
            raise ValueError(
                "Native ×1 enhancement requires Kandinsky ImageSR 2.0 Native sd.cpp GGUF Q8_0 (4.1 GB), "
                "Native Flash 2B INT8 ConvRot (2.1 GB), or PyTorch Flash 2B GGUF Q8_0 (2.2 GB)."
            )
        if not has_diffusers:
            raise RuntimeError(
                "Legacy Diffusers BF16 addon is not installed. Install it from Models (variant: Legacy Diffusers) "
                "or switch Engine to Auto / Native sd.cpp / Flash 2B."
            )
        return "diffusers"

    # Auto: prefer native sd.cpp 4B GGUF Q8_0, then native Flash 2B INT8 ConvRot, then PyTorch Flash 2B, then legacy Diffusers.
    if has_gguf and has_dgl:
        return "sdcpp"
    if has_flash_native and has_flash_dgl:
        return "flash-sdcpp"
    if has_flash:
        return "flash"
    if has_diffusers:
        if scale == 1:
            raise ValueError(
                "Native ×1 enhancement requires Kandinsky ImageSR 2.0 Native sd.cpp GGUF Q8_0 (4.1 GB), "
                "Native Flash 2B INT8 ConvRot (2.1 GB), or PyTorch Flash 2B GGUF Q8_0 (2.2 GB)."
            )
        return "diffusers"
    if has_flash_native and not has_flash_dgl:
        build = sdcpp.engine_build_number()
        detail = f" (current build: {build})" if build is not None else ""
        raise sdcpp.EngineError(
            f"Native Kandinsky Flash 2B weights are installed, but your sd-cli build is below {FLASH_SDCPP_MIN_BUILD} "
            f"(PR #2678){detail}. Run update.bat --engine."
        )
    if has_gguf and not has_dgl:
        raise sdcpp.EngineError(
            "Kandinsky SR 2.0 GGUF Q8_0 weights are installed, but your sd-cli build lacks DGL (`--script`). "
            "Run update.bat --engine."
        )
    raise RuntimeError(
        "Install Kandinsky ImageSR 2.0 Native GGUF Q8_0 (4.1 GB) or Native Flash 2B INT8 ConvRot (2.1 GB) "
        "from this tab or Models first."
    )


def build_sdcpp_dgl_script(
    *,
    dit_path: Path,
    vae_path: Path,
    jobs: list[tuple[Path, Path]],
    scale: int,
    timestep: float,
    overlap: float = 0.25,
    attn_type: str = "flash",
) -> str:
    """Render an sd.cpp DGL script for single or batch Kandinsky ImageSR 2.0 (×1 / ×2 / ×4).

    Based on upstream `dgl-templates/kandinsky_imagesr/upscale.dgl`:
    - Loads the GGUF Q8_0 transformer and FLUX VAE once for the entire batch.
    - Uses exact Hann-window tile blending with calibrated `one_step_t` (creativity 0..8).
    """
    if not jobs:
        raise ValueError("No images queued for Kandinsky ImageSR 2.0.")
    q = lambda value: json.dumps(str(value))
    side = 1024 // int(scale)
    stride = max(1, int(math.floor(side * (1.0 - float(overlap)))))
    eff_attn = attn_type if attn_type in ("flash", "int8", "sage") else "flash"
    job_items = ",\n        ".join(
        f"{{input = {q(src)}, output = {q(dst)}}}" for src, dst in jobs
    )
    enlarge_expr = (
        "tile"
        if int(scale) == 1
        else 'tensor::clamp(tensor::interpolate(tile, [1024, 1024], mode = "bicubic"), 0, 1)'
    )
    return f"""# version: 0.0.0
# Auto-generated Kandinsky ImageSR 2.0 native sd.cpp script (×{int(scale)}, t={timestep:g})

var {{
    dit_path = {q(dit_path)}
    vae_path = {q(vae_path)}
    factor = {int(scale)}
    side = {int(side)}
    stride = {int(stride)}
    timestep = {float(timestep):.10g}
    jobs = [
        {job_items}
    ]
}}

fn double_angle(weight, step) {{
    return tensor::mul(weight, tensor::affine(weight, scale = -4, offset = 4))
}}

fn hann_window() {{
    angle = tensor::mul(tensor::cast(tensor::arange(0, 1024), "f32"), 3.141592653589793 / 32768)
    squared = tensor::mul(angle, angle)
    sine = tensor::mul(angle, tensor::add(1, tensor::mul(squared, tensor::affine(squared, scale = 1 / 120, offset = -1 / 6))))
    return fold([0, 1, 2, 3, 4], tensor::mul(sine, sine), process = double_angle)
}}

fn boundary_window(window, index, count) {{
    left = tensor::full([512], 1 - math::min(1, index))
    right = tensor::full([512], 1 - math::min(1, count - index - 1))
    return tensor::maximum(window, tensor::concat([left, right], axis = 0))
}}

fn pad_indices(length, tile) {{
    padded = length + tile - math::min(length, tile)
    indices = tensor::cast(tensor::arange(0, padded), "f64")
    return tensor::cast(tensor::clamp(indices, 0, length - 1), "i64")
}}

fn upscale_tile(state, index, pixels, geometry, predict, vae, rng, sigmas, window) {{
    cols = geometry.cols
    row = math::floor(index / cols)
    col = index - row * cols
    s = geometry.side
    left = math::min(col * geometry.stride, geometry.max_x)
    top = math::min(row * geometry.stride, geometry.max_y)
    tile = tensor::crop(pixels, axes = [0, 1], start = [left, top], size = [s, s])
    enlarged = {enlarge_expr}
    encoded = vae_encode(vae, enlarged, rng = rng, posterior = "mode")
    # ImageSR uses the FLUX VAE scale without its latent shift.
    latent = tensor::mul(encoded, 0.3611)
    restored = sample(latent, sigmas, predict = predict, method = "euler", rng = rng)
    decoded = vae_decode(vae, tensor::div(restored, 0.3611), dtype = "f32")

    wx = boundary_window(window, col, cols)
    wy = boundary_window(window, row, geometry.rows)
    weight = tensor::mul(wx, tensor::reshape(wy, [1, 1024]))
    x = left * geometry.factor
    y = top * geometry.factor
    pad = [x, geometry.out_w_rem - x, y, geometry.out_h_rem - y]
    return {{
        pixels = tensor::add(state.pixels, tensor::pad(tensor::mul(decoded, weight), pad)),
        weights = tensor::add(state.weights, tensor::pad(weight, pad))
    }}
}}

fn upscale_image(job, predict, vae, rng, sigmas, window, f, tile_side, tile_stride) {{
    input = image::to_f32(image::load(job.input), channels = 3)
    shape = tensor::shape(input)
    padded_x = tensor::index_select(input, axis = 0, indices = pad_indices(shape[0], tile_side))
    pixels = tensor::index_select(padded_x, axis = 1, indices = pad_indices(shape[1], tile_side))
    padded = tensor::shape(pixels)
    width = padded[0]
    height = padded[1]
    cols = 1 + math::ceil_div(width - tile_side, tile_stride)
    rows = 1 + math::ceil_div(height - tile_side, tile_stride)
    out_w = width * f
    out_h = height * f
    geometry = {{cols = cols, rows = rows, side = tile_side, stride = tile_stride, factor = f, max_x = width - tile_side, max_y = height - tile_side, out_w_rem = out_w - 1024, out_h_rem = out_h - 1024}}
    initial = {{pixels = tensor::zeros([out_w, out_h, 3, 1]), weights = tensor::zeros([out_w, out_h])}}
    tiles = tensor::to_list(tensor::arange(0, cols * rows))
    sum = fold(tiles, initial, process = upscale_tile, pixels = pixels, geometry = geometry, predict = predict,
               vae = vae, rng = rng, sigmas = sigmas, window = window)
    cropped = tensor::crop(tensor::div(sum.pixels, sum.weights), axes = [0, 1], start = [0, 0], size = [shape[0] * f, shape[1] * f])
    output = image::to_u8(cropped)
    return image::save(job.output, output)
}}

fn main() {{
    dit = load_dit(dit_path, attn_type = "{eff_attn}")
    vae = load_vae(vae_path, family = "flux")
    predict = predictor(dit, {{}})
    rng = make_rng("cpu", seed = 42)
    sigmas = tensor::vector([timestep, 0.0], dtype = "f32")
    window = hann_window()
    saved = map(jobs, process = upscale_image, predict = predict, vae = vae, rng = rng,
                sigmas = sigmas, window = window, f = factor, tile_side = side, tile_stride = stride)
    return {{outputs = saved}}
}}
"""


def build_sdcpp_flash_dgl_script(
    *,
    dit_path: Path,
    vae_path: Path,
    jobs: list[tuple[Path, Path]],
    scale: int,
    timestep: float,
    overlap: float = 0.25,
    attn_type: str = "flash",
) -> str:
    """Render an sd.cpp DGL script for Kandinsky ImageSR 2.0 Flash 2B INT8 ConvRot (PR #2678).

    Based on upstream `dgl-templates/kandinsky_imagesr/flash-upscale.dgl`:
    - Loads the INT8 ConvRot Flash 2B DiT and shared FLUX VAE once per chunk.
    - Tiles ONLY the VAE encode/decode (1024×1024); all 31×31 Flash neighborhood attention
      windows share a single latent grid padded to multiple of 16 and >= 496 px.
    - Applies multi-scale wavelet low-frequency color lock against the bicubic reference.
    """
    if not jobs:
        raise ValueError("No images queued for Kandinsky ImageSR 2.0 Flash.")
    q = lambda value: json.dumps(str(value))
    eff_attn = attn_type if attn_type in ("flash", "int8", "sage") else "flash"
    job_items = ",\n        ".join(
        f"{{input = {q(src)}, output = {q(dst)}}}" for src, dst in jobs
    )
    enlarge_expr = (
        "input"
        if int(scale) == 1
        else 'tensor::clamp(tensor::interpolate(input, [width, height], mode = "bicubic"), 0, 1)'
    )
    return f"""# version: 0.0.0
# Auto-generated Kandinsky ImageSR 2.0 Flash 2B native sd.cpp script (×{int(scale)}, t={timestep:g})

var {{
    dit_path = {q(dit_path)}
    vae_path = {q(vae_path)}
    factor = {int(scale)}
    timestep = {float(timestep):.10g}
    vae_overlap = {float(overlap):g}
    jobs = [
        {job_items}
    ]
}}

fn edge_indices(start, count, length) {{
    indices = tensor::cast(tensor::arange(start, start + count), "f64")
    return tensor::cast(tensor::clamp(indices, 0, length - 1), "i64")
}}

fn pad_indices(length) {{
    # A 31-token neighborhood spans 496 pixels on the 16-pixel patch grid.
    aligned = math::ceil_div(length, 16) * 16
    return edge_indices(0, aligned + 496 - math::min(aligned, 496), length)
}}

fn blur_axis(pixels, axis, radius) {{
    length = tensor::shape(pixels)[axis]
    left = tensor::index_select(pixels, axis, edge_indices(-radius, length, length))
    right = tensor::index_select(pixels, axis, edge_indices(radius, length, length))
    return tensor::add(tensor::mul(pixels, 0.5), tensor::mul(tensor::add(left, right), 0.25))
}}

fn lowpass(delta, radius) {{
    return blur_axis(blur_axis(delta, 0, radius), 1, radius)
}}

fn upscale_image(job, predict, vae, rng, sigmas, tiles, f) {{
    input = image::to_f32(image::load(job.input), channels = 3)
    shape = tensor::shape(input)
    width = shape[0] * f
    height = shape[1] * f
    ref = {enlarge_expr}
    padded_x = tensor::index_select(ref, axis = 0, indices = pad_indices(width))
    padded = tensor::index_select(padded_x, axis = 1, indices = pad_indices(height))

    # Only the VAE is tiled. All Flash attention windows share one latent.
    encoded = vae_encode(vae, padded, rng = rng, posterior = "mode", tiling = tiles)
    latent = tensor::mul(encoded, 0.3611)
    restored = sample(latent, sigmas, predict = predict, method = "euler", rng = rng)
    decoded = vae_decode(vae, tensor::div(restored, 0.3611), dtype = "f32", tiling = tiles)
    cropped = tensor::crop(decoded, axes = [0, 1], start = [0, 0], size = [width, height])

    delta = tensor::add(ref, tensor::mul(cropped, -1.0))
    correction = fold([1, 2, 4, 8, 16], delta, process = lowpass)
    output = image::to_u8(tensor::clamp(tensor::add(cropped, correction), 0, 1))
    return image::save(job.output, output)
}}

fn main() {{
    dit = load_dit(dit_path, attn_type = "{eff_attn}")
    vae = load_vae(vae_path, family = "flux")
    predict = predictor(dit, {{}})
    tiles = tiling(tile_size_w = 1024, tile_size_h = 1024, target_overlap = vae_overlap)
    rng = make_rng("cpu", seed = 42)
    sigmas = tensor::vector([timestep, 0.0], dtype = "f32")
    saved = map(jobs, process = upscale_image, predict = predict, vae = vae, rng = rng,
                sigmas = sigmas, tiles = tiles, f = factor)
    return {{outputs = saved}}
}}
"""


def _prepare_rgb_and_alpha(source: Path, dest_rgb: Path) -> Image.Image | None:
    """Normalize EXIF orientation and split alpha so native sd.cpp handles RGB cleanly."""
    with Image.open(source) as raw:
        raw = ImageOps.exif_transpose(raw)
        has_alpha = raw.mode in ("RGBA", "LA") or (raw.mode == "P" and "transparency" in raw.info)
        if has_alpha:
            rgba = raw.convert("RGBA")
            alpha = rgba.getchannel("A")
            rgba.convert("RGB").save(dest_rgb, format="PNG")
            return alpha
        raw.convert("RGB").save(dest_rgb, format="PNG")
        return None


def _reattach_alpha(result_png: Path, alpha: Image.Image | None, expected: tuple[int, int]) -> None:
    if alpha is None:
        return
    with Image.open(result_png) as rgb:
        out = rgb.convert("RGBA")
        out.putalpha(alpha.resize(expected, Image.Resampling.LANCZOS))
        out.save(result_png, format="PNG")


def _run_sdcpp_jobs(
    specs: list[tuple[Path, tuple[int, int], tuple[int, int]]],
    scale: int,
    creativity: int,
    overlap: float,
    sd_cli: Path,
    log,
) -> tuple[list[Path], Path]:
    prefs = settings.load_prefs()
    gpu_index = settings.generation_gpu_index(prefs)
    sel_gpu = hardware.select_gpu(hardware.detect_gpus(), gpu_index)
    known = sdcpp.supported_options(sd_cli)
    use_auto_fit = "--auto-fit" in known
    cap = prefs.get("max_vram") if prefs.get("system_mode") == "manual" else None
    max_vram = sdcpp.max_vram_arg(cap or "auto", spare_gib=1.0) if "--max-vram" in known else ""
    max_ram = sdcpp.max_ram_arg(prefs.get("max_ram") or "") if "--max-ram" in known else ""
    segmented_compute = sdcpp.segmented_compute_arg(prefs.get("segmented_compute") or "")
    attn_type = (
        "int8"
        if sage_attention.int8_requested(sd_cli, gpu_index, prefs, log)
        else "flash"
    )
    timestep = artifacts.CREATIVITY_TIMESTEPS[scale][creativity]
    dit_path = artifacts.gguf_dit_path()
    vae_path = artifacts.gguf_vae_path()

    chunks = chunk_sdcpp_specs(specs, scale, overlap)
    gpu_label = f"{sel_gpu.name} ({sel_gpu.vram_gb:.0f} GB)" if sel_gpu else "CPU"
    if len(specs) == 1:
        _path, (w, h), (tw, th) = specs[0]
        cols, rows, total_tiles = estimate_tiles((w, h), scale, overlap)
        tile_word = "tile" if total_tiles == 1 else "tiles"
        log(
            f"Kandinsky ImageSR 2.0 [native sd.cpp GGUF Q8_0 · {gpu_label}]: "
            f"{w} × {h} → {tw} × {th} (×{scale}, {total_tiles} {tile_word} [{cols}×{rows}], "
            f"creativity {creativity}/8, t={timestep:g}, attn={attn_type})."
        )
    else:
        total_tiles = sum(estimate_tiles(dims, scale, overlap)[2] for _, dims, _ in specs)
        if len(chunks) == 1:
            log(
                f"Kandinsky ImageSR 2.0 batch [native sd.cpp GGUF Q8_0 · {gpu_label}]: "
                f"{len(specs)} images · {total_tiles} tiles total (×{scale}, creativity {creativity}/8, "
                f"t={timestep:g}) — model loads once in VRAM."
            )
        else:
            log(
                f"Kandinsky ImageSR 2.0 batch [native sd.cpp GGUF Q8_0 · {gpu_label}]: "
                f"{len(specs)} images · {total_tiles} tiles total (×{scale}, creativity {creativity}/8, "
                f"t={timestep:g}) — split into {len(chunks)} chunks (≤ {SDCPP_DGL_MAX_TILES_PER_RUN} tiles/run "
                f"for sd.cpp DGL expression limit)."
            )

    settings.TMP_DIR.mkdir(parents=True, exist_ok=True)
    used: set[Path] = set()
    outputs: list[Path] = []
    image_offset = 0

    with JOB.session():
        for chunk_idx, chunk_specs in enumerate(chunks, start=1):
            JOB.check()
            chunk_tiles = sum(estimate_tiles(dims, scale, overlap)[2] for _, dims, _ in chunk_specs)
            if len(chunks) > 1:
                first_img = image_offset + 1
                last_img = image_offset + len(chunk_specs)
                img_range = f"image {first_img}" if first_img == last_img else f"images {first_img}–{last_img}"
                log(f"Chunk {chunk_idx}/{len(chunks)}: {img_range} ({chunk_tiles} tiles)…")

            with tempfile.TemporaryDirectory(prefix="ksr2-sdcpp-", dir=settings.TMP_DIR) as temporary:
                temp_dir = Path(temporary)
                dgl_jobs: list[tuple[Path, Path]] = []
                staged: list[tuple[Path, Path, Image.Image | None, tuple[int, int]]] = []
                for idx, (path, _dims, expected) in enumerate(chunk_specs):
                    JOB.check()
                    rgb_in = temp_dir / f"{idx:04d}_in.png"
                    out_tmp = temp_dir / f"{idx:04d}_out.png"
                    alpha = _prepare_rgb_and_alpha(path, rgb_in)
                    dgl_jobs.append((rgb_in, out_tmp))
                    staged.append((path, out_tmp, alpha, expected))

                script_path = temp_dir / "kandinsky_sr.dgl"
                script_text = build_sdcpp_dgl_script(
                    dit_path=dit_path,
                    vae_path=vae_path,
                    jobs=dgl_jobs,
                    scale=scale,
                    timestep=timestep,
                    overlap=overlap,
                    attn_type=attn_type,
                )
                script_path.write_text(script_text, encoding="utf-8")

                progress_log = make_sdcpp_progress_logger(
                    log, total_images=len(specs), image_offset=image_offset
                )
                cmd = sdcpp.build_dgl_cmd(
                    sd_cli,
                    script_path,
                    auto_fit=use_auto_fit,
                    max_vram=max_vram,
                    max_ram=max_ram,
                    segmented_compute=segmented_compute,
                )
                try:
                    sdcpp.run(cmd, log=progress_log, gpu_index=gpu_index, all_gpus=False)
                except sdcpp.VramError:
                    retry_vram = sdcpp.retry_vram_arg(max_vram) if "--max-vram" in known else ""
                    if retry_vram == max_vram and "--disable-prefetch" not in known:
                        raise
                    log("Kandinsky ImageSR 2.0 ran out of VRAM — retrying once with a tighter VRAM budget.")
                    retry_cmd = sdcpp.build_dgl_cmd(
                        sd_cli,
                        script_path,
                        auto_fit=use_auto_fit,
                        max_vram=retry_vram,
                        max_ram=max_ram,
                        segmented_compute=segmented_compute,
                    )
                    if "--disable-prefetch" in known:
                        retry_cmd.append("--disable-prefetch")
                    sdcpp.run(
                        retry_cmd,
                        log=make_sdcpp_progress_logger(
                            log, total_images=len(specs), image_offset=image_offset
                        ),
                        gpu_index=gpu_index,
                        all_gpus=False,
                    )
                JOB.check()

                for path, out_tmp, alpha, expected in staged:
                    _verify_output(out_tmp, expected, label=path.name if len(specs) > 1 else "")
                    _reattach_alpha(out_tmp, alpha, expected)

                for path, out_tmp, _alpha, _expected in staged:
                    JOB.check()
                    dest = _allocate_output(f"{_safe_prefix(path.stem)}_kandinsky-sr2-x{scale}", "png", used)
                    shutil.move(out_tmp, dest)
                    outputs.append(dest)

            image_offset += len(chunk_specs)

        if len(outputs) == 1:
            return outputs, outputs[0]

        zip_path = _allocate_output(f"kandinsky-sr2-x{scale}_batch_{len(outputs)}img", "zip", used)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as archive:
            for out_path in outputs:
                archive.write(out_path, arcname=out_path.name)
        log(f"Saved {len(outputs)} PNG(s) to {settings.OUTPUT_DIR} and batch archive {zip_path.name}.")
        return outputs, zip_path


def _run_sdcpp_flash_jobs(
    specs: list[tuple[Path, tuple[int, int], tuple[int, int]]],
    scale: int,
    creativity: int,
    overlap: float,
    sd_cli: Path,
    log,
) -> tuple[list[Path], Path]:
    prefs = settings.load_prefs()
    gpu_index = settings.generation_gpu_index(prefs)
    sel_gpu = hardware.select_gpu(hardware.detect_gpus(), gpu_index)
    known = sdcpp.supported_options(sd_cli)
    use_auto_fit = "--auto-fit" in known
    cap = prefs.get("max_vram") if prefs.get("system_mode") == "manual" else None
    max_vram = sdcpp.max_vram_arg(cap or "auto", spare_gib=1.0) if "--max-vram" in known else ""
    max_ram = sdcpp.max_ram_arg(prefs.get("max_ram") or "") if "--max-ram" in known else ""
    segmented_compute = sdcpp.segmented_compute_arg(prefs.get("segmented_compute") or "")
    timestep = artifacts.CREATIVITY_TIMESTEPS[scale][creativity]
    dit_path = artifacts.flash_native_dit_path()
    vae_path = artifacts.gguf_vae_path()

    chunk_size = max(1, int(FLASH_SDCPP_MAX_IMAGES_PER_RUN))
    chunks = [specs[i:i + chunk_size] for i in range(0, len(specs), chunk_size)]
    gpu_label = f"{sel_gpu.name} ({sel_gpu.vram_gb:.0f} GB)" if sel_gpu else "CPU"
    if len(specs) == 1:
        _path, (w, h), (tw, th) = specs[0]
        log(
            f"Kandinsky ImageSR 2.0 Flash 2B [native sd.cpp INT8 ConvRot · {gpu_label}]: "
            f"{w} × {h} → {tw} × {th} (×{scale}, creativity {creativity}/8, t={timestep:g}, "
            f"shared 31×31 latent + tiled VAE + wavelet color lock)."
        )
    else:
        chunk_note = (
            "model loads once in VRAM."
            if len(chunks) == 1
            else f"split into {len(chunks)} chunks (≤ {chunk_size} images/run)."
        )
        log(
            f"Kandinsky ImageSR 2.0 Flash 2B batch [native sd.cpp INT8 ConvRot · {gpu_label}]: "
            f"{len(specs)} images (×{scale}, creativity {creativity}/8, t={timestep:g}) — {chunk_note}"
        )

    settings.TMP_DIR.mkdir(parents=True, exist_ok=True)
    used: set[Path] = set()
    outputs: list[Path] = []
    image_offset = 0

    with JOB.session():
        for chunk_idx, chunk_specs in enumerate(chunks, start=1):
            JOB.check()
            if len(chunks) > 1:
                first_img = image_offset + 1
                last_img = image_offset + len(chunk_specs)
                img_range = f"image {first_img}" if first_img == last_img else f"images {first_img}–{last_img}"
                log(f"Chunk {chunk_idx}/{len(chunks)}: {img_range}…")

            with tempfile.TemporaryDirectory(prefix="ksr2-flash-sdcpp-", dir=settings.TMP_DIR) as temporary:
                temp_dir = Path(temporary)
                dgl_jobs: list[tuple[Path, Path]] = []
                staged: list[tuple[Path, Path, Image.Image | None, tuple[int, int]]] = []
                for idx, (path, _dims, expected) in enumerate(chunk_specs):
                    JOB.check()
                    rgb_in = temp_dir / f"{idx:04d}_in.png"
                    out_tmp = temp_dir / f"{idx:04d}_out.png"
                    alpha = _prepare_rgb_and_alpha(path, rgb_in)
                    dgl_jobs.append((rgb_in, out_tmp))
                    staged.append((path, out_tmp, alpha, expected))

                script_path = temp_dir / "kandinsky_flash.dgl"
                script_text = build_sdcpp_flash_dgl_script(
                    dit_path=dit_path,
                    vae_path=vae_path,
                    jobs=dgl_jobs,
                    scale=scale,
                    timestep=timestep,
                    overlap=overlap,
                    attn_type="flash",
                )
                script_path.write_text(script_text, encoding="utf-8")

                progress_log = make_sdcpp_progress_logger(
                    log, total_images=len(specs), image_offset=image_offset
                )
                cmd = sdcpp.build_dgl_cmd(
                    sd_cli,
                    script_path,
                    auto_fit=use_auto_fit,
                    max_vram=max_vram,
                    max_ram=max_ram,
                    segmented_compute=segmented_compute,
                )
                try:
                    sdcpp.run(cmd, log=progress_log, gpu_index=gpu_index, all_gpus=False)
                except sdcpp.VramError:
                    retry_vram = sdcpp.retry_vram_arg(max_vram) if "--max-vram" in known else ""
                    if retry_vram == max_vram and "--disable-prefetch" not in known:
                        raise
                    log("Kandinsky Flash 2B ran out of VRAM — retrying once with a tighter VRAM budget.")
                    retry_cmd = sdcpp.build_dgl_cmd(
                        sd_cli,
                        script_path,
                        auto_fit=use_auto_fit,
                        max_vram=retry_vram,
                        max_ram=max_ram,
                        segmented_compute=segmented_compute,
                    )
                    if "--disable-prefetch" in known:
                        retry_cmd.append("--disable-prefetch")
                    sdcpp.run(
                        retry_cmd,
                        log=make_sdcpp_progress_logger(
                            log, total_images=len(specs), image_offset=image_offset
                        ),
                        gpu_index=gpu_index,
                        all_gpus=False,
                    )
                JOB.check()

                for path, out_tmp, alpha, expected in staged:
                    _verify_output(out_tmp, expected, label=path.name if len(specs) > 1 else "")
                    _reattach_alpha(out_tmp, alpha, expected)

                for path, out_tmp, _alpha, _expected in staged:
                    JOB.check()
                    dest = _allocate_output(f"{_safe_prefix(path.stem)}_kandinsky-sr2-flash-x{scale}", "png", used)
                    shutil.move(out_tmp, dest)
                    outputs.append(dest)

            image_offset += len(chunk_specs)

        if len(outputs) == 1:
            return outputs, outputs[0]

        zip_path = _allocate_output(f"kandinsky-sr2-flash-x{scale}_batch_{len(outputs)}img", "zip", used)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as archive:
            for out_path in outputs:
                archive.write(out_path, arcname=out_path.name)
        log(f"Saved {len(outputs)} PNG(s) to {settings.OUTPUT_DIR} and batch archive {zip_path.name}.")
        return outputs, zip_path


def _flash_cli_args(use_taef1: bool) -> list[str]:
    args: list[str] = [
        "--flash",
        "--flash-model-dir",
        str(artifacts.flash_model_dir()),
        "--flash-weights",
        str(artifacts.flash_gguf_path()),
    ]
    if use_taef1:
        if not artifacts.taef1_ready():
            raise RuntimeError(
                "TAEF1 fast preview VAE is not installed locally. "
                "Re-run 'Install Flash 2B GGUF Q8_0' or uncheck TAEF1 fast preview."
            )
        args += ["--taef1", "--taef1-dir", str(artifacts.taef1_dir())]
    return args


def upscale(
    source,
    scale: int = 4,
    creativity: int = artifacts.DEFAULT_CREATIVITY,
    *,
    overlap: float = 0.25,
    dtype: str = "auto",
    memory_mode: str = "auto",
    backend: str = "auto",
    use_taef1: bool = False,
    log=print,
) -> Path:
    validate_controls(scale, creativity, overlap, dtype, memory_mode, backend)
    path = Path(source or "")
    if not path.is_file() or path.suffix.lower() not in IMAGES:
        raise ValueError("Import an image first. Kandinsky ImageSR 2.0 processes still images.")
    width, height = image_dimensions(path)
    expected = target_size((width, height), scale)
    sd_cli = settings.find_sd_cli()
    chosen = resolve_backend(backend, scale, sd_cli)

    if chosen == "sdcpp":
        outputs, _ = _run_sdcpp_jobs(
            [(path, (width, height), expected)], scale, creativity, overlap, sd_cli, log
        )
        return outputs[0]

    if chosen == "flash-sdcpp":
        outputs, _ = _run_sdcpp_flash_jobs(
            [(path, (width, height), expected)], scale, creativity, overlap, sd_cli, log
        )
        return outputs[0]

    is_flash = chosen == "flash"
    flash_args = _flash_cli_args(bool(use_taef1)) if is_flash else []
    stem_tag = f"kandinsky-sr2-flash-x{scale}" if is_flash else f"kandinsky-sr2-x{scale}"
    output = sdcpp.unique_output(f"{_safe_prefix(path.stem)}_{stem_tag}", "png")
    settings.TMP_DIR.mkdir(parents=True, exist_ok=True)
    env = settings.child_env(settings.generation_gpu_index(settings.load_prefs()))
    # Inference must run strictly offline using only downloaded files.
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    timestep = artifacts.CREATIVITY_TIMESTEPS[scale][creativity]
    with JOB.session(), tempfile.TemporaryDirectory(prefix="ksr2-", dir=settings.TMP_DIR) as temporary:
        source_copy = Path(temporary) / ("input" + path.suffix.lower())
        result = Path(temporary) / "upscaled.png"
        JOB.check()
        shutil.copyfile(path, source_copy)
        command = [
            addons.python("kandinsky-sr"),
            "-u",
            settings.ROOT / "scripts/tools/run_kandinsky_sr.py",
            "--addon-root",
            addons.root("kandinsky-sr"),
            "--input",
            source_copy,
            "--output",
            result,
            "--upscale",
            str(scale),
            "--creativity",
            str(creativity),
            "--overlap",
            f"{float(overlap):g}",
            *flash_args,
        ]
        if not is_flash:
            command += ["--dtype", dtype, "--memory-mode", memory_mode]
        if is_flash:
            vae_note = "TAEF1 preview" if use_taef1 else "FLUX VAE"
            log(
                f"Kandinsky ImageSR 2.0 Flash 2B: {width} × {height} → {expected[0]} × {expected[1]} "
                f"(×{scale}, creativity {creativity}/8, t={timestep:g}, {vae_note})."
            )
        else:
            log(
                f"Kandinsky ImageSR 2.0: {width} × {height} → {expected[0]} × {expected[1]} "
                f"(×{scale}, creativity {creativity}/8, t={timestep:g}, memory={memory_mode})."
            )
        JOB.run(command, log, env=env)
        JOB.check()
        _verify_output(result, expected)
        JOB.check()
        shutil.move(result, output)
    return output


def upscale_batch(
    sources,
    scale: int = 4,
    creativity: int = artifacts.DEFAULT_CREATIVITY,
    *,
    overlap: float = 0.25,
    dtype: str = "auto",
    memory_mode: str = "auto",
    backend: str = "auto",
    use_taef1: bool = False,
    folder=None,
    log=print,
) -> tuple[list[Path], Path]:
    """Upscale one or many images, loading Kandinsky ImageSR 2.0 only once for the batch."""
    validate_controls(scale, creativity, overlap, dtype, memory_mode, backend)
    paths = collect_batch_sources(sources, folder=folder)
    if not paths:
        raise ValueError(
            "Import one or more images (or enter a local folder path) first. "
            "Kandinsky ImageSR 2.0 processes still images."
        )
    if len(paths) == 1:
        out = upscale(
            paths[0],
            scale,
            creativity,
            overlap=overlap,
            dtype=dtype,
            memory_mode=memory_mode,
            backend=backend,
            use_taef1=use_taef1,
            log=log,
        )
        return [out], out

    specs: list[tuple[Path, tuple[int, int], tuple[int, int]]] = []
    for path in paths:
        try:
            dims = image_dimensions(path)
            expected = target_size(dims, scale)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
        specs.append((path, dims, expected))

    sd_cli = settings.find_sd_cli()
    chosen = resolve_backend(backend, scale, sd_cli)
    if chosen == "sdcpp":
        return _run_sdcpp_jobs(specs, scale, creativity, overlap, sd_cli, log)
    if chosen == "flash-sdcpp":
        return _run_sdcpp_flash_jobs(specs, scale, creativity, overlap, sd_cli, log)

    is_flash = chosen == "flash"
    flash_args = _flash_cli_args(bool(use_taef1)) if is_flash else []
    stem_tag = f"kandinsky-sr2-flash-x{scale}" if is_flash else f"kandinsky-sr2-x{scale}"

    settings.TMP_DIR.mkdir(parents=True, exist_ok=True)
    env = settings.child_env(settings.generation_gpu_index(settings.load_prefs()))
    # Inference must run strictly offline using only downloaded files.
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    timestep = artifacts.CREATIVITY_TIMESTEPS[scale][creativity]

    with JOB.session(), tempfile.TemporaryDirectory(prefix="ksr2-batch-", dir=settings.TMP_DIR) as temporary:
        temp_dir = Path(temporary)
        manifest_entries = []
        staged: list[tuple[Path, Path, tuple[int, int]]] = []
        for idx, (path, _dims, expected) in enumerate(specs):
            JOB.check()
            source_copy = temp_dir / f"{idx:04d}_input{path.suffix.lower()}"
            result_tmp = temp_dir / f"{idx:04d}_upscaled.png"
            shutil.copyfile(path, source_copy)
            manifest_entries.append({
                "input": str(source_copy),
                "output": str(result_tmp),
                "name": path.name,
            })
            staged.append((path, result_tmp, expected))

        manifest_path = temp_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest_entries, indent=2), encoding="utf-8")

        command = [
            addons.python("kandinsky-sr"),
            "-u",
            settings.ROOT / "scripts/tools/run_kandinsky_sr.py",
            "--addon-root",
            addons.root("kandinsky-sr"),
            "--batch-manifest",
            manifest_path,
            "--upscale",
            str(scale),
            "--creativity",
            str(creativity),
            "--overlap",
            f"{float(overlap):g}",
            *flash_args,
        ]
        if not is_flash:
            command += ["--dtype", dtype, "--memory-mode", memory_mode]
        if is_flash:
            vae_note = "TAEF1 preview" if use_taef1 else "FLUX VAE"
            log(
                f"Kandinsky ImageSR 2.0 Flash 2B batch: {len(specs)} images "
                f"(×{scale}, creativity {creativity}/8, t={timestep:g}, {vae_note}) — model loads once."
            )
        else:
            log(
                f"Kandinsky ImageSR 2.0 batch: {len(specs)} images "
                f"(×{scale}, creativity {creativity}/8, t={timestep:g}, memory={memory_mode}) — model loads once."
            )
        JOB.run(command, log, env=env)
        JOB.check()

        for path, result_tmp, expected in staged:
            _verify_output(result_tmp, expected, label=path.name)

        used: set[Path] = set()
        outputs: list[Path] = []
        for path, result_tmp, _expected in staged:
            JOB.check()
            dest = _allocate_output(f"{_safe_prefix(path.stem)}_{stem_tag}", "png", used)
            shutil.move(result_tmp, dest)
            outputs.append(dest)

        zip_path = _allocate_output(f"{stem_tag}_batch_{len(outputs)}img", "zip", used)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as archive:
            for out_path in outputs:
                archive.write(out_path, arcname=out_path.name)

        log(
            f"Saved {len(outputs)} PNG(s) to {settings.OUTPUT_DIR} and batch archive {zip_path.name}."
        )
    return outputs, zip_path
