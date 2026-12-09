"""Cancellable Kandinsky ImageSR 2.0 upscaling in an isolated Python process."""
from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from PIL import Image

from .. import addons, kandinsky_sr as artifacts, settings
from . import sdcpp
from .local_jobs import LocalJob

JOB = LocalJob()
IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
# Allow up to 8K (8192 x 8192 = 67.1 MP), matching the model card's 4K -> 8K benchmark.
MAX_OUTPUT_PIXELS = 70_000_000
VALID_DTYPES = ("auto", "bf16", "fp16")
VALID_MEMORY_MODES = ("auto", "strata", "strata_pure", "sequential", "model", "gpu")


def validate_controls(scale, creativity, overlap, dtype, memory_mode):
    if type(scale) is not int or scale not in (2, 4):
        raise ValueError("Choose ×2 or ×4 upscale factor.")
    if type(creativity) is not int or not 0 <= creativity <= 8:
        raise ValueError("Creativity must be an integer from 0 to 8 (4 is the calibrated default).")
    if not isinstance(overlap, (int, float)) or isinstance(overlap, bool) or not 0.0 <= float(overlap) <= 0.5:
        raise ValueError("Tile overlap must be between 0.0 and 0.5.")
    if dtype not in VALID_DTYPES:
        raise ValueError("Choose a listed precision (auto, bf16 or fp16).")
    if memory_mode not in VALID_MEMORY_MODES:
        raise ValueError("Choose a listed memory mode (auto, strata, strata_pure, sequential, model or gpu).")


def target_size(size: tuple[int, int], scale: int) -> tuple[int, int]:
    width, height = (int(side) * int(scale) for side in size)
    if width < 16 or height < 16:
        raise ValueError("Kandinsky ImageSR 2.0 output must be at least 16 pixels on each side.")
    if width * height > MAX_OUTPUT_PIXELS:
        raise ValueError("Output exceeds 70 megapixels (above 8K). Use ×2 or crop the source first.")
    return width, height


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


def upscale(
    source,
    scale: int = 4,
    creativity: int = artifacts.DEFAULT_CREATIVITY,
    *,
    overlap: float = 0.25,
    dtype: str = "auto",
    memory_mode: str = "auto",
    log=print,
) -> Path:
    validate_controls(scale, creativity, overlap, dtype, memory_mode)
    path = Path(source or "")
    if not path.is_file() or path.suffix.lower() not in IMAGES:
        raise ValueError("Import an image first. Kandinsky ImageSR 2.0 processes still images.")
    width, height = image_dimensions(path)
    expected = target_size((width, height), scale)
    if not artifacts.ready():
        raise RuntimeError("Install / repair Kandinsky ImageSR 2.0 from Models or this tab first.")
    output = sdcpp.unique_output(f"{_safe_prefix(path.stem)}_kandinsky-sr2-x{scale}", "png")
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
            "--dtype",
            dtype,
            "--memory-mode",
            memory_mode,
        ]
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
    folder=None,
    log=print,
) -> tuple[list[Path], Path]:
    """Upscale one or many images, loading Kandinsky ImageSR 2.0 only once for the batch."""
    validate_controls(scale, creativity, overlap, dtype, memory_mode)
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

    if not artifacts.ready():
        raise RuntimeError("Install / repair Kandinsky ImageSR 2.0 from Models or this tab first.")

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
            "--dtype",
            dtype,
            "--memory-mode",
            memory_mode,
        ]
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
            dest = _allocate_output(f"{_safe_prefix(path.stem)}_kandinsky-sr2-x{scale}", "png", used)
            shutil.move(result_tmp, dest)
            outputs.append(dest)

        zip_path = _allocate_output(f"kandinsky-sr2-x{scale}_batch_{len(outputs)}img", "zip", used)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as archive:
            for out_path in outputs:
                archive.write(out_path, arcname=out_path.name)

        log(
            f"Saved {len(outputs)} PNG(s) to {settings.OUTPUT_DIR} and batch archive {zip_path.name}."
        )
    return outputs, zip_path
