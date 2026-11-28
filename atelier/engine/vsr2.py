"""Cancellable Kandinsky 6.0 VSR 2.0 video & image super-resolution engine."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

from .. import addons, vsr2 as artifacts, settings
from . import sdcpp, seedvr2, video
from .local_jobs import LocalJob

JOB = LocalJob()
IMAGES = seedvr2.IMAGES
VIDEOS = seedvr2.VIDEOS
MAX_OUTPUT_PIXELS = 70_000_000
VALID_DTYPES = ("auto", "bf16", "fp16")
VALID_MEMORY_MODES = ("auto", "sequential", "model", "gpu")


def validate_controls(scale, steps, noise_scale, overlap, dtype, memory_mode):
    try:
        sc = float(scale)
    except (TypeError, ValueError) as exc:
        raise ValueError("Choose ×2, ×2.25 or ×4 upscale factor.") from exc
    if not any(abs(sc - valid) < 1e-6 for valid in artifacts.VALID_SCALES):
        raise ValueError("Choose ×2, ×2.25 or ×4 upscale factor.")
    if type(steps) is not int or not 1 <= steps <= 8:
        raise ValueError("Steps must be an integer between 1 and 8 (2 recommended).")
    if not isinstance(noise_scale, (int, float)) or isinstance(noise_scale, bool) or not 0.1 <= float(noise_scale) <= 1.0:
        raise ValueError("Noise scale must be between 0.1 and 1.0 (0.7 recommended).")
    if not isinstance(overlap, (int, float)) or isinstance(overlap, bool) or not 0.0 <= float(overlap) <= 0.5:
        raise ValueError("Tile overlap must be between 0.0 and 0.5.")
    if dtype not in VALID_DTYPES:
        raise ValueError("Choose a listed precision (auto, bf16 or fp16).")
    if memory_mode not in VALID_MEMORY_MODES:
        raise ValueError("Choose a listed memory mode (auto, sequential, model or gpu).")


def target_size(size: tuple[int, int], scale: float) -> tuple[int, int]:
    width = int(round(int(size[0]) * float(scale)))
    height = int(round(int(size[1]) * float(scale)))
    if width < 16 or height < 16:
        raise ValueError("Kandinsky VSR 2.0 output must be at least 16 pixels on each side.")
    if width * height > MAX_OUTPUT_PIXELS:
        raise ValueError("Output exceeds 70 megapixels. Use ×2 or ×2.25.")
    return width, height


def source_dimensions(path: Path, log=print) -> tuple[int, int]:
    suffix = path.suffix.lower()
    if suffix in IMAGES:
        with Image.open(path) as image:
            w, h = image.size
            if image.getexif().get(274) in (5, 6, 7, 8):
                w, h = h, w
            return w, h
    if suffix in VIDEOS:
        return seedvr2.source_size(path, log)
    raise ValueError("Import a video (MP4/MOV/WEBM) or image (PNG/JPG/WEBP) first.")


def upscale(
    source,
    scale: float = artifacts.DEFAULT_SCALE,
    steps: int = artifacts.DEFAULT_STEPS,
    *,
    noise_scale: float = 0.7,
    overlap: float = 0.2,
    seed: int = 42,
    dtype: str = "auto",
    memory_mode: str = "auto",
    log=print,
) -> Path:
    validate_controls(scale, steps, noise_scale, overlap, dtype, memory_mode)
    path = Path(source or "")
    suffix = path.suffix.lower()
    is_video = suffix in VIDEOS
    if not path.is_file() or suffix not in (IMAGES | VIDEOS):
        raise ValueError("Import a video (MP4/MOV/WEBM) or image (PNG/JPG/WEBP) first.")
    src_w, src_h = source_dimensions(path, log)
    expected = target_size((src_w, src_h), float(scale))
    if not artifacts.ready():
        raise RuntimeError("Install / repair Kandinsky VSR 2.0 from Models or this tab first.")

    ext = "mp4" if is_video else "png"
    output = sdcpp.unique_output("kandinsky-vsr2", ext)
    settings.TMP_DIR.mkdir(parents=True, exist_ok=True)
    env = settings.child_env(settings.generation_gpu_index(settings.load_prefs()))
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

    with JOB.session(), tempfile.TemporaryDirectory(prefix="vsr2-", dir=settings.TMP_DIR) as temporary:
        temp_dir = Path(temporary)
        source_copy = temp_dir / ("input" + suffix)
        result = temp_dir / ("upscaled." + ext)
        JOB.check()
        shutil.copyfile(path, source_copy)
        command = [
            addons.python(artifacts.ADDON),
            "-u",
            settings.ROOT / "scripts/tools/run_vsr2.py",
            "--addon-root",
            addons.root(artifacts.ADDON),
            "--input",
            source_copy,
            "--output",
            result,
            "--scale",
            f"{float(scale):g}",
            "--steps",
            str(int(steps)),
            "--noise-scale",
            f"{float(noise_scale):g}",
            "--overlap",
            f"{float(overlap):g}",
            "--seed",
            str(int(seed)),
            "--dtype",
            dtype,
            "--memory-mode",
            memory_mode,
        ]
        log(
            f"Kandinsky VSR 2.0: {src_w} × {src_h} → {expected[0]} × {expected[1]} "
            f"(×{float(scale):g}, {steps} steps, noise {noise_scale:g}, memory={memory_mode})."
        )
        JOB.run(command, log, env=env)
        JOB.check()
        if not result.is_file() or not result.stat().st_size:
            raise RuntimeError("Kandinsky VSR 2.0 finished without an output file.")
        if not is_video:
            with Image.open(result) as upscaled:
                upscaled.verify()
        else:
            muxed = temp_dir / "upscaled-audio.mp4"
            ffmpeg = video._ffmpeg_exe(log)
            try:
                JOB.run(
                    [
                        ffmpeg, "-y", "-nostdin", "-i", result,
                        "-i", source_copy, "-map", "0:v:0", "-map", "1:a:0?",
                        "-c:v", "copy", "-c:a", "aac", "-shortest",
                        "-movflags", "+faststart", muxed,
                    ],
                    log,
                )
                muxed.replace(result)
            except (RuntimeError, subprocess.CalledProcessError):
                pass
        JOB.check()
        shutil.move(result, output)
    return output
