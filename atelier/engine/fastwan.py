"""Three-step FastWan 2.2 FullAttn through sd.cpp, with optional frame export."""
from __future__ import annotations

import json
import math
import os
import random
import subprocess
import tempfile
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

from .. import fastwan as catalog, hardware, settings
from ..fileio import atomic_write_text
from . import sdcpp, video


FPS = 16
SIGMAS = "1,0.757,0.522,0"
SIZES = {
    "draft": {"wide": (640, 384), "portrait": (384, 640), "square": (512, 512)},
    "finish": {"wide": (832, 480), "portrait": (480, 832), "square": (640, 640)},
}
MOTION = {
    "prompt": "",
    "static": "Locked camera on a tripod. Subtle movement within the frame, consistent lighting.",
    "push": "A slow smooth camera dolly towards the subject. Natural depth and parallax.",
    "orbit": "The camera moves in a gentle arc around the subject, keeping it centered.",
    "track": "A smooth lateral tracking shot from left to right with foreground parallax.",
    "rise": "The camera cranes upwards to reveal the scene beyond the subject.",
}


def _budget(prefs, index, retry=False):
    """Match the 7 GiB upstream recipe, leaving room for the Windows desktop."""
    free = hardware.free_vram_gb(index)
    budget = min(5.5 if retry else 7, max(1, free - (2 if retry else 1.25))) if free else (5.5 if retry else 7)
    limit = (prefs.get("max_vram") or "").strip() if prefs.get("system_mode") == "manual" else ""
    if limit not in ("", "off", "auto", "0"):
        try:
            cap = float(limit)
        except ValueError:
            return limit
        if not math.isfinite(cap):
            raise ValueError("Invalid manual VRAM limit.")
        if cap > 0:
            budget = min(cap, budget)
        elif cap < 0:
            if not free or free + cap <= 0:
                return limit
            budget = min(budget, free + cap)
    return f"{budget:.2f}".rstrip("0").rstrip(".")


def prepare_frame(source, path, size):
    """Crop around the centre instead of stretching artwork to match a shot."""
    with Image.open(source) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGBA")
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im, mask=im.getchannel("A"))
        ImageOps.fit(bg, size, Image.Resampling.LANCZOS).save(path, "PNG")
    return path


def png_sequence(avi: Path, expected: int, log, check) -> Path:
    """Extract native frames before H.264. Publish only a complete archive."""
    target = avi.with_name(avi.stem + "-frames.zip")
    ffmpeg = video._ffmpeg_exe(log=log)
    with tempfile.TemporaryDirectory(dir=avi.parent, prefix="wan-export-") as folder:
        root = Path(folder)
        cmd = [ffmpeg, "-nostdin", "-v", "error", "-i", str(avi), "-an",
               "-fps_mode", "passthrough", "-start_number", "0", str(root / "frame-%05d.png")]
        check()
        result = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        frames = sorted(root.glob("frame-*.png"))
        if result.returncode or len(frames) != expected:
            raise sdcpp.EngineError(f"PNG export obtained {len(frames)} of {expected} frames. "
                                    f"Source kept at {avi}. {result.stderr[-300:]}")
        archive = root / "frames.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as out:
            for frame in frames:
                check()
                out.write(frame, frame.name)
        os.replace(archive, target)
    return target


def render(prompt, start, aspect, quality, seconds, motion, seed, variant="auto",
           export_png=False, spark_attn=False, *, log=print, check=lambda: None):
    prompt = (prompt or "").strip()
    if not prompt:
        raise ValueError("Describe what should move in the shot.")
    if quality not in SIZES or aspect not in SIZES[quality] or motion not in MOTION:
        raise ValueError("Choose a listed shot format and movement.")
    if seconds not in (2, 3, 5):
        raise ValueError("Choose a 2, 3 or 5 second shot.")
    w, h = SIZES[quality][aspect]
    frames = int(seconds) * FPS + 1
    seed = random.randrange(2**31) if seed is None or seed < 0 else int(seed)
    prompt = " ".join(filter(None, (prompt, MOTION[motion])))
    prefs = settings.load_prefs()
    if variant == "auto":
        variant = catalog.preferred(prefs)
    gpu = settings.generation_gpu_index(prefs)
    cli = settings.find_sd_cli()
    known = sdcpp.supported_options(cli) if cli else frozenset()
    required = {"--t5xxl", "--video-frames", "--sigmas", "--vae-tile-size", "--max-vram", "--fps"}
    if not required.issubset(known):
        raise sdcpp.EngineError("FastWan requires a recent sd.cpp build with video and sigma support. "
                                "Run update.bat --engine, then restart.")
    attn_type = ""
    if spark_attn:
        from .. import sage_attention
        sel_gpu = hardware.select_gpu(hardware.detect_gpus(), gpu)
        if sage_attention.spark_available(cli, sel_gpu):
            attn_type = "spark"
        elif log:
            log("Spark-Attn skipped: requires an Ampere+ GPU (RTX 30xx+) and sd.cpp build 1231+ with --attn-type spark.")
    files = catalog.verified(variant, log=log, check=check)
    settings.ensure_dirs()
    output = sdcpp.unique_output("fastwan", "avi")
    attn_note = " · Spark-Attn" if attn_type == "spark" else ""
    log(f"FastWan 2.2 · {variant.upper()} · {w} × {h} · {frames} frames · {FPS} fps · seed {seed}{attn_note}")
    with tempfile.TemporaryDirectory(dir=settings.TMP_DIR, prefix="fastwan-") as folder:
        init = prepare_frame(start, Path(folder) / "first.png", (w, h)) if start else None
        req = sdcpp.VideoRequest(
            **files, prompt=prompt, init_image=init, width=w, height=h, fps=FPS,
            seed=seed, video_frames=frames, cfg_scale=1.0, steps=3, sampler="lcm",
            sigmas=SIGMAS, gpu_index=gpu, max_vram=_budget(prefs, gpu),
            max_ram=sdcpp.max_ram_arg(prefs.get("max_ram") or ""),
            flash_attn_mode="off,diffusion=on", attn_type=attn_type, temporal_tiling=True,
            flags=dict(diffusion_fa=True, offload_to_cpu=True, vae_tiling=True),
            extra_flags=["--vae-tile-size", "256x256"])
        check()
        try:
            sdcpp.run(sdcpp.build_vid_gen_cmd(cli, req, output), log=log, gpu_index=gpu)
        except sdcpp.VramError:
            check()
            log("VRAM pressure. One retry at the same frame count, resolution and seed.")
            req.max_vram = _budget(prefs, gpu, retry=True)
            req.extra_flags = ["--vae-tile-size", "128x128"]
            if "--disable-prefetch" in known:
                req.extra_flags.append("--disable-prefetch")
            sdcpp.run(sdcpp.build_vid_gen_cmd(cli, req, output), log=log, gpu_index=gpu)
    check()
    if not output.is_file() or not output.stat().st_size:
        raise sdcpp.EngineError("FastWan finished without a video. Check the engine log.")
    metadata = dict(model_id="fastwan-2.2-ti2v-5b", prompt=prompt, seed=seed, width=w, height=h,
                    frames=frames, fps=FPS, sampler="lcm", steps=3, cfg_scale=1, sigmas=SIGMAS,
                    variant=variant, first_frame=Path(start).name if start else None,
                    weights={k: v.name for k, v in files.items()}, max_vram=req.max_vram)
    atomic_write_text(output.with_suffix(".json"), json.dumps(metadata, ensure_ascii=False, indent=2))
    archive = None
    if export_png:
        log(f"Exporting {frames} PNG frames at native resolution.")
        archive = png_sequence(output, frames, log, check)
    check()
    mp4 = video.encode_mp4(output, log=log)
    return mp4, archive, seed
