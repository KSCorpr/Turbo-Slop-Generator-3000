"""LTX-2.5 22B Audio+Video engine via native sd.cpp (--mode vid_gen).

Supports:
- Distilled (8 steps + 3-step x2 spatial latent hires, CFG 1.0, official Lightricks sigmas)
- Dev (20-30 steps, CFG 3.0, negative prompt, ltx2 scheduler + optional x2 spatial latent hires)
- Text-to-Video, Image-to-Video (first frame), and First/Last-Frame interpolation
- Synchronized stereo audio generation via ``--audio-vae`` (toggleable)
- Tuned for 11-12 GB VRAM (RTX 2080 Ti / RTX 3060) + 64 GB RAM with auto-fit / OOM retry
"""
from __future__ import annotations

import json
import math
import random
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

from .. import hardware, ltx_video as catalog, sage_attention, settings
from ..fileio import atomic_write_text
from . import sdcpp, video

FPS = 24

# Official Lightricks LTX-2.5 distilled schedules (packages/ltx-pipelines/utils/constants.py)
DISTILLED_SIGMAS = "1.0,0.99375,0.9875,0.98125,0.975,0.909375,0.725,0.421875,0.0"
DISTILLED_HIRES_SIGMAS = "0.909375,0.725,0.421875,0.0"
DEV_HIRES_SIGMAS = "0.85,0.725,0.421875,0.0"

DEFAULT_NEGATIVE = "worst quality, low quality, blurry, distorted, artifacts"

# Multiples of 32 (and 64 for most). Stage-1 sizes double cleanly with x2 latent hires.
RESOLUTIONS: tuple[tuple[str, str], ...] = (
    ("640×384 (16:9 · 1280×768 w/ ×2 Hires · Recommended)", "640x384"),
    ("512×288 (16:9 · 1024×576 w/ ×2 Hires · Fastest)", "512x288"),
    ("768×448 (16:9 · Native medium)", "768x448"),
    ("960×544 (16:9 · Native crisp)", "960x544"),
    ("1280×704 (16:9 · Native 720p · Heavy)", "1280x704"),
    ("384×640 (9:16 · 768×1280 w/ ×2 Hires · Portrait)", "384x640"),
    ("512×512 (1:1 · 1024×1024 w/ ×2 Hires · Square)", "512x512"),
)
VALID_RESOLUTIONS: frozenset[str] = frozenset(v for _, v in RESOLUTIONS)

# Strict LTX-2 8k+1 temporal grid at 24 fps
FRAME_CHOICES: tuple[tuple[str, int], ...] = (
    ("2 s (49 frames)", 49),
    ("4 s (97 frames)", 97),
    ("5 s (121 frames · Default)", 121),
    ("7 s (169 frames)", 169),
    ("10 s (241 frames · Long / Multishot)", 241),
    ("15 s (361 frames · Extended)", 361),
)
VALID_FRAMES: frozenset[int] = frozenset(v for _, v in FRAME_CHOICES)


def align_frames(frames: int) -> int:
    """Snap any frame count to the nearest LTX-2 8k+1 boundary (minimum 9)."""
    n = max(9, int(frames))
    return ((n - 1 + 4) // 8) * 8 + 1


def parse_resolution(resolution: str) -> tuple[int, int]:
    if resolution not in VALID_RESOLUTIONS:
        raise ValueError(f"Choose a listed LTX-2.5 resolution (got {resolution!r}).")
    w_s, h_s = resolution.split("x", 1)
    return int(w_s), int(h_s)


def _vram_budget(prefs: dict, gpu_index: int | None, retry: bool = False) -> str:
    """Leave breathing room for Windows WDDM while maximizing residency on 11-12 GB."""
    free = hardware.free_vram_gb(gpu_index)
    if free:
        reserve = 2.1 if retry else 1.25
        cap = 8.0 if retry else 10.2
        budget = min(cap, max(2.0, free - reserve))
    else:
        budget = 7.5 if retry else 9.5
    limit = (prefs.get("max_vram") or "").strip() if prefs.get("system_mode") == "manual" else ""
    if limit not in ("", "off", "auto", "0"):
        try:
            manual_cap = float(limit)
        except ValueError:
            return limit
        if not math.isfinite(manual_cap):
            raise ValueError("Invalid manual VRAM limit.")
        if manual_cap > 0:
            budget = min(manual_cap, budget)
        elif manual_cap < 0:
            if not free or free + manual_cap <= 0:
                return limit
            budget = min(budget, free + manual_cap)
    return f"{budget:.2f}".rstrip("0").rstrip(".")


def prepare_keyframe(source: str | Path, dest: Path, size: tuple[int, int]) -> Path:
    """Center-crop and Lanczos-fit a keyframe to exact target dimensions without distortion."""
    with Image.open(source) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGBA")
        bg = Image.new("RGB", im.size, "black")
        bg.paste(im, mask=im.getchannel("A"))
        ImageOps.fit(bg, size, Image.Resampling.LANCZOS).save(dest, "PNG")
    return dest


def build_request(
    cli: Path,
    files: dict[str, Path],
    prompt: str,
    *,
    variant: str = catalog.DEFAULT_VARIANT,
    negative: str = "",
    resolution: str = "640x384",
    frames: int = 121,
    steps: int | None = None,
    cfg_scale: float | None = None,
    seed: int = -1,
    first_frame: Path | None = None,
    last_frame: Path | None = None,
    enable_audio: bool = True,
    hires_upscale: bool = True,
    spark_attn: bool = False,
    prefs: dict | None = None,
    gpu_index: int | None = None,
    retry: bool = False,
    log=None,
) -> tuple[sdcpp.VideoRequest, dict]:
    """Construct a validated ``sdcpp.VideoRequest`` and metadata dictionary for LTX-2.5."""
    clean_prompt = (prompt or "").strip()
    if not clean_prompt:
        raise ValueError("Describe the scene, camera movement, and sound/dialogue first.")
    if last_frame and not first_frame:
        raise ValueError("Last-frame conditioning also requires a first frame.")

    spec = catalog.get_spec(variant)
    w, h = parse_resolution(resolution)
    frame_count = align_frames(frames) if frames not in VALID_FRAMES else int(frames)
    resolved_seed = random.randrange(2**31) if seed is None or int(seed) < 0 else int(seed)

    known = sdcpp.supported_options(cli)
    required = {"--video-frames", "--llm", "--vae"}
    if not required.issubset(known):
        raise sdcpp.EngineError(
            "LTX-2.5 requires a recent sd.cpp build with video and --llm support. "
            "Run update.bat --engine, then restart."
        )
    if last_frame and "--end-img" not in known:
        raise sdcpp.EngineError("First/last-frame conditioning requires a newer sd.cpp build (--end-img).")
    if enable_audio and "--audio-vae" not in known:
        raise sdcpp.EngineError("LTX-2.5 synchronized audio requires a newer sd.cpp build (--audio-vae).")

    vae_path = files["vae"]
    if "ltx-2.5-video-vae-conv" not in vae_path.name:
        raise ValueError("LTX-2.5 in sd.cpp requires the convolutional video VAE (ltx-2.5-video-vae-conv).")

    prefs = settings.load_prefs() if prefs is None else prefs
    gpu = settings.generation_gpu_index(prefs) if gpu_index is None else gpu_index
    sel_gpu = hardware.select_gpu(hardware.detect_gpus(), gpu)

    attn_type = ""
    use_sage = False
    if spark_attn:
        if sage_attention.spark_available(cli, sel_gpu):
            attn_type = "spark"
        elif log:
            log("Spark-Attn skipped: requires an Ampere+ GPU (RTX 30xx+) and sd.cpp build 1231+ with --attn-type spark.")
    if not attn_type:
        use_sage = sage_attention.requested(cli, gpu, prefs, log)

    if spec.distilled:
        # Official Lightricks 8-step distilled schedule at CFG 1.0
        eff_steps = 8
        eff_cfg = 1.0
        eff_sigmas = DISTILLED_SIGMAS
        eff_schedule = ""
        eff_negative = ""
    else:
        eff_steps = max(4, int(steps if steps is not None else spec.default_steps))
        eff_cfg = float(cfg_scale if cfg_scale is not None else spec.default_cfg)
        eff_sigmas = ""
        eff_schedule = "ltx2"
        eff_negative = (negative or "").strip()

    hires_params = None
    hires_sigmas = ""
    out_w, out_h = w, h
    if hires_upscale:
        upscaler_path = files.get("upscaler")
        if upscaler_path is None or not upscaler_path.is_file():
            raise sdcpp.EngineError("LTX-2.5 x2 spatial upscaler is missing. Repair/install the LTX-2.5 pack.")
        if "--hires" not in known or "--hires-upscalers-dir" not in known:
            if log:
                log("Note: x2 spatial latent hires skipped (sd.cpp build lacks --hires-upscalers-dir).")
        elif max(w, h) >= 1280:
            if log:
                log("Note: x2 spatial latent hires skipped at 1280×704 base size to avoid 2560×1408 OOM on 11–12 GB.")
        else:
            out_w, out_h = w * 2, h * 2
            hires_params = sdcpp.HiresParams(
                scale=2.0,
                upscaler=upscaler_path.stem,
                upscalers_dir=upscaler_path.parent,
                denoise=0.7,
                steps=3 if spec.distilled else 4,
            )
            hires_sigmas = DISTILLED_HIRES_SIGMAS if spec.distilled else DEV_HIRES_SIGMAS

    use_auto_fit = "--auto-fit" in known
    extra_flags: list[str] = []
    if "--vae-tile-size" in known:
        extra_flags += ["--vae-tile-size", "128x128" if retry else "256x256"]
    if retry and "--disable-prefetch" in known:
        extra_flags.append("--disable-prefetch")

    req = sdcpp.VideoRequest(
        diffusion_model=files["diffusion_model"],
        vae=vae_path,
        audio_vae=files["audio_vae"] if enable_audio else None,
        text_encoder=files["text_encoder"],
        prompt=clean_prompt,
        negative=eff_negative,
        steps=eff_steps,
        cfg_scale=eff_cfg,
        sampler="euler",
        schedule=eff_schedule,
        sigmas=eff_sigmas,
        width=w,
        height=h,
        video_frames=frame_count,
        fps=FPS,
        seed=resolved_seed,
        init_image=first_frame,
        end_image=last_frame,
        extra_flags=extra_flags,
        temporal_tiling=True,
        hires=hires_params,
        hires_sigmas=hires_sigmas,
        sage_attn=use_sage,
        attn_type=attn_type,
        flags=dict(diffusion_fa=True, offload_to_cpu=True, vae_tiling=True),
        gpu_index=gpu,
        auto_fit=use_auto_fit,
        max_vram=_vram_budget(prefs, gpu, retry=retry),
        max_ram=sdcpp.max_ram_arg(prefs.get("max_ram") or ""),
        flash_attn_mode="on",
    )

    meta = {
        "model_id": "ltx-2.5-22b",
        "variant": spec.key,
        "distilled": spec.distilled,
        "prompt": clean_prompt,
        "negative": eff_negative,
        "base_width": w,
        "base_height": h,
        "output_width": out_w,
        "output_height": out_h,
        "frames": frame_count,
        "fps": FPS,
        "steps": eff_steps,
        "cfg_scale": eff_cfg,
        "sigmas": eff_sigmas,
        "hires_upscale": hires_params is not None,
        "hires_sigmas": hires_sigmas,
        "audio": bool(enable_audio),
        "seed": resolved_seed,
        "max_vram": req.max_vram,
        "attn_type": attn_type or ("sage" if use_sage else "flash"),
        "weights": {k: v.name for k, v in files.items()},
    }
    return req, meta


def render(
    prompt: str,
    *,
    variant: str = "auto",
    negative: str = "",
    resolution: str = "640x384",
    frames: int = 121,
    steps: int | None = None,
    cfg_scale: float | None = None,
    seed: int = -1,
    first_frame: str | Path | None = None,
    last_frame: str | Path | None = None,
    enable_audio: bool = True,
    hires_upscale: bool = True,
    spark_attn: bool = False,
    log=print,
    check=lambda: None,
) -> tuple[Path, int]:
    """Generate an LTX-2.5 video (+ optional synchronized audio) and encode to MP4."""
    prefs = settings.load_prefs()
    selected = catalog.preferred(prefs) if variant == "auto" else variant
    cli = settings.find_sd_cli()
    if cli is None:
        raise sdcpp.EngineError("sd-cli binary not found. Install or update sd.cpp from System first.")

    w, h = parse_resolution(resolution)
    need_upscaler = bool(hires_upscale and max(w, h) < 1280)
    files = catalog.verified(
        selected,
        include_audio=bool(enable_audio),
        include_upscaler=need_upscaler,
        download=False,
        check=check,
        log=log,
    )
    settings.ensure_dirs()
    output = sdcpp.unique_output("ltx-2.5", "avi")
    gpu = settings.generation_gpu_index(prefs)

    with tempfile.TemporaryDirectory(dir=settings.TMP_DIR, prefix="ltx25-") as folder:
        tmp = Path(folder)
        kf_size = (w * 2, h * 2) if need_upscaler else (w, h)
        init_path = prepare_keyframe(first_frame, tmp / "first.png", kf_size) if first_frame else None
        end_path = prepare_keyframe(last_frame, tmp / "last.png", kf_size) if last_frame else None

        req, meta = build_request(
            cli,
            files,
            prompt,
            variant=selected,
            negative=negative,
            resolution=resolution,
            frames=frames,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed,
            first_frame=init_path,
            last_frame=end_path,
            enable_audio=enable_audio,
            hires_upscale=hires_upscale,
            spark_attn=spark_attn,
            prefs=prefs,
            gpu_index=gpu,
            retry=False,
            log=log,
        )
        audio_tag = "Audio+Video" if enable_audio else "Silent"
        hires_tag = f" → {meta['output_width']}×{meta['output_height']} (×2 Hires)" if meta["hires_upscale"] else ""
        log(
            f"LTX-2.5 · {selected} · {audio_tag} · {w}×{h}{hires_tag} · "
            f"{meta['frames']} frames @ {FPS} fps · seed {meta['seed']} · max_vram={req.max_vram}G"
        )
        check()
        try:
            sdcpp.run(sdcpp.build_vid_gen_cmd(cli, req, output), log=log, gpu_index=gpu)
        except sdcpp.VramError:
            check()
            log("VRAM pressure detected — retrying once with tighter VRAM budget, 128×128 VAE tiles, and no prefetch.")
            req_retry, meta = build_request(
                cli,
                files,
                prompt,
                variant=selected,
                negative=negative,
                resolution=resolution,
                frames=frames,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=meta["seed"],
                first_frame=init_path,
                last_frame=end_path,
                enable_audio=enable_audio,
                hires_upscale=hires_upscale,
                spark_attn=spark_attn,
                prefs=prefs,
                gpu_index=gpu,
                retry=True,
                log=log,
            )
            sdcpp.run(sdcpp.build_vid_gen_cmd(cli, req_retry, output), log=log, gpu_index=gpu)

    check()
    if not output.is_file() or not output.stat().st_size:
        raise sdcpp.EngineError("LTX-2.5 finished without writing a video file. Check the engine log.")

    if first_frame:
        meta["first_frame"] = Path(first_frame).name
    if last_frame:
        meta["last_frame"] = Path(last_frame).name
    atomic_write_text(output.with_suffix(".json"), json.dumps(meta, ensure_ascii=False, indent=2))
    mp4 = video.encode_mp4(output, log=log, keep_audio=bool(enable_audio))
    return mp4, int(meta["seed"])
