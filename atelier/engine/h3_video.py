"""MiniMax H3 Video & HyperFlow H3 Flash runner using native sd-cli (`--mode vid_gen`).

Keep sd.cpp on the chosen card and budget attention for 11–12 GiB devices,
including the peak size of the second video pass. Large models still need
substantial system RAM. A CUDA memory error allows one smaller allocation
attempt with the same seed, input media, frame count and resolution.
"""
from __future__ import annotations

import json
import random
import tempfile
import time
from pathlib import Path
from typing import Callable

from .. import h3_video as catalog
from .. import hardware, sage_attention, settings
from . import generate as gen_engine
from . import sdcpp, video


FPS = 24

RESOLUTION_PRESETS: tuple[tuple[str, tuple[int, int]], ...] = (
    ("480p Widescreen 16:9 · 864×480 (recommended · 11-12 GB)", (864, 480)),
    ("480p Portrait 9:16 · 480×864 (vertical)", (480, 864)),
    ("Square 1:1 · 640×640", (640, 640)),
    ("Fast Draft 16:9 · 640×384 (fastest)", (640, 384)),
    ("HD 720p 16:9 · 1216×672 (high VRAM / hires target)", (1216, 672)),
)

FRAME_PRESETS: tuple[tuple[str, int], ...] = (
    ("22 frames (~0.9 s · ultra-fast test)", 22),
    ("39 frames (~1.6 s · fast)", 39),
    ("56 frames (~2.3 s · recommended 11-12 GB)", 56),
    ("73 frames (~3.0 s · standard)", 73),
    ("90 frames (~3.8 s · long · use 0.25-0.5 GiB chunk budget)", 90),
    ("107 frames (~4.5 s · very long · use 0.25 GiB chunk budget)", 107),
    ("124 frames (~5.2 s · max · use 0.25 GiB chunk budget)", 124),
)

HYPERFLOW_SIGMAS: dict[int, str] = {
    4: "hyperflow-h3-flash-4",
    6: "hyperflow-h3-flash-6",
    8: "hyperflow-h3-flash-8",
}

# pi-H3 1.5 official schedule: max_raw_t=1.0, final_step_size_scale=0.5 (video shift 12, audio shift 3).
PI_H3_1_5_RAW_SIGMAS: dict[str, tuple[int, tuple[float, ...]]] = {
    "pi-h3-1.5-4step": (4, (1.0, 0.7142857143, 0.4285714286, 0.1428571429, 0.0)),
    "pi-h3-1.5-2step": (2, (1.0, 0.3333333333, 0.0)),
}


def align_dimension(px: int, minimum: int = 320, maximum: int = 1920) -> int:
    """MiniMax H3 Video requires width and height to be multiples of 32."""
    val = max(minimum, min(maximum, int(px)))
    return ((val + 31) // 32) * 32


def align_frames(frames: int) -> int:
    """MiniMax H3 Video aligns frame count upward to the `17k + 5` grid (min 5)."""
    n = max(5, int(frames))
    if n <= 5:
        return 5
    k = (n - 5 + 16) // 17
    return 17 * k + 5


def memory_plan(
    sd_cli: Path | None,
    prefs: dict,
    *,
    attn_chunk_budget: float | None = None,
    width: int = 864, height: int = 480, frames: int = 56,
) -> dict:
    """Build a safe VRAM/RAM placement plan for 11-12 GB GPUs + 64 GB RAM."""
    gpu_index = settings.generation_gpu_index(prefs)
    selected = hardware.select_gpu(hardware.detect_gpus(), gpu_index)
    free = hardware.free_vram_gb(gpu_index) if selected and not selected.is_apple else 0
    # The existing 0.5 GiB preset is the baseline. Use smaller chunks on
    # busy cards and long/HD clips. The dropdown can override this heuristic.
    tight = bool(selected and (selected.vram_gb <= 12 or 0 < free < 10))
    heavy = frames >= 90 or width * height >= 1216 * 672 or 0 < free < 9
    if attn_chunk_budget is None:
        attn_chunk_budget = 0.25 if tight and heavy else 0.5

    known = sdcpp.supported_options(sd_cli) if sd_cli else frozenset()
    use_auto_fit = "--auto-fit" in known
    flags = {
        "diffusion_fa": True,
        "vae_tiling": True,
        "offload_to_cpu": not use_auto_fit,
        "clip_on_cpu": False,
        "vae_on_cpu": False,
        "conv_direct_diffusion": False,
        "conv_direct_vae": False,
    }
    cap = prefs.get("max_vram") if prefs.get("system_mode") == "manual" else None
    spare = 1.5 if tight and heavy else 1.2
    max_vram = sdcpp.max_vram_arg(cap or "auto", spare_gib=spare) if "--max-vram" in known else ""
    max_ram = sdcpp.max_ram_arg(prefs.get("max_ram") or "") if "--max-ram" in known else ""
    stream_layers = (not use_auto_fit) and ("--stream-layers" in known)
    budget_val = max(0.0, float(attn_chunk_budget))
    model_args = [f"minimax_h3_attn_chunk_budget={budget_val:g}"]
    placement = "sd.cpp auto-fit" if use_auto_fit else "RAM offload"
    if stream_layers:
        placement += " + layer streaming"
    if free:
        placement += f" · {free:.1f} GiB free"
    placement += f" · attention chunk {budget_val:g} GiB"
    return {
        "gpu_index": gpu_index,
        "gpu_name": selected.name if selected else "CPU",
        "vram_gb": selected.vram_gb if selected else 0.0,
        "flags": flags,
        "auto_fit": use_auto_fit,
        "max_vram": max_vram,
        "max_ram": max_ram,
        "stream_layers": stream_layers,
        "model_args": model_args,
        "chunk_gib": budget_val,
        "placement": placement,
    }


def _run_video(sd_cli: Path, plan: dict, build: Callable[[dict], list[str]], log,
               *, dgl: bool = False) -> None:
    """Retry a VRAM failure once. Rebuild DGL with the same seed and media."""
    gpu_index = plan["gpu_index"]
    try:
        sdcpp.run(build(plan), log=log, gpu_index=gpu_index, all_gpus=False)
        return
    except sdcpp.VramError:
        known = sdcpp.supported_options(sd_cli)
        retry = dict(plan)
        if dgl or "--model-args" in known:
            chunk = min(plan["chunk_gib"] or 0.125, 0.125)
            retry["model_args"] = [f"minimax_h3_attn_chunk_budget={chunk:g}"]
        if plan["max_vram"].startswith("-"):
            retry["max_vram"] = sdcpp.retry_vram_arg(plan["max_vram"])
        if retry == plan and "--disable-prefetch" not in known:
            raise
    if log:
        log("MiniMax H3 video ran out of VRAM. Retrying once with reduced memory use "
            "and the same seed, frame count and resolution.")
    cmd = build(retry)
    if "--disable-prefetch" in known:
        cmd.append("--disable-prefetch")
    sdcpp.run(cmd, log=log, gpu_index=gpu_index, all_gpus=False)


def _check_engine(
    sd_cli: Path,
    entries: list[catalog.WeightEntry],
    *,
    require_dgl: bool = False,
) -> None:
    required_build = max(e.min_build for e in entries)
    build = gen_engine._engine_build_number()
    if build is not None and build < required_build:
        raise sdcpp.EngineError(
            f"Selected MiniMax H3 Video weights require sd.cpp build {required_build} or newer. "
            "Run update.bat (or ./update.sh on Linux/Mac)."
        )
    known = sdcpp.supported_options(sd_cli)
    if require_dgl:
        if "--script" not in known:
            raise sdcpp.EngineError(
                "pi-H3 1.5 adapters require a newer sd.cpp engine with DGL (`--script`, build 1158+). "
                "Run update.bat (or ./update.sh on Linux/Mac)."
            )
    else:
        for flag in ("--audio-vae", "--video-frames"):
            if flag not in known:
                raise sdcpp.EngineError(
                    f"MiniMax H3 Video requires a newer sd.cpp engine with {flag}. "
                    "Run update.bat (or ./update.sh on Linux/Mac)."
                )


def build_pi_h3_dgl_script(
    *,
    model_path: Path,
    adapter_path: Path,
    text_path: Path,
    vae_path: Path,
    audio_vae_path: Path,
    output_path: Path,
    prompt: str,
    width: int,
    height: int,
    frames: int,
    seed: int,
    raw_sigmas: tuple[float, ...],
    init_image: Path | None = None,
    end_image: Path | None = None,
    model_args: str = "",
    linear_type: str = "",
    sage_attn: bool = False,
    attn_type: str = "",
    temporal_tiling: bool = True,
) -> str:
    """Render an sd.cpp DGL script for pi-H3 1.5 (2-step / 4-step T2VA & FL2VA)."""
    q = lambda value: json.dumps(str(value))
    raw_vec = ", ".join(f"{x:.10g}" for x in raw_sigmas)
    dit_opts = [
        'family = "minimax_h3"',
        'params_backend = "cpu"',
        f"weights_override = {q(adapter_path)}",
        'flash_attn_mode = "on"',
    ]
    if model_args:
        dit_opts.append(f"model_args = {q(model_args)}")
    if linear_type == "dit=i8":
        dit_opts.append('linear_type = "i8"')
    if attn_type in ("sol", "int8"):
        dit_opts.append(f'attn_type = "{attn_type}"')
    elif sage_attn:
        dit_opts.append("sage_attn = true")

    helper_fns = ""
    cond_lines: list[str] = []
    media_exprs: list[str] = []
    ref_latents_exprs: list[str] = []
    key_indices: list[str] = []

    if init_image or end_image:
        helper_fns = """
fn guide_pixels(image, width, height) {
    pixels = image::to_f32(image, channels = 3)
    shape = tensor::shape(pixels)
    crop_width = math::min(shape[0], math::floor(shape[1] * width / height))
    crop_height = math::min(shape[1], math::floor(shape[0] * height / width))
    start = [math::floor((shape[0] - crop_width) / 2), math::floor((shape[1] - crop_height) / 2)]
    cropped = tensor::crop(pixels, axes = [0, 1], start = start, size = [crop_width, crop_height])
    return tensor::unsqueeze(tensor::interpolate(cropped, size = [width, height], axes = [0, 1], mode = "lanczos"), axis = 2)
}

fn h3_reference_noise(latent, seed) {
    noise_rng = make_rng("cpu", seed = seed)
    return tensor::lerp(latent, tensor::randn_like(latent, rng = noise_rng), 0.001)
}
"""
        if init_image:
            cond_lines += [
                f"    first_pixels = guide_pixels(image::load({q(init_image)}), width, height)",
                "    first_latent = h3_reference_noise(vae_to_dit_latents(vae, vae_encode(vae, first_pixels, rng = rng, tiling = vae_tiling)), seed)",
            ]
            media_exprs.append("first_pixels[:, :, 0]")
            ref_latents_exprs.append("first_latent")
            key_indices.append("0")
        if end_image:
            cond_lines += [
                f"    last_pixels = guide_pixels(image::load({q(end_image)}), width, height)",
                "    last_latent = h3_reference_noise(vae_to_dit_latents(vae, vae_encode(vae, last_pixels, rng = rng, tiling = vae_tiling)), seed + 1)",
            ]
            media_exprs.append("last_pixels[:, :, 0]")
            ref_latents_exprs.append("last_latent")
            key_indices.append("frames - 1")

    cond_block = ("\n".join(cond_lines) + "\n") if cond_lines else ""
    media_arg = f", media = [{', '.join(media_exprs)}]" if media_exprs else ""
    pred_refs = (
        f", ref_latents = [{', '.join(ref_latents_exprs)}], keyframe_indices = [{', '.join(key_indices)}]"
        if ref_latents_exprs
        else ""
    )
    temp_flag = "true" if temporal_tiling else "false"

    return f"""# version: 0.0.0
# Auto-generated MiniMax H3 pi-H3 1.5 script (T2VA / FL2VA)

var {{
    model_path = {q(model_path)}
    adapter_path = {q(adapter_path)}
    text_path = {q(text_path)}
    vae_path = {q(vae_path)}
    audio_vae_path = {q(audio_vae_path)}
    output_path = {q(output_path)}
    prompt = {q(prompt)}
    seed = {int(seed)}
    width = {int(width)}
    height = {int(height)}
    frames = {int(frames)}
    fps = {int(FPS)}
}}
{helper_fns}
fn main() {{
    base_model = load_dit(model_path, {", ".join(dit_opts)})
    model = apply_lora(base_model, load_lora(adapter_path), weight = 1.0)
    text = load_text_encoder(text_path, family = "minimax_h3", params_backend = "cpu", flash_attn_mode = "on")
    vae = load_vae(vae_path, family = "minimax_h3", params_backend = "cpu", flash_attn_mode = "on")
    audio_vae = load_audio_vae(audio_vae_path, family = "minimax_h3", params_backend = "cpu")
    vae_tiling = tiling(enabled = true, temporal_tiling = {temp_flag})

    rng = make_rng("cpu", seed = seed)
    video_shape = latent_shape(vae, width = width, height = height, frames = frames)
    audio_shape = audio_latent_shape(audio_vae, frames = frames, fps = fps)
    audio_count = math::product(audio_shape)
    plane_size = video_shape[0] * video_shape[1] * video_shape[2]
    tail_channels = math::ceil_div(audio_count, plane_size)
    tail_shape = [video_shape[0], video_shape[1], video_shape[2], tail_channels, 1]
{cond_block}    condition = encode_prompt(text, prompt, width = width, height = height{media_arg})
    predict = predictor(model, condition, audio_length = audio_shape[0], video_sigma_shift = 12, audio_sigma_shift = 3{pred_refs})
    raw = tensor::vector([{raw_vec}], dtype = "f32")
    sigmas = tensor::div(tensor::mul(raw, 12), tensor::affine(raw, scale = 11, offset = 1))
    video_noise = tensor::randn_like(tensor::zeros(video_shape), rng = rng)
    audio_noise = tensor::randn_like(tensor::zeros([audio_count]), rng = rng)
    audio_carrier = tensor::mul(audio_noise, 4 - 3 * sigmas[0])
    audio_tail = tensor::pad(audio_carrier, [0, plane_size * tail_channels - audio_count])
    start = tensor::concat([video_noise, tensor::reshape(audio_tail, tail_shape)], axis = 3)
    latent = sample(start, sigmas, predict = predict, method = "euler", rng = rng)

    video_latent = latent[:, :, :video_shape[2], :video_shape[3]]
    output_frames = vae_decode(vae, dit_to_vae_latents(vae, video_latent), tiling = vae_tiling)
    tail = latent[:, :, :, video_shape[3]:]
    sound = tensor::reshape(tail, [tensor::numel(tail)])
    sound_latent = tensor::div(tensor::reshape(sound[:audio_count], audio_shape), 4)
    audio = audio_vae_decode(audio_vae, sound_latent)
    video::save(output_path, {{frames = output_frames, fps_num = fps, fps_den = 1}}, audio = audio, trim_audio = true)
    return {{video = {{frames = output_frames, fps_num = fps, fps_den = 1}}, audio = audio}}
}}
"""


def generate_video(
    *,
    prompt: str,
    diffusion_key: str = catalog.DEFAULT_DIFFUSION,
    encoder_key: str = catalog.DEFAULT_ENCODER,
    vae_key: str = catalog.DEFAULT_VAE,
    adapter_key: str = catalog.DEFAULT_ADAPTER,
    width: int = 864,
    height: int = 480,
    video_frames: int = 56,
    steps: int = 6,
    cfg_scale: float = 1.0,
    seed: int = -1,
    init_image: Path | None = None,
    end_image: Path | None = None,
    ref_images: list[Path] | None = None,
    attn_chunk_budget: float | None = None,
    temporal_tiling: bool = True,
    hires_enable: bool = False,
    hires_width: int = 1216,
    hires_height: int = 672,
    hires_steps: int = 4,
    hires_denoise: float = 0.4,
    hires_upscaler: str = catalog.DEFAULT_HIRES_UPSCALER,
    int8_gguf_gemm: bool = True,
    sol_attn: bool = False,
    log: Callable[[str], None] | None = None,
) -> tuple[Path, int]:
    """Generate a MiniMax H3 MP4/AVI video (with stereo audio) via `sd-cli`."""
    clean_prompt = (prompt or "").strip()
    if not clean_prompt:
        raise ValueError("Enter a video prompt first.")

    sd_cli = settings.find_sd_cli()
    if sd_cli is None:
        raise sdcpp.EngineError(
            "The sd-cli binary was not found. Run install.bat or update.bat first."
        )

    diff_entry = catalog.DIFFUSION_VARIANTS.get(diffusion_key)
    enc_entry = catalog.ENCODER_VARIANTS.get(encoder_key)
    vae_entry = catalog.VIDEO_VAE_VARIANTS.get(vae_key)
    if diff_entry is None or enc_entry is None or vae_entry is None:
        raise ValueError("Choose listed MiniMax H3 Video weights.")
    if hires_upscaler not in catalog.HIRES_UPSCALER_VARIANTS:
        raise ValueError(f"Unknown MiniMax H3 hires upscaler: {hires_upscaler}")
    if adapter_key not in catalog.ADAPTER_VARIANTS:
        raise ValueError(f"Unknown MiniMax H3 speed adapter: {adapter_key}")

    adapter_entry = catalog.ADAPTER_VARIANTS[adapter_key]
    use_pi_h3 = adapter_entry is not None
    if use_pi_h3:
        if diff_entry.hyperflow or diff_entry.kind != "fl2va":
            raise ValueError(
                "pi-H3 1.5 adapters require the MiniMax H3 Base FL2VA checkpoint "
                "(Pruned Q4_K_M), not HyperFlow Flash or Ref2VA."
            )

    upscaler_entry = catalog.HIRES_UPSCALER_VARIANTS[hires_upscaler]
    needed_entries = [diff_entry, enc_entry, vae_entry, catalog.AUDIO_VAE]
    if adapter_entry is not None:
        needed_entries.append(adapter_entry)
    if not use_pi_h3 and hires_enable and not (init_image or end_image) and upscaler_entry is not None:
        needed_entries.append(upscaler_entry)
    _check_engine(sd_cli, needed_entries, require_dgl=use_pi_h3)

    files = catalog.resolve_files(diffusion_key, encoder_key, vae_key)
    missing = [role for role, path in files.items() if path is None]
    adapter_path = catalog.resolve_adapter(adapter_key) if adapter_entry is not None else None
    if adapter_entry is not None and adapter_path is None:
        missing.append("adapter")
    if missing:
        raise sdcpp.EngineError(
            f"Missing MiniMax H3 Video weights ({', '.join(missing)}). "
            "Click 'Install / download selected H3 Video pack' first."
        )

    refs = [Path(p) for p in (ref_images or []) if p]
    if diff_entry.kind == "ref2va" and (init_image or end_image):
        raise ValueError(
            "Ref2VA checkpoints use reference images (-r) and cannot be combined with First/Last frame."
        )
    if diff_entry.kind == "fl2va" and refs:
        raise ValueError(
            "FL2VA checkpoints use First/Last frame conditioning. Switch to a Ref2VA checkpoint for reference images."
        )

    w = align_dimension(width)
    h = align_dimension(height)
    frames = align_frames(video_frames)
    try:
        s = int(seed)
    except (TypeError, ValueError):
        s = -1
    if s < 0:
        s = random.randint(0, 2**31 - 1)

    prefs = settings.load_prefs()
    two_pass = hires_enable and not (use_pi_h3 or init_image or end_image)
    plan = memory_plan(
        sd_cli, prefs, attn_chunk_budget=attn_chunk_budget, frames=frames,
        width=max(w, align_dimension(hires_width)) if two_pass else w,
        height=max(h, align_dimension(hires_height)) if two_pass else h,
    )
    sel_gpu = hardware.select_gpu(hardware.detect_gpus(), plan["gpu_index"])

    linear_type = ""
    if int8_gguf_gemm:
        if (sel_gpu is None or sel_gpu.tensor_cores) and sdcpp.gguf_supports_linear_i8(
            files["diffusion"], sd_cli, gen_engine._engine_build_number()
        ):
            linear_type = "dit=i8"

    known_opts = sdcpp.supported_options(sd_cli)
    eff_attn_type = ""
    if sol_attn:
        if sage_attention.sol_available(sd_cli, sel_gpu):
            eff_attn_type = "sol"
        elif log:
            log("Sol-Attn skipped: requires an Ampere+ GPU and a compatible CUDA build.")
    if not eff_attn_type and sage_attention.int8_requested(sd_cli, plan["gpu_index"], prefs, log):
        eff_attn_type = "int8"
    eff_sage_attn = not eff_attn_type and sage_attention.requested(
        sd_cli, plan["gpu_index"], prefs, log)
    mode_tag = (
        "Ref2VA" if refs
        else "FL2VA" if (init_image and end_image)
        else "I2VA" if init_image
        else "T2VA"
    )

    settings.ensure_dirs()

    if use_pi_h3:
        pi_steps, raw_sigmas = PI_H3_1_5_RAW_SIGMAS[adapter_key]
        # Official sd-cli builds do not link FFmpeg; write AVI natively (video + stereo PCM)
        # and transcode locally to browser-playable H.264 + AAC MP4 via imageio-ffmpeg.
        out_path = sdcpp.unique_output("h3-video-pih3", "avi")
        if hires_enable and log:
            log("Note: 2-stage latent hires is skipped when using pi-H3 1.5 adapters.")
        script_args = dict(
            model_path=files["diffusion"],
            adapter_path=adapter_path,
            text_path=files["encoder"],
            vae_path=files["vae"],
            audio_vae_path=files["audio_vae"],
            output_path=out_path,
            prompt=clean_prompt,
            width=w,
            height=h,
            frames=frames,
            seed=s,
            raw_sigmas=raw_sigmas,
            init_image=Path(init_image) if init_image else None,
            end_image=Path(end_image) if end_image else None,
            linear_type=linear_type,
            sage_attn=eff_sage_attn,
            attn_type=eff_attn_type,
            temporal_tiling=bool(temporal_tiling),
        )
        with tempfile.TemporaryDirectory(prefix="pih3-dgl-", dir=str(settings.TMP_DIR)) as tmp:
            script_path = Path(tmp) / "pi_h3_run.dgl"

            def build_dgl(attempt):
                script = build_pi_h3_dgl_script(**script_args, model_args=attempt["model_args"][0])
                script_path.write_text(script, encoding="utf-8")
                return sdcpp.build_dgl_cmd(
                    sd_cli, script_path, auto_fit=attempt["auto_fit"],
                    max_vram=attempt["max_vram"], max_ram=attempt["max_ram"])

            if log:
                log(f"MiniMax H3 Video [{mode_tag}] (pi-H3 1.5 · {pi_steps} steps): {diff_entry.label} + {adapter_entry.label}")
                extra_opt = " · INT8 DiT GEMM (i8)" if linear_type else ""
                attn_opt = f" · attn={eff_attn_type}" if eff_attn_type else ""
                log(f"GPU: {plan['gpu_name']} ({plan['vram_gb']:.0f} GB) · {plan['placement']}{extra_opt}{attn_opt}")
                log(f"Canvas: {w}×{h} · {frames} frames @ {FPS} fps (~{frames / FPS:.1f} s) · Seed: {s}")
            _run_video(sd_cli, plan, build_dgl, log, dgl=True)
        if not out_path.is_file():
            candidates = sorted(out_path.parent.glob(f"{out_path.stem}.*"))
            media = [p for p in candidates if p.suffix.lower() in {".avi", ".mp4", ".webm", ".mov"}]
            if media:
                out_path = media[0]
            else:
                raise sdcpp.EngineError("sd-cli DGL finished without producing a video file.")
        out_path = _finalize_video_output(out_path, log=log)
        _write_sidecar(
            out_path,
            prompt=clean_prompt,
            diffusion=diff_entry.key,
            encoder=enc_entry.key,
            vae=vae_entry.key,
            adapter=adapter_key,
            width=w,
            height=h,
            frames=frames,
            steps=pi_steps,
            sigmas=adapter_key,
            seed=s,
            hires=None,
        )
        return out_path, s

    sigmas = ""
    actual_steps = max(1, int(steps))
    if diff_entry.hyperflow:
        # HyperFlow H3 Flash uses distilled sigma presets for 4, 6, or 8 steps at CFG 1.
        if actual_steps in HYPERFLOW_SIGMAS:
            sigmas = HYPERFLOW_SIGMAS[actual_steps]
        cfg_scale = 1.0

    hires_params = None
    hires_sigmas = ""
    if hires_enable:
        if init_image or end_image:
            if log:
                log("Note: 2-stage latent hires is skipped when First/Last frame conditioning is active (sd.cpp limitation).")
        else:
            hw = align_dimension(max(w, int(hires_width)))
            hh = align_dimension(max(h, int(hires_height)))
            if upscaler_entry is not None:
                upscaler_path = catalog.resolve_hires_upscaler(hires_upscaler)
                if upscaler_path is None:
                    raise sdcpp.EngineError(
                        f"Missing {upscaler_entry.label}. Click 'Install / download selected H3 Video pack' first."
                    )
                if "--hires-upscalers-dir" not in known_opts:
                    raise sdcpp.EngineError(
                        "Learned H3 latent upscaler requires a newer sd.cpp engine with --hires-upscalers-dir. Run update.bat."
                    )
                hires_params = sdcpp.HiresParams(
                    upscaler=upscaler_path.stem,
                    upscalers_dir=upscaler_path.parent,
                    denoise=float(hires_denoise),
                    steps=max(1, int(hires_steps)),
                    target_width=hw,
                    target_height=hh,
                )
            else:
                hires_params = sdcpp.HiresParams(
                    upscaler="Latent (bicubic)",
                    denoise=float(hires_denoise),
                    steps=max(1, int(hires_steps)),
                    target_width=hw,
                    target_height=hh,
                )

    req = sdcpp.VideoRequest(
        diffusion_model=files["diffusion"],
        vae=files["vae"],
        audio_vae=files["audio_vae"],
        text_encoder=files["encoder"],
        prompt=clean_prompt,
        steps=actual_steps,
        cfg_scale=float(cfg_scale),
        sampler="euler",
        sigmas=sigmas,
        width=w,
        height=h,
        video_frames=frames,
        fps=FPS,
        seed=s,
        init_image=Path(init_image) if init_image else None,
        end_image=Path(end_image) if end_image else None,
        ref_image=refs or None,
        extra_flags=["--rng", "cpu"],
        model_args=plan["model_args"],
        temporal_tiling=bool(temporal_tiling),
        hires=hires_params,
        hires_sigmas=hires_sigmas,
        sage_attn=eff_sage_attn,
        attn_type=eff_attn_type,
        flags=plan["flags"],
        gpu_index=plan["gpu_index"],
        auto_fit=plan["auto_fit"],
        max_vram=plan["max_vram"],
        max_ram=plan["max_ram"],
        stream_layers=plan["stream_layers"],
        linear_type=linear_type,
        flash_attn_mode="on",
    )

    # Official sd-cli builds do not link FFmpeg; write AVI natively (video + stereo PCM)
    # and transcode locally to browser-playable H.264 + AAC MP4 via imageio-ffmpeg.
    out_path = sdcpp.unique_output("h3-video", "avi")

    def build_video(attempt):
        req.model_args = attempt["model_args"]
        req.max_vram = attempt["max_vram"]
        return sdcpp.build_vid_gen_cmd(sd_cli, req, out_path)

    if log:
        log(f"MiniMax H3 Video [{mode_tag}]: {diff_entry.label}")
        extra_opt = " · INT8 DiT GEMM (dit=i8)" if linear_type else ""
        log(f"GPU: {plan['gpu_name']} ({plan['vram_gb']:.0f} GB) · {plan['placement']}{extra_opt}")
        log(f"Canvas: {w}×{h} · {frames} frames @ {FPS} fps (~{frames / FPS:.1f} s) · Seed: {s}")
        if hires_params:
            up_label = upscaler_entry.label if upscaler_entry else "Latent (bicubic)"
            log(f"2-stage latent hires ({up_label}): {w}×{h} → {hires_params.target_width}×{hires_params.target_height} ({hires_params.steps} steps)")

    _run_video(sd_cli, plan, build_video, log)

    if not out_path.is_file():
        # sd-cli sometimes writes `<stem>.avi` or `<stem>.mp4` depending on build
        candidates = sorted(out_path.parent.glob(f"{out_path.stem}.*"))
        media = [p for p in candidates if p.suffix.lower() in {".avi", ".mp4", ".webm", ".mov"}]
        if media:
            out_path = media[0]
        else:
            raise sdcpp.EngineError("sd-cli finished without producing a video file.")

    out_path = _finalize_video_output(out_path, log=log)
    _write_sidecar(
        out_path,
        prompt=clean_prompt,
        diffusion=diff_entry.key,
        encoder=enc_entry.key,
        vae=vae_entry.key,
        adapter=adapter_key,
        width=w,
        height=h,
        frames=frames,
        steps=actual_steps,
        sigmas=sigmas,
        seed=s,
        hires=hires_params,
    )
    return out_path, s


def _finalize_video_output(
    raw_path: Path,
    log: Callable[[str], None] | None = None,
) -> Path:
    """Transcode sd-cli's native AVI (video + stereo PCM) to H.264 + AAC MP4.

    Falls back cleanly to the saved AVI if FFmpeg is unavailable offline so the
    completed generation is never lost and can be converted later via Storage & help.
    """
    if raw_path.suffix.lower() != ".avi":
        return raw_path
    if log:
        log("Encoding AVI + stereo audio → MP4 (H.264 + AAC)…")
    try:
        return video.encode_mp4(raw_path, log=log, keep_audio=True)
    except sdcpp.EngineError as exc:
        if log:
            log(f"Note: MP4 conversion unavailable ({exc}); keeping saved AVI {raw_path.name}.")
        return raw_path


def _write_sidecar(
    out_path: Path,
    *,
    prompt: str,
    diffusion: str,
    encoder: str,
    vae: str,
    adapter: str = "none",
    width: int,
    height: int,
    frames: int,
    steps: int,
    sigmas: str,
    seed: int,
    hires: sdcpp.HiresParams | None,
) -> None:
    lines = [
        f"File: {out_path.name}",
        "Model: minimax-h3-video",
        f"Diffusion: {diffusion}",
        f"Text encoder: {encoder}",
        f"Video VAE: {vae}",
    ]
    if adapter and adapter != "none":
        lines.append(f"Adapter: {adapter}")
    lines += [
        f"Prompt: {prompt}",
        f"Size: {width}x{height} · {frames} frames @ {FPS} fps",
        f"Steps: {steps}" + (f" ({sigmas})" if sigmas else ""),
        f"Seed: {seed}",
    ]
    if hires:
        lines.append(f"Hires: {hires.target_width}x{hires.target_height} ({hires.steps} steps, denoise {hires.denoise})")
    lines.append(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    try:
        out_path.with_suffix(".txt").write_text("\n".join(lines), encoding="utf-8")
    except OSError:
        pass
