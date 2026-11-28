"""Run Kandinsky 6.0 VSR 2.0 offline inside its isolated PyTorch/Diffusers >= 0.42 venv."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from PIL import Image, ImageOps

IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _resolve_dtype(torch, requested: str):
    if requested == "bf16":
        return torch.bfloat16
    if requested == "fp16":
        return torch.float16
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


def _resolve_memory_mode(torch, requested: str) -> str:
    if requested != "auto":
        return requested
    if not torch.cuda.is_available():
        return "gpu"
    total_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if total_gib <= 14.5:
        return "sequential"
    if total_gib < 21.0:
        return "model"
    return "gpu"


def _configure_memory(pipe, torch, mem_mode: str, device: str) -> str:
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    if device != "cuda":
        pipe.to("cpu")
        return "cpu"
    if mem_mode == "sequential":
        pipe.enable_sequential_cpu_offload()
        return "sequential"
    if mem_mode == "model":
        pipe.enable_model_cpu_offload()
        return "model"
    pipe.to("cuda")
    return "gpu"


def _probe(addon_root: Path) -> None:
    import diffusers
    import torch
    from diffusers import Kandinsky6SRPipeline  # noqa: F401

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        major, minor = torch.cuda.get_device_capability(0)
        bf16_native = major >= 8
        print(
            f"Kandinsky VSR 2.0 probe OK: {name} (sm_{major}{minor}, {vram:.1f} GB VRAM, "
            f"native_bf16={bf16_native}, torch={torch.__version__}, diffusers={diffusers.__version__})",
            flush=True,
        )
    else:
        print(
            f"Kandinsky VSR 2.0 probe OK: CPU (torch={torch.__version__}, diffusers={diffusers.__version__})",
            flush=True,
        )


def _pad_to_min_and_snap(
    frames: list[Image.Image],
    *,
    min_w: int,
    min_h: int,
    snap: int = 16,
) -> tuple[list[Image.Image], int, int]:
    orig_w, orig_h = frames[0].size
    target_w = ((max(orig_w, min_w) + snap - 1) // snap) * snap
    target_h = ((max(orig_h, min_h) + snap - 1) // snap) * snap
    if (target_w, target_h) == (orig_w, orig_h):
        return frames, orig_w, orig_h
    import numpy as np

    padded: list[Image.Image] = []
    for im in frames:
        arr = np.asarray(im)
        pad_h = target_h - orig_h
        pad_w = target_w - orig_w
        arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
        padded.append(Image.fromarray(arr))
    return padded, orig_w, orig_h


def _run_chunk(pipe, frames: list[Image.Image], *, scale: float, steps: int, noise_scale: float,
               overlap: float, generator, torch) -> list[Image.Image]:
    if not frames:
        return []
    n = len(frames)
    # Kandinsky6SRPipeline requires num_frames = 1 + 4*k.
    pad_count = (4 - ((n - 1) % 4)) % 4
    seq = list(frames) + [frames[-1]] * pad_count

    tiling_scale = 2 if scale == 2.25 else int(scale)
    pre_upscale = 1.125 if scale == 2.25 else 1.0
    tile_sizes = getattr(pipe, "transformer_tile_sizes", ((512, 512), (512, 768), (768, 512)))
    snap = int(getattr(pipe, "vae_scale_factor_spatial", 16) or 16)
    base_h, base_w = min(tile_sizes, key=lambda hw: abs(hw[1] / hw[0] - seq[0].width / max(seq[0].height, 1)))
    req_w = max(snap, -(-int(base_w // tiling_scale) // int(pre_upscale) if pre_upscale == 1.0 else base_w // tiling_scale))
    req_h = max(snap, -(-int(base_h // tiling_scale) // int(pre_upscale) if pre_upscale == 1.0 else base_h // tiling_scale))
    padded, orig_w, orig_h = _pad_to_min_and_snap(seq, min_w=req_w, min_h=req_h, snap=snap)

    out = pipe(
        video=padded,
        resolution_scale=scale,
        num_inference_steps=steps,
        lq_noise_scale=noise_scale,
        min_overlap=overlap,
        tiles_batch_size=1,
        generator=generator,
        output_type="pil",
    )
    out_frames = list(out.frames[0])[:n]
    exp_w = int(round(orig_w * scale))
    exp_h = int(round(orig_h * scale))
    cropped = [im.crop((0, 0, min(im.width, exp_w), min(im.height, exp_h))) for im in out_frames]
    return [im if im.size == (exp_w, exp_h) else im.resize((exp_w, exp_h), Image.Resampling.LANCZOS) for im in cropped]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--addon-root", required=True)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--input")
    parser.add_argument("--output")
    parser.add_argument("--scale", type=float, default=2.0)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--noise-scale", type=float, default=0.7)
    parser.add_argument("--overlap", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16"], default="auto")
    parser.add_argument("--memory-mode", choices=["auto", "sequential", "model", "gpu"], default="auto")
    args = parser.parse_args(argv)

    addon_root = Path(args.addon_root)
    if args.probe:
        _probe(addon_root)
        return 0
    if not args.input or not args.output:
        parser.error("--input and --output are required unless --probe is passed.")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import imageio.v3 as iio
    import numpy as np
    import torch
    from diffusers import Kandinsky6SRPipeline

    src = Path(args.input)
    dst = Path(args.output)
    is_image = src.suffix.lower() in IMAGES

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = _resolve_dtype(torch, args.dtype)
    mem_mode = _resolve_memory_mode(torch, args.memory_mode)
    scale = 2.25 if abs(args.scale - 2.25) < 1e-6 else int(round(args.scale))
    print(f"Loading Kandinsky 6.0 VSR 2.0 ({dtype}, memory={mem_mode}, device={device})…", flush=True)
    t0 = time.perf_counter()
    pipe = Kandinsky6SRPipeline.from_pretrained(
        str(addon_root / "models"),
        torch_dtype=dtype,
        local_files_only=True,
    )
    active_mem = _configure_memory(pipe, torch, mem_mode, device)
    print(f"Pipeline ready in {time.perf_counter() - t0:.1f}s (memory={active_mem}).", flush=True)

    generator = None
    if int(args.seed) >= 0:
        gen_dev = "cuda" if active_mem in ("gpu",) and device == "cuda" else "cpu"
        generator = torch.Generator(device=gen_dev).manual_seed(int(args.seed))

    t1 = time.perf_counter()
    if is_image:
        with Image.open(src) as opened:
            oriented = ImageOps.exif_transpose(opened)
            alpha = oriented.getchannel("A") if "A" in oriented.getbands() else None
            rgb = oriented.convert("RGB")
        print(f"Upscaling image {rgb.width}×{rgb.height} (×{scale:g}, {args.steps} steps)…", flush=True)
        out_frames = _run_chunk(
            pipe, [rgb],
            scale=scale, steps=int(args.steps), noise_scale=float(args.noise_scale),
            overlap=float(args.overlap), generator=generator, torch=torch,
        )
        result = out_frames[0]
        if alpha is not None:
            result = result.convert("RGBA")
            result.putalpha(alpha.resize(result.size, Image.Resampling.LANCZOS))
        dst.parent.mkdir(parents=True, exist_ok=True)
        result.save(dst, format="PNG")
    else:
        meta = iio.immeta(src, plugin="pyav") if hasattr(iio, "immeta") else {}
        fps = float(meta.get("fps") or 24.0)
        all_frames = [Image.fromarray(f).convert("RGB") for f in iio.imiter(src, plugin="pyav")]
        if not all_frames:
            raise RuntimeError("Video contains no decodable frames.")
        total = len(all_frames)
        print(
            f"Upscaling video {all_frames[0].width}×{all_frames[0].height} · "
            f"{total} frames @ {fps:.2f} fps (×{scale:g}, {args.steps} steps)…",
            flush=True,
        )
        # Process in segments of 49 frames (1 + 12*4, ~2s) to cap KVAE/Latent peak RAM/VRAM cleanly.
        chunk_size = 49
        upscaled: list[Image.Image] = []
        for idx in range(0, total, chunk_size):
            chunk = all_frames[idx : idx + chunk_size]
            if total > chunk_size:
                print(f"Chunk {idx // chunk_size + 1}/{(total + chunk_size - 1) // chunk_size} ({len(chunk)} frames)…", flush=True)
            upscaled.extend(
                _run_chunk(
                    pipe, chunk,
                    scale=scale, steps=int(args.steps), noise_scale=float(args.noise_scale),
                    overlap=float(args.overlap), generator=generator, torch=torch,
                )
            )
        dst.parent.mkdir(parents=True, exist_ok=True)
        arrays = np.stack([np.asarray(im.convert("RGB"), dtype=np.uint8) for im in upscaled], axis=0)
        iio.imwrite(dst, arrays, plugin="pyav", codec="libx264", fps=fps)

    print(f"Kandinsky VSR 2.0 finished in {time.perf_counter() - t1:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
