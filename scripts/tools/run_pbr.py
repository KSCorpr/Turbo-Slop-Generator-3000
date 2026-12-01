#!/usr/bin/env python3
"""Isolated AI PBR decomposition runner using Marigold IID Appearance + Marigold Normals.

Runs inside `tools_repo/pbr/.venv` to keep diffusers/torch dependencies completely
isolated from the main UI Python interpreter. Loads one stage at a time and clears
CUDA memory between stages so 6–12 GB GPUs stay well within VRAM limits.
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass


def _probe() -> int:
    import diffusers
    import torch
    from diffusers import MarigoldIntrinsicsPipeline, MarigoldNormalsPipeline  # noqa: F401

    dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"PBR AI runtime probe OK: torch {torch.__version__}, diffusers {diffusers.__version__} on {dev}.", flush=True)
    return 0


def _free_vram() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_pipeline(cls, model_dir: Path, device: str, dtype):
    pipe = cls.from_pretrained(
        str(model_dir),
        variant="fp16",
        torch_dtype=dtype,
        local_files_only=True,
    )
    if device == "cuda":
        try:
            pipe.enable_model_cpu_offload()
        except Exception:  # noqa: BLE001
            pipe.to(device)
    else:
        pipe.to(device)
    try:
        pipe.enable_vae_slicing()
    except Exception:  # noqa: BLE001
        pass
    return pipe


def run_decomposition(addon_root: Path, src_path: Path, out_dir: Path, steps: int, processing_res: int) -> None:
    import numpy as np
    import torch
    from PIL import Image
    from diffusers import MarigoldIntrinsicsPipeline, MarigoldNormalsPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    iid_dir = addon_root / "models" / "marigold-iid-appearance"
    normals_dir = addon_root / "models" / "marigold-normals"
    image = Image.open(src_path).convert("RGB")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Intrinsic Image Decomposition (Albedo, Roughness, Metallic)
    t0 = time.monotonic()
    print(f"[1/2] Running Marigold IID Appearance ({steps} steps, res={processing_res}, {device})…", flush=True)
    iid_pipe = _load_pipeline(MarigoldIntrinsicsPipeline, iid_dir, device, dtype)
    with torch.inference_mode():
        iid_out = iid_pipe(
            image,
            num_inference_steps=steps,
            ensemble_size=1,
            processing_resolution=processing_res,
        )
    vis = iid_pipe.image_processor.visualize_intrinsics(iid_out.prediction, iid_pipe.target_properties)[0]
    vis["albedo"].convert("RGB").save(out_dir / "albedo.png")
    vis["roughness"].convert("L").save(out_dir / "roughness.png")
    vis["metallicity"].convert("L").save(out_dir / "metallic.png")
    del iid_out, vis, iid_pipe
    _free_vram()
    print(f"[1/2] Albedo, Roughness & Metallic done in {time.monotonic() - t0:.1f}s.", flush=True)

    # Stage 2: Surface Normals
    t1 = time.monotonic()
    print(f"[2/2] Running Marigold Normals ({steps} steps, res={processing_res}, {device})…", flush=True)
    norm_pipe = _load_pipeline(MarigoldNormalsPipeline, normals_dir, device, dtype)
    with torch.inference_mode():
        norm_out = norm_pipe(
            image,
            num_inference_steps=steps,
            ensemble_size=1,
            processing_resolution=processing_res,
        )
    pred = norm_out.prediction[0]  # (H, W, 3) in [-1, 1]
    norm_u8 = np.clip(np.rint((pred * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(norm_u8, mode="RGB").save(out_dir / "normals.png")
    del norm_out, pred, norm_pipe
    _free_vram()
    print(f"[2/2] Normals done in {time.monotonic() - t1:.1f}s.", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--addon-root", type=Path, required=True)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--input", type=Path)
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--processing-res", type=int, default=768)
    args = ap.parse_args(argv)
    if args.probe:
        return _probe()
    if not args.input or not args.output_dir:
        ap.error("--input and --output-dir are required unless --probe is set")
    run_decomposition(args.addon_root, args.input, args.output_dir, args.steps, args.processing_res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
