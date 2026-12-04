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


def pad_image_for_ai(
    image,
    *,
    seamless: bool = False,
    processing_res: int = 768,
) -> tuple[object, tuple[int, int, int, int], int]:
    """Pad an input PIL image before Marigold inference to prevent zero-padding border artifacts.

    - When ``seamless=True``: pads periodically with ``mode="wrap"`` (16% on every side) so
      Marigold's UNet/VAE sees genuine tileable neighbors across all 4 borders, and reserves an
      interior overlap band for seamless cosine folding in :func:`unpad_ai_prediction`.
    - When ``seamless=False``: pads with ``mode="reflect"`` (6% on every side) so Marigold's
      zero-padded convolutions/VAE never produce a dark/shifted stripe on the image borders.

    Returns ``(padded_pil_image, (work_h, work_w, py, px), effective_processing_res)``.
    """
    import numpy as np
    from PIL import Image

    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size
    pad_frac = 0.16 if seamless else 0.06
    res_cap = 1024 if seamless else 896
    effective_res = min(
        res_cap,
        max(int(processing_res), int(round(int(processing_res) * (1.0 + 2.0 * pad_frac) / 64.0)) * 64),
    )

    # Cap working image size before padding so 4K+ inputs don't waste memory/time on PIL upsampling
    # inside Marigold (compute_pbr_maps fuses full-resolution native detail back afterwards).
    max_work = max(effective_res, 1024)
    scale = min(1.0, float(max_work) / float(max(orig_w, orig_h)))
    work_w = max(8, int(round(orig_w * scale)))
    work_h = max(8, int(round(orig_h * scale)))
    if (work_w, work_h) != (orig_w, orig_h):
        work_img = rgb.resize((work_w, work_h), Image.Resampling.LANCZOS)
    else:
        work_img = rgb

    if seamless:
        px = min(work_w // 2, max(4, int(round(work_w * pad_frac))))
        py = min(work_h // 2, max(4, int(round(work_h * pad_frac))))
        pad_mode = "wrap"
    else:
        px = min(work_w // 4, max(4, int(round(work_w * pad_frac))))
        py = min(work_h // 4, max(4, int(round(work_h * pad_frac))))
        pad_mode = "reflect"

    arr = np.asarray(work_img, dtype=np.uint8)
    padded = np.pad(arr, ((py, py), (px, px), (0, 0)), mode=pad_mode)
    return Image.fromarray(padded, mode="RGB"), (work_h, work_w, py, px), effective_res


def unpad_ai_prediction(
    arr,
    pad_meta: tuple[int, int, int, int],
    *,
    seamless: bool = False,
    is_normal: bool = False,
):
    """Crop (or periodically fold when ``seamless=True``) a padded Marigold prediction back to ``(work_h, work_w)``.

    In seamless mode, folds the clean interior overlap band ``[px - bx : px]`` and
    ``[px + work_w : px + work_w + bx]`` (and vertically) with a C1 raised-cosine ramp so
    the outer zero-padded VAE margin is completely discarded AND opposite edges match seamlessly.
    """
    import numpy as np
    from PIL import Image

    work_h, work_w, py, px = pad_meta
    exp_h = work_h + 2 * py
    exp_w = work_w + 2 * px
    data = np.asarray(arr, dtype=np.float32)

    if data.shape[0] != exp_h or data.shape[1] != exp_w:
        if data.ndim == 2:
            data = np.asarray(
                Image.fromarray(data, mode="F").resize((exp_w, exp_h), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
        else:
            data = np.stack(
                [
                    np.asarray(
                        Image.fromarray(data[..., c], mode="F").resize((exp_w, exp_h), Image.Resampling.BILINEAR),
                        dtype=np.float32,
                    )
                    for c in range(data.shape[2])
                ],
                axis=-1,
            )

    if not seamless:
        out = data[py : py + work_h, px : px + work_w].copy()
    else:
        # Horizontal periodic cosine overlap fold (uses only interior pixels >= px/2 from outer border)
        bx = max(1, min(px // 2, work_w // 4))
        tx = 0.5 - 0.5 * np.cos(np.pi * (np.arange(bx, dtype=np.float32) + 0.5) / float(bx))
        tx = tx[None, :, None] if data.ndim == 3 else tx[None, :]
        cx = data[:, px : px + work_w].copy()
        left_tail = data[:, px + work_w : px + work_w + bx]
        right_tail = data[:, px - bx : px]
        cx[:, :bx] = (0.5 + 0.5 * tx) * cx[:, :bx] + (0.5 - 0.5 * tx) * left_tail
        cx[:, -bx:] = (1.0 - 0.5 * tx) * cx[:, -bx:] + (0.5 * tx) * right_tail

        # Vertical periodic cosine overlap fold
        by = max(1, min(py // 2, work_h // 4))
        ty = 0.5 - 0.5 * np.cos(np.pi * (np.arange(by, dtype=np.float32) + 0.5) / float(by))
        ty = ty[:, None, None] if data.ndim == 3 else ty[:, None]
        out = cx[py : py + work_h, :].copy()
        top_tail = cx[py + work_h : py + work_h + by, :]
        bot_tail = cx[py - by : py, :]
        out[:by, :] = (0.5 + 0.5 * ty) * out[:by, :] + (0.5 - 0.5 * ty) * top_tail
        out[-by:, :] = (1.0 - 0.5 * ty) * out[-by:, :] + (0.5 * ty) * bot_tail

    if is_normal:
        norm = np.sqrt(np.sum(out * out, axis=-1, keepdims=True) + 1e-8)
        out = (out / norm).astype(np.float32)
    return out


def run_decomposition(
    addon_root: Path,
    src_path: Path,
    out_dir: Path,
    steps: int,
    processing_res: int,
    *,
    seamless: bool = False,
) -> None:
    import numpy as np
    import torch
    from PIL import Image
    from diffusers import MarigoldIntrinsicsPipeline, MarigoldNormalsPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    iid_dir = addon_root / "models" / "marigold-iid-appearance"
    normals_dir = addon_root / "models" / "marigold-normals"
    image = Image.open(src_path).convert("RGB")
    padded_image, pad_meta, effective_res = pad_image_for_ai(
        image,
        seamless=seamless,
        processing_res=processing_res,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    mode_tag = "seamless wrap-pad" if seamless else "reflect-pad"

    # Stage 1: Intrinsic Image Decomposition (Albedo, Roughness, Metallic)
    t0 = time.monotonic()
    print(f"[1/2] Running Marigold IID Appearance ({steps} steps, res={effective_res}, {mode_tag}, {device})…", flush=True)
    iid_pipe = _load_pipeline(MarigoldIntrinsicsPipeline, iid_dir, device, dtype)
    with torch.inference_mode():
        iid_out = iid_pipe(
            padded_image,
            num_inference_steps=steps,
            ensemble_size=1,
            processing_resolution=effective_res,
        )
    vis = iid_pipe.image_processor.visualize_intrinsics(iid_out.prediction, iid_pipe.target_properties)[0]
    albedo = unpad_ai_prediction(np.asarray(vis["albedo"].convert("RGB"), dtype=np.float32), pad_meta, seamless=seamless)
    rough = unpad_ai_prediction(np.asarray(vis["roughness"].convert("L"), dtype=np.float32), pad_meta, seamless=seamless)
    metal = unpad_ai_prediction(np.asarray(vis["metallicity"].convert("L"), dtype=np.float32), pad_meta, seamless=seamless)
    Image.fromarray(np.clip(np.rint(albedo), 0, 255).astype(np.uint8), mode="RGB").save(out_dir / "albedo.png")
    Image.fromarray(np.clip(np.rint(rough), 0, 255).astype(np.uint8), mode="L").save(out_dir / "roughness.png")
    Image.fromarray(np.clip(np.rint(metal), 0, 255).astype(np.uint8), mode="L").save(out_dir / "metallic.png")
    del iid_out, vis, iid_pipe
    _free_vram()
    print(f"[1/2] Albedo, Roughness & Metallic done in {time.monotonic() - t0:.1f}s.", flush=True)

    # Stage 2: Surface Normals
    t1 = time.monotonic()
    print(f"[2/2] Running Marigold Normals ({steps} steps, res={effective_res}, {mode_tag}, {device})…", flush=True)
    norm_pipe = _load_pipeline(MarigoldNormalsPipeline, normals_dir, device, dtype)
    with torch.inference_mode():
        norm_out = norm_pipe(
            padded_image,
            num_inference_steps=steps,
            ensemble_size=1,
            processing_resolution=effective_res,
        )
    pred = unpad_ai_prediction(norm_out.prediction[0], pad_meta, seamless=seamless, is_normal=True)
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
    ap.add_argument("--seamless", action="store_true")
    args = ap.parse_args(argv)
    if args.probe:
        return _probe()
    if not args.input or not args.output_dir:
        ap.error("--input and --output-dir are required unless --probe is set")
    run_decomposition(
        args.addon_root,
        args.input,
        args.output_dir,
        args.steps,
        args.processing_res,
        seamless=bool(args.seamless),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
