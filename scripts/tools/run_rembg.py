#!/usr/bin/env python3
"""High-resolution background removal & alpha matting runner (BiRefNet HR / Dynamic / Standard).

Designed for up to 8192 px (8K) still images on 11-12 GB GPUs:
1. Native HR / Dynamic matting inference in BF16/FP16 with automatic VRAM OOM step-down.
2. Full-resolution Fast Guided Filter edge snapping (He & Sun 2015) restricted to the
   dilated silhouette transition band so solid foreground/background stay 100% pure.
3. Full-resolution Photoroom Fast Foreground Estimation color decontamination on
   semi-transparent hair/border pixels while keeping opaque interior RGB bit-exact.
4. Optional 8-bit grayscale alpha matte export alongside the lossless RGBA PNG.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _device import label, pick_device, pick_dtype  # noqa: E402


def _round32(value: int, minimum: int = 256) -> int:
    return max(minimum, ((int(value) + 16) // 32) * 32)


def resolve_inference_size(
    orig_w: int,
    orig_h: int,
    variant: str = "hr-matting",
    resolution: str = "auto",
) -> tuple[int, int]:
    """Compute (infer_w, infer_h) divisible by 32 for BiRefNet inference."""
    aspect_preserving = variant == "dynamic-matting"
    if resolution == "auto":
        if variant == "standard":
            return (1024, 1024)
        if aspect_preserving:
            target = min(max(orig_w, orig_h), 2560 if max(orig_w, orig_h) >= 4096 else 2304)
            target = max(1024, target)
            scale = target / max(orig_w, orig_h)
            return (_round32(round(orig_w * scale)), _round32(round(orig_h * scale)))
        # BiRefNet_HR / BiRefNet_HR-matting native training size is 2048x2048.
        return (2048, 2048)

    cap = int(resolution)
    if cap <= 1024:
        return (1024, 1024)
    if cap == 2048 and not aspect_preserving:
        return (2048, 2048)
    # For 2560 / 3072 (or dynamic-matting at any HR size), preserve aspect ratio
    # so wide 8192 px images keep maximum horizontal detail without wasting VRAM.
    long_side = max(1024, min(max(orig_w, orig_h), cap))
    scale = long_side / max(orig_w, orig_h)
    return (_round32(round(orig_w * scale)), _round32(round(orig_h * scale)))


def _oom_fallback_sizes(initial: tuple[int, int], orig_w: int, orig_h: int) -> list[tuple[int, int]]:
    """Return progressively smaller multiple-of-32 inference sizes for CUDA OOM recovery."""
    candidates = [initial]
    w0, h0 = initial
    aspect = orig_w / max(1, orig_h)
    for cap in (2560, 2048, 1536, 1024):
        if max(w0, h0) <= cap:
            continue
        if w0 == h0:
            size = (cap, cap)
        elif aspect >= 1.0:
            size = (_round32(cap), _round32(round(cap / aspect)))
        else:
            size = (_round32(round(cap * aspect)), _round32(cap))
        if size not in candidates:
            candidates.append(size)
    if (1024, 1024) not in candidates:
        candidates.append((1024, 1024))
    return candidates


def _box_blur(tensor, radius: int):
    """Mean box filter with reflect padding using pure PyTorch (no cv2 dependency)."""
    import torch.nn.functional as F

    r = max(1, int(radius))
    h, w = int(tensor.shape[-2]), int(tensor.shape[-1])
    # Reflect pad requires pad < dimension; clamp radius on tiny inputs.
    ry = min(r, max(0, h - 1))
    rx = min(r, max(0, w - 1))
    if rx == 0 and ry == 0:
        return tensor
    padded = F.pad(tensor, (rx, rx, ry, ry), mode="reflect")
    return F.avg_pool2d(padded, kernel_size=(2 * ry + 1, 2 * rx + 1), stride=1)


def _dilate_mask(mask, radius: int):
    import torch.nn.functional as F

    r = max(1, int(radius))
    padded = F.pad(mask, (r, r, r, r), mode="replicate")
    return F.max_pool2d(padded, kernel_size=2 * r + 1, stride=1)


def refine_alpha_guided(rgb_f32, alpha_f32, *, device, eps: float = 1e-4):
    """Full-resolution Fast Guided Filter edge snapping (He & Sun 2015).

    Snaps the 2048-3072 px neural matte onto the exact full-res (up to 8192 px) RGB
    pixel boundaries inside the dilated transition band while keeping solid interior
    (1.0) and solid background (0.0) completely untouched.
    """
    import torch
    import torch.nn.functional as F

    h, w = int(alpha_f32.shape[-2]), int(alpha_f32.shape[-1])
    max_side = max(h, w)
    sub = 4 if max_side >= 6144 else (2 if max_side >= 2560 else 1)
    r_sub = 8 if sub >= 2 else 6

    def _run(target_dev):
        rgb = rgb_f32.to(target_dev)
        alpha = alpha_f32.to(target_dev)
        # Luminance guide captures fine contrast edges with low memory footprint at 8K.
        guide = (0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3])
        if sub > 1:
            sh, sw = max(32, h // sub), max(32, w // sub)
            g_s = F.interpolate(guide, size=(sh, sw), mode="area")
            p_s = F.interpolate(alpha, size=(sh, sw), mode="area")
        else:
            g_s, p_s = guide, alpha

        mean_g = _box_blur(g_s, r_sub)
        mean_p = _box_blur(p_s, r_sub)
        mean_gp = _box_blur(g_s * p_s, r_sub)
        cov_gp = mean_gp - mean_g * mean_p
        var_g = _box_blur(g_s * g_s, r_sub) - mean_g * mean_g
        a = cov_gp / (var_g + eps)
        b = mean_p - a * mean_g
        mean_a = _box_blur(a, r_sub)
        mean_b = _box_blur(b, r_sub)

        if sub > 1:
            mean_a = F.interpolate(mean_a, size=(h, w), mode="bilinear", align_corners=False)
            mean_b = F.interpolate(mean_b, size=(h, w), mode="bilinear", align_corners=False)
        refined = (mean_a * guide + mean_b).clamp(0.0, 1.0)

        # Restrict edge snapping to the dilated transition band so solid areas never leak.
        if sub > 1:
            band_s = ((p_s > 0.005) & (p_s < 0.995)).float()
            band_s = _dilate_mask(band_s, max(2, r_sub // 2))
            band_s = _box_blur(band_s, max(2, r_sub // 2))
            band = F.interpolate(band_s, size=(h, w), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
        else:
            band = ((alpha > 0.005) & (alpha < 0.995)).float()
            band = _box_blur(_dilate_mask(band, 4), 4).clamp(0.0, 1.0)

        out = (alpha * (1.0 - band) + refined * band).clamp(0.0, 1.0)
        return out.cpu()

    try:
        return _run(device)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() and str(device) != "cpu":
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("[rembg] 8K guided refine falling back to CPU (VRAM headroom).", flush=True)
            return _run("cpu")
        raise


def decontaminate_foreground(rgb_f32, alpha_f32, *, device):
    """Photoroom Fast Foreground Estimation (FB_blur_fusion_foreground_estimator_2).

    Strips background color halos from semi-transparent hair/border pixels while
    leaving opaque foreground interior (alpha >= 0.995) bit-exact.
    """
    import torch
    import torch.nn.functional as F

    h, w = int(alpha_f32.shape[-2]), int(alpha_f32.shape[-1])
    max_side = max(h, w)
    # Match official r=90 at 2K by scaling proportionally on 4K-8K via fast downsampled pass.
    coarse_sub = 4 if max_side >= 3072 else (2 if max_side >= 1536 else 1)
    r_coarse = max(8, int(round(45 * (max_side / 2048.0) / coarse_sub)))
    fine_sub = 2 if max_side >= 4096 else 1
    r_fine = max(3, int(round(6 / fine_sub)))

    def _fb_step(img, fg, bg, a, radius: int, sub: int):
        if sub > 1:
            sh, sw = max(32, h // sub), max(32, w // sub)
            fg_s = F.interpolate(fg, size=(sh, sw), mode="area")
            bg_s = F.interpolate(bg, size=(sh, sw), mode="area")
            a_s = F.interpolate(a, size=(sh, sw), mode="area")
            blur_a = _box_blur(a_s, radius)
            blur_fg = _box_blur(fg_s * a_s, radius) / (blur_a + 1e-5)
            blur_bg = _box_blur(bg_s * (1.0 - a_s), radius) / ((1.0 - blur_a) + 1e-5)
            blur_fg = F.interpolate(blur_fg, size=(h, w), mode="bilinear", align_corners=False)
            blur_bg = F.interpolate(blur_bg, size=(h, w), mode="bilinear", align_corners=False)
        else:
            blur_a = _box_blur(a, radius)
            blur_fg = _box_blur(fg * a, radius) / (blur_a + 1e-5)
            blur_bg = _box_blur(bg * (1.0 - a), radius) / ((1.0 - blur_a) + 1e-5)
        est_fg = (blur_fg + a * (img - a * blur_fg - (1.0 - a) * blur_bg)).clamp(0.0, 1.0)
        return est_fg, blur_bg

    def _run(target_dev):
        img = rgb_f32.to(target_dev)
        a = alpha_f32.to(target_dev)
        fg1, bg1 = _fb_step(img, img, img, a, r_coarse, coarse_sub)
        fg2, _ = _fb_step(img, fg1, bg1, a, r_fine, fine_sub)
        # Preserve bit-exact original RGB wherever alpha is fully opaque (>= 0.995).
        edge_mix = ((0.995 - a) / 0.15).clamp(0.0, 1.0)
        out = (img * (1.0 - edge_mix) + fg2 * edge_mix).clamp(0.0, 1.0)
        return out.cpu()

    try:
        return _run(device)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() and str(device) != "cpu":
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("[rembg] 8K color decontamination falling back to CPU (VRAM headroom).", flush=True)
            return _run("cpu")
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--variant", default="hr-matting")
    ap.add_argument("--resolution", default="auto", choices=["auto", "1024", "2048", "2560", "3072"])
    ap.add_argument("--edge-refine", dest="edge_refine", action="store_true", default=True)
    ap.add_argument("--no-edge-refine", dest="edge_refine", action="store_false")
    ap.add_argument("--decontaminate", dest="decontaminate", action="store_true", default=True)
    ap.add_argument("--no-decontaminate", dest="decontaminate", action="store_false")
    ap.add_argument("--save-mask", action="store_true", default=False)
    args = ap.parse_args()

    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageOps
    try:
        from transformers import AutoModelForImageSegmentation
    except ImportError:
        sys.exit("transformers is missing. Reinstall the tool from the Toolkit.")

    # Allow legitimate 8K / 8192+ px images without PIL DecompressionBombError.
    Image.MAX_IMAGE_PIXELS = 250_000_000
    torch.set_float32_matmul_precision("high")

    device = pick_device(torch)
    dtype = pick_dtype(torch, device)
    print(f"[rembg] loading BiRefNet ({args.variant}) on {label(device)} ({str(dtype).split('.')[-1]})…", flush=True)
    model = AutoModelForImageSegmentation.from_pretrained(
        args.model_dir, trust_remote_code=True)
    model.to(device).eval()

    with Image.open(args.input) as raw_img:
        img = ImageOps.exif_transpose(raw_img).convert("RGB")
    orig_w, orig_h = img.size

    initial_size = resolve_inference_size(orig_w, orig_h, args.variant, args.resolution)
    fallback_chain = _oom_fallback_sizes(initial_size, orig_w, orig_h)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

    pred = None
    used_size = initial_size
    for idx, (iw, ih) in enumerate(fallback_chain):
        used_size = (iw, ih)
        print(f"[rembg] inference {orig_w}×{orig_h} → {iw}×{ih}…", flush=True)
        resized = img.resize((iw, ih), Image.Resampling.LANCZOS)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        inp = ((torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0) - mean) / std).to(device)
        try:
            with torch.inference_mode():
                if device == "cuda" and dtype in (torch.float16, torch.bfloat16):
                    with torch.amp.autocast("cuda", dtype=dtype):
                        res = model(inp)
                else:
                    res = model(inp)
            out_t = res[-1] if isinstance(res, (list, tuple)) else res
            pred = out_t.float().sigmoid().squeeze(0).detach().cpu().clamp(0.0, 1.0)
            if pred.ndim == 2:
                pred = pred.unsqueeze(0)
            break
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and idx + 1 < len(fallback_chain):
                del inp
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                nxt = fallback_chain[idx + 1]
                print(f"[rembg] VRAM full at {iw}×{ih}, retrying cleanly at {nxt[0]}×{nxt[1]}…", flush=True)
                continue
            raise

    assert pred is not None
    # Release neural model before full-resolution 8K post-processing so VRAM is free.
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    alpha_4d = F.interpolate(
        pred.unsqueeze(0),
        size=(orig_h, orig_w),
        mode="bicubic",
        align_corners=False,
    ).clamp(0.0, 1.0)

    rgb_np = np.asarray(img, dtype=np.float32) / 255.0
    rgb_4d = torch.from_numpy(rgb_np).permute(2, 0, 1).unsqueeze(0)

    if args.edge_refine:
        print(f"[rembg] 8K edge refine (Fast Guided Filter at {orig_w}×{orig_h})…", flush=True)
        alpha_4d = refine_alpha_guided(rgb_4d, alpha_4d, device=device)

    if args.decontaminate:
        print(f"[rembg] color decontamination (removing edge halo at {orig_w}×{orig_h})…", flush=True)
        rgb_4d = decontaminate_foreground(rgb_4d, alpha_4d, device=device)

    rgb_u8 = (rgb_4d.squeeze(0).permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    alpha_u8 = (alpha_4d.squeeze(0).squeeze(0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    rgba_u8 = np.dstack((rgb_u8, alpha_u8))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.input).stem
    dest = out_dir / f"{stem}_nobg.png"
    # compress_level=1 is 100% lossless PNG and ~8x faster to write on 8192 px images.
    Image.fromarray(rgba_u8, mode="RGBA").save(dest, format="PNG", compress_level=1)
    print(f"[rembg] cutout written ({orig_w}×{orig_h}, infer {used_size[0]}×{used_size[1]}): {dest}", flush=True)

    if args.save_mask:
        mask_dest = out_dir / f"{stem}_mask.png"
        Image.fromarray(alpha_u8, mode="L").save(mask_dest, format="PNG", compress_level=1)
        print(f"[rembg] alpha mask written: {mask_dest}", flush=True)


if __name__ == "__main__":
    main()
