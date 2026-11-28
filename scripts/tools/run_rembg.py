#!/usr/bin/env python3
"""Runner de suppression d'arrière-plan (BiRefNet via transformers).

Charge le modèle local (--model-dir, trust_remote_code) et produit un PNG RGBA
avec arrière-plan transparent. Lancé en sous-process pour ne pas verrouiller les
DLL de torch dans Gradio.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

# Choix du back-end de calcul (CUDA / Metal-MPS / CPU), partagé par les runners.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _device import label, pick_device, pick_dtype  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    import numpy as np
    import torch
    from PIL import Image
    try:
        from transformers import AutoModelForImageSegmentation
    except ImportError:
        sys.exit("transformers is missing. Reinstall the tool from the Toolkit.")

    device = pick_device(torch)
    print(f"[rembg] loading BiRefNet on {label(device)}…", flush=True)
    model = AutoModelForImageSegmentation.from_pretrained(
        args.model_dir, trust_remote_code=True)
    model.to(device).eval()

    img = Image.open(args.input).convert("RGB")
    orig_w, orig_h = img.size
    print(f"[rembg] segmentation ({orig_w}x{orig_h})…", flush=True)

    # BiRefNet standard preprocessing: 1024x1024, ImageNet mean/std normalization.
    im = img.resize((1024, 1024), Image.BILINEAR)
    arr = np.asarray(im, dtype="float32") / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
    t = ((t - mean) / std).to(device)

    with torch.no_grad():
        res = model(t)
    pred = res[-1] if isinstance(res, (list, tuple)) else res
    pred = pred.sigmoid().squeeze().detach().cpu().float()
    lo, hi = float(pred.min()), float(pred.max())
    if hi - lo > 1e-8:
        pred = ((pred - lo) / (hi - lo)).clamp(0.0, 1.0)
    else:
        pred = pred.clamp(0.0, 1.0)
    mask = Image.fromarray((pred.numpy() * 255.0).round().astype("uint8"), "L")
    mask = mask.resize((orig_w, orig_h), Image.BILINEAR)

    cutout = img.convert("RGBA")
    cutout.putalpha(mask)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / (Path(args.input).stem + "_nobg.png")
    cutout.save(dest)
    print(f"[rembg] image written: {dest}", flush=True)


if __name__ == "__main__":
    main()
