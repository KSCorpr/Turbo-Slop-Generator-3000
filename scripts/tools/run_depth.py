#!/usr/bin/env python3
"""Runner d'estimation de profondeur (Depth Anything 3 · DA3-SMALL).

Produit une carte de profondeur en niveaux de gris (clair = proche, sombre =
loin). Lancé en sous-process pour ne pas verrouiller les DLL de torch dans
Gradio.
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
from _device import label, pick_device  # noqa: E402


def _add_da3_source(model_dir: Path) -> Path:
    tool_dir = model_dir.parent
    src_dir = tool_dir / "source" / "src"
    if not (src_dir / "depth_anything_3").is_dir():
        sys.exit(
            "Depth Anything 3 source runtime is missing. Reinstall Depth from the Toolkit tab."
        )
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    return src_dir / "depth_anything_3" / "configs" / "da3-small.yaml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    import numpy as np
    import torch
    from PIL import Image
    from safetensors.torch import load_file

    model_dir = Path(args.model_dir)
    cfg_path = _add_da3_source(model_dir)
    try:
        from depth_anything_3.cfg import create_object, load_config
        from depth_anything_3.utils.io.input_processor import InputProcessor
    except ImportError as exc:
        sys.exit(f"Depth Anything 3 dependency missing ({exc}). Reinstall Depth from the Toolkit.")

    weights = model_dir / "model.safetensors"
    if not weights.is_file():
        sys.exit("Depth Anything 3 model.safetensors not found. Reinstall Depth from the Toolkit.")

    device = pick_device(torch)
    print(f"[depth] loading Depth Anything 3 (DA3-SMALL) on {label(device)}…", flush=True)
    net = create_object(load_config(str(cfg_path)))
    state = load_file(str(weights), device="cpu")
    cleaned = {
        (k[6:] if k.startswith("model.") else k): v
        for k, v in state.items()
    }
    net.load_state_dict(cleaned, strict=False)
    net.to(device).eval()

    img = Image.open(args.input).convert("RGB")
    print(f"[depth] estimation ({img.width}x{img.height})…", flush=True)
    processor = InputProcessor()
    imgs_cpu, _, _ = processor([img], process_res=504, process_res_method="upper_bound_resize")
    imgs = imgs_cpu.to(device)[None].float()

    with torch.inference_mode():
        if device == "cuda":
            major, _ = torch.cuda.get_device_capability(0)
            amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                out = net(imgs)
        else:
            out = net(imgs)

    raw_depth = out["depth"].squeeze().detach().float().cpu().numpy()
    # DA3 predicts relative depth where near objects have smaller values and sky has larger values.
    # Convert to disparity (1 / depth) so bright = near and dark = far.
    disp = 1.0 / np.clip(raw_depth, 1e-4, None)
    lo, hi = float(np.percentile(disp, 1.0)), float(np.percentile(disp, 99.5))
    if hi - lo > 1e-8:
        disp = np.clip((disp - lo) / (hi - lo), 0.0, 1.0)
    else:
        disp = np.zeros_like(disp)
    depth = Image.fromarray((disp * 255.0).round().astype("uint8"), "L")
    if depth.size != img.size:
        depth = depth.resize(img.size, Image.BICUBIC)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / (Path(args.input).stem + "_depth.png")
    depth.save(dest)
    print(f"[depth] map written: {dest}", flush=True)


if __name__ == "__main__":
    main()
