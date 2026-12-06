#!/usr/bin/env python3
"""Isolated Unlimited-SVG inference runner (baidu/Unlimited-SVG, MIT license).

Runs inside `tools_repo/unlimited-svg/.venv` with pinned Transformers 4.46.3 so
custom DeepSeek-OCR / Unlimited-SVG modeling code never conflicts with other addons.
"""
from __future__ import annotations

import argparse
import gc
import re
import sys
import tempfile
import time
from pathlib import Path
from xml.etree import ElementTree

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

CANVAS_SIZE = 2048
PAD_GRAY = (127, 127, 127)


def flatten_alpha(image):
    """Composite transparent pixels onto white so alpha regions never turn black."""
    from PIL import Image

    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def prepare_input_image(image, size: int = CANVAS_SIZE):
    """EXIF-orient, flatten alpha on white, and pad onto a 2048x2048 gray canvas."""
    from PIL import Image, ImageOps

    clean = flatten_alpha(ImageOps.exif_transpose(image))
    return ImageOps.pad(
        clean,
        (int(size), int(size)),
        method=Image.Resampling.BICUBIC,
        color=PAD_GRAY,
    )


def extract_valid_svg(raw: str) -> str:
    """Extract and XML-validate the `<svg>...</svg>` block from model output."""
    text = str(raw or "")
    match = re.search(r"<svg\b.*?</svg>", text, re.DOTALL | re.IGNORECASE)
    if match is None:
        raise RuntimeError(
            "Unlimited-SVG returned incomplete output without a closing </svg> tag. "
            "Try increasing Max SVG tokens or raising temperature slightly for complex photos."
        )
    svg = match.group().strip()
    ElementTree.fromstring(svg)
    return svg


def _probe() -> int:
    import einops  # noqa: F401
    import safetensors  # noqa: F401
    import torch
    import transformers

    dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(
        f"Unlimited-SVG runtime probe OK: torch {torch.__version__}, "
        f"transformers {transformers.__version__} on {dev}.",
        flush=True,
    )
    return 0


def run_svg_conversion(
    addon_root: Path,
    src_path: Path,
    out_svg_path: Path,
    *,
    temperature: float = 0.0,
    max_tokens: int = 20000,
) -> None:
    import torch
    from PIL import Image
    from safetensors import safe_open
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    model_path = addon_root / "models" / "Unlimited-SVG"
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(
            f"Unlimited-SVG model directory is incomplete: {model_path}. "
            "Click 'Install / repair Unlimited-SVG' first."
        )

    use_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda else torch.float32
    device_label = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    temp = max(0.0, float(temperature))
    tokens = max(512, min(30000, int(max_tokens)))

    t0 = time.monotonic()
    print(
        f"Loading baidu/Unlimited-SVG ({device_label}, dtype={dtype}, "
        f"temp={temp:g}, max_tokens={tokens})…",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    options: dict = {"low_cpu_mem_usage": True}
    weights = list(model_path.glob("model*.safetensors"))
    if len(weights) == 1:
        with safe_open(str(weights[0]), framework="pt", device="cpu") as shard:
            metadata = shard.metadata()
        if metadata is None:
            options = {"low_cpu_mem_usage": False, "state_dict": load_file(str(weights[0]))}

    model = AutoModel.from_pretrained(
        str(model_path),
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=dtype,
        attn_implementation="eager",
        **options,
    ).eval()
    if use_cuda:
        model = model.cuda()

    original_generate = model.generate

    def _patched_generate(*args, **kwargs):
        kwargs.pop("temperature", None)
        kwargs.update(
            max_new_tokens=tokens,
            no_repeat_ngram_size=0,
            repetition_penalty=1,
        )
        if temp > 0.0:
            kwargs.update(do_sample=True, temperature=temp)
        else:
            kwargs.update(do_sample=False)
        return original_generate(*args, **kwargs)

    model.generate = _patched_generate

    print("Tracing 2048 × 2048 global view into editable SVG layers…", flush=True)
    with tempfile.TemporaryDirectory(prefix="unlimited-svg-work-") as work_dir:
        prepared = Path(work_dir) / "input.png"
        with Image.open(src_path) as image:
            prepare_input_image(image).save(prepared)
        with torch.inference_mode():
            raw = model.infer(
                tokenizer,
                prompt="<image> SVG:",
                image_file=str(prepared),
                output_path=work_dir,
                base_size=CANVAS_SIZE,
                image_size=CANVAS_SIZE,
                crop_mode=False,
                eval_mode=True,
            )

    svg = extract_valid_svg(raw)
    out_svg_path.parent.mkdir(parents=True, exist_ok=True)
    out_svg_path.write_text(svg, encoding="utf-8")

    del model, tokenizer
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
    print(
        f"SVG generated in {time.monotonic() - t0:.1f}s ({len(svg) / 1024.0:.1f} KB).",
        flush=True,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--addon-root", type=Path, required=True)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--input", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=20000)
    args = ap.parse_args(argv)
    if args.probe:
        return _probe()
    if not args.input or not args.output:
        ap.error("--input and --output are required unless --probe is set")
    run_svg_conversion(
        args.addon_root,
        args.input,
        args.output,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
