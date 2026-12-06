"""Unlimited-SVG engine wrapper: runs baidu/Unlimited-SVG in its isolated addon venv."""
from __future__ import annotations

import base64
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from xml.etree import ElementTree

from PIL import Image

from .. import addons, settings, unlimited_svg as artifacts
from .local_jobs import LocalJob

JOB = LocalJob()


@dataclass(frozen=True)
class SvgResult:
    svg_path: Path
    svg_code: str
    size_kb: float
    element_count: int
    source_size: tuple[int, int]


def cancel() -> str:
    return JOB.cancel()


def preview_html(svg_code: str) -> str:
    """Render an SVG safely inside a sandboxed data-URI <img> preview (scripts cannot run)."""
    if not (svg_code or "").strip():
        return (
            "<div style='min-height:320px;display:flex;align-items:center;justify-content:center;"
            "border:1px dashed rgba(128,128,128,0.4);border-radius:8px;color:#888;'>"
            "SVG preview will appear here after conversion.</div>"
        )
    encoded = base64.b64encode(svg_code.encode("utf-8")).decode("ascii")
    return (
        "<div style='min-height:320px;max-height:540px;display:flex;align-items:center;"
        "justify-content:center;padding:12px;border:1px solid rgba(128,128,128,0.3);"
        "border-radius:8px;background:repeating-conic-gradient(#e6e6e6 0% 25%, #ffffff 0% 50%) "
        "50% / 18px 18px;overflow:auto;'>"
        f"<img src='data:image/svg+xml;base64,{encoded}' alt='Generated SVG preview' "
        "style='max-width:100%;max-height:510px;object-fit:contain;display:block;' />"
        "</div>"
    )


def convert_to_svg(
    image: Image.Image | str | Path,
    *,
    temperature: float = artifacts.DEFAULT_TEMPERATURE,
    max_tokens: int = artifacts.DEFAULT_MAX_TOKENS,
    name_prefix: str = "vector",
    log: Callable[[str], None] = print,
) -> SvgResult:
    """Convert an input image to a structured, editable SVG file via baidu/Unlimited-SVG."""
    if image is None:
        raise ValueError("Load a source image first.")
    if not artifacts.ready():
        raise RuntimeError(
            "Unlimited-SVG is not installed yet. Click 'Install / repair Unlimited-SVG' "
            "or install it from Models → Unlimited-SVG."
        )
    settings.ensure_dirs()
    if isinstance(image, (str, Path)):
        src_path = Path(image)
        if not name_prefix or name_prefix == "vector":
            name_prefix = src_path.stem or "vector"
        pil_img = Image.open(src_path)
    else:
        orig_name = getattr(image, "filename", "") or ""
        if orig_name and (not name_prefix or name_prefix == "vector"):
            name_prefix = Path(orig_name).stem or "vector"
        pil_img = image

    w, h = pil_img.size
    safe_prefix = (
        "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in (name_prefix or "vector")).strip("_")
        or "vector"
    )
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_path = settings.OUTPUT_DIR / f"{safe_prefix}_svg_{stamp}.svg"
    py = addons.python("unlimited-svg")
    runner = settings.ROOT / "scripts" / "tools" / "run_unlimited_svg.py"

    t0 = time.monotonic()
    log(
        f"Unlimited-SVG: {w} × {h} px · temperature={float(temperature):g} · "
        f"max_tokens={int(max_tokens)}…"
    )
    with tempfile.TemporaryDirectory(prefix="unlimited-svg-", dir=str(settings.TMP_DIR)) as tmp:
        stage_in = Path(tmp) / "input.png"
        pil_img.save(stage_in, format="PNG")
        cmd = [
            str(py), "-u", str(runner),
            "--addon-root", str(artifacts.addon_root()),
            "--input", str(stage_in),
            "--output", str(out_path),
            "--temperature", f"{max(0.0, float(temperature)):g}",
            "--max-tokens", str(max(512, min(30000, int(max_tokens)))),
        ]
        env = settings.child_env(settings.generation_gpu_index(settings.load_prefs()))
        with JOB.session():
            JOB.run(cmd, log, env=env)

    if not out_path.is_file():
        raise RuntimeError("Unlimited-SVG finished without writing an SVG file.")
    svg_code = out_path.read_text(encoding="utf-8")
    root = ElementTree.fromstring(svg_code)
    elem_count = sum(1 for _ in root.iter())
    size_kb = len(svg_code.encode("utf-8")) / 1024.0
    log(f"Done in {time.monotonic() - t0:.1f}s — saved {out_path.name} ({size_kb:.1f} KB, {elem_count} XML elements).")
    return SvgResult(
        svg_path=out_path,
        svg_code=svg_code,
        size_kb=size_kb,
        element_count=elem_count,
        source_size=(w, h),
    )
