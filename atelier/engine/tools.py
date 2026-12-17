"""Outils PyTorch installés à la demande (profondeur, détourage, image → prompt).

Installation et exécution en sous-process (Python embarqué), pour ne pas
verrouiller les DLL de torch dans le process Gradio.
"""
from __future__ import annotations

from ..processes import close_worker

import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from PIL import Image

from .. import hardware, settings

TOOLS_DIR = settings.ROOT / "tools_repo"
DEPTH_MODEL_DIR = TOOLS_DIR / "depth" / "model"
BG_MODEL_DIR = TOOLS_DIR / "bg" / "model"
SAM_MODEL_DIR = TOOLS_DIR / "sam" / "model"
DESCRIBE_MODEL_DIR = TOOLS_DIR / "describe" / "model"

BG_DEFAULT_VARIANT = "hr-matting"
BG_VARIANTS: dict[str, dict[str, str]] = {
    "hr-matting": {
        "repo": "ZhengPeng7/BiRefNet_HR-matting",
        "revision": "5d6b6f8adcb5b417c871b1d84ceaae9871355b7f",
        "subdir": "model_hr_matting",
        "label": "BiRefNet HR Matting · 2048 px (best for 8K · soft hair & edges)",
    },
    "dynamic-matting": {
        "repo": "ZhengPeng7/BiRefNet_dynamic-matting",
        "revision": "074df545be87034e74a96bf71566ecbbc4c15f0a",
        "subdir": "model_dynamic_matting",
        "label": "BiRefNet Dynamic Matting · aspect-preserving up to 3072 px",
    },
    "hr-general": {
        "repo": "ZhengPeng7/BiRefNet_HR",
        "revision": "a7a562f6fd16021180f2f4348f4de003a2d3d1e1",
        "subdir": "model_hr_general",
        "label": "BiRefNet HR General · 2048 px (crisp hard edges / products)",
    },
    "standard": {
        "repo": "ZhengPeng7/BiRefNet",
        "revision": "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4",
        "subdir": "model",
        "label": "BiRefNet Standard · 1024 px (legacy fast)",
    },
}
BG_RESOLUTIONS: tuple[tuple[str, str], ...] = (
    ("Auto (2048 px HR · up to 2560 px dynamic)", "auto"),
    ("2048 px (native HR · fast)", "2048"),
    ("2560 px (ultra-HR · recommended for 8192 px)", "2560"),
    ("3072 px (max-HR · 8K detail · auto OOM fallback)", "3072"),
    ("1024 px (fast draft)", "1024"),
)

_IMG_EXT = (".png", ".jpg", ".jpeg", ".webp")

# Registre des sous-process d'outils en cours (pour le bouton « Annuler »).
_ACTIVE: set[subprocess.Popen] = set()
_LOCK = threading.Lock()
_CANCELLED = False


def cancel() -> str:
    """Termine le(s) sous-process d'outil en cours (upscale, etc.)."""
    global _CANCELLED
    with _LOCK:
        procs = list(_ACTIVE)
    if not procs:
        return "No task running."
    _CANCELLED = True
    for p in procs:
        try:
            p.terminate()
        except Exception:  # noqa: BLE001
            pass
    return "⏹️ Task cancelled."


class ToolError(RuntimeError):
    pass


def _model_present(model_dir: Path) -> bool:
    if not model_dir.is_dir():
        return False
    return any(model_dir.rglob("*.safetensors")) or any(model_dir.rglob("*.bin"))


def depth_is_installed() -> bool:
    return (
        _model_present(DEPTH_MODEL_DIR)
        and (TOOLS_DIR / "depth" / "source" / "src" / "depth_anything_3" / "__init__.py").is_file()
    )


def bg_model_dir(variant: str = BG_DEFAULT_VARIANT) -> Path:
    spec = BG_VARIANTS.get(variant) or BG_VARIANTS[BG_DEFAULT_VARIANT]
    if spec["subdir"] == "model":
        return BG_MODEL_DIR
    return BG_MODEL_DIR.parent / spec["subdir"]


def bg_is_installed(variant: str | None = None) -> bool:
    if variant is not None:
        return _model_present(bg_model_dir(variant))
    return any(_model_present(bg_model_dir(key)) for key in BG_VARIANTS)


def bg_preferred_variant() -> str:
    for key in BG_VARIANTS:
        if bg_is_installed(key):
            return key
    return BG_DEFAULT_VARIANT


def sam_is_installed(backend="sam") -> bool:
    if backend == "sam2":
        from .. import addons
        return addons.ready("sam2")
    if backend != "sam":
        raise ValueError("Choose SAM or SAM 2.1.")
    return _model_present(SAM_MODEL_DIR)


def describe_is_installed() -> bool:
    return _model_present(DESCRIBE_MODEL_DIR)


def _install_stream(tool: str, *extra_args: str):
    """Installe un outil (depth|bg) en streamant le journal (pour l'UI)."""
    setup = settings.ROOT / "scripts" / "setup_tools.py"
    cmd = [sys.executable, str(setup), tool, *extra_args]
    buf: list[str] = [f"$ {' '.join(cmd)}", ""]
    yield "\n".join(buf)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, cwd=str(settings.ROOT),
                            env=settings.child_env(),
                            encoding="utf-8", errors="replace")
    assert proc.stdout is not None
    for line in proc.stdout:
        buf.append(line.rstrip("\n"))
        yield "\n".join(buf[-500:])
    code = proc.wait()
    buf.append("")
    buf.append("✅ Installation complete." if code == 0
               else f"❌ Failed (code {code}). See the log above.")
    yield "\n".join(buf[-500:])


def install_depth_stream():
    yield from _install_stream("depth")


def install_bg_stream(variant: str = BG_DEFAULT_VARIANT):
    yield from _install_stream("bg", "--variant", variant)


def install_sam_stream():
    yield from _install_stream("sam")


def install_describe_stream():
    yield from _install_stream("describe")


def _gen_gpu_index() -> int | None:
    """GPU de GÉNÉRATION d'images (Flux/Krea, depth/bg/SAM).
    Jamais le GPU secondaire dédié au texte."""
    return settings.generation_gpu_index(settings.load_prefs())


def _text_gpu_index() -> int | None:
    """GPU pour Image → prompt. GPU secondaire si défini
    (ex. 1080 Ti), sinon le GPU de génération."""
    prefs = settings.load_prefs()
    index = prefs.get("text_gpu_index")
    if index is not None:
        cards = hardware.detect_gpus()
        if not cards or any(g.index == index for g in cards):
            return index
    return settings.generation_gpu_index(prefs)


def _to_src(image: Image.Image | str | Path, prefix: str) -> Path:
    settings.ensure_dirs()
    if isinstance(image, (str, Path)):
        return Path(image)
    src = settings.TMP_DIR / f"{prefix}_src_{int(time.time()*1000)}.png"
    image.save(src)
    return src


def _run_tool(cmd: list[str], log: Callable[[str], None] | None,
              err_msg: str, gpu_index: int | None = None,
              cwd: Path | None = None, env: dict | None = None) -> None:
    global _CANCELLED
    run_env = env if env is not None else settings.child_env(gpu_index)
    if log:
        log("$ " + " ".join(cmd))
    _CANCELLED = False
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1,
                            cwd=str(cwd or settings.ROOT), env=run_env,
                            encoding="utf-8", errors="replace")
    with _LOCK:
        _ACTIVE.add(proc)
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if log:
                log(line.rstrip("\n"))
        code = proc.wait()
    finally:
        try:
            close_worker(proc)
        finally:
            with _LOCK:
                _ACTIVE.discard(proc)
    if _CANCELLED:
        raise ToolError("Cancelled by the user.")
    if code != 0:
        raise ToolError(err_msg)


def _collect(out_dir: Path, final_prefix: str, stamp: str) -> Path:
    produced = sorted(p for p in out_dir.rglob("*") if p.suffix.lower() in _IMG_EXT)
    if not produced:
        raise ToolError("No image produced (see the log).")
    final = settings.OUTPUT_DIR / f"{final_prefix}-{stamp}.png"
    Image.open(produced[0]).save(final)  # conserve l'alpha (RGBA) si présent
    return final


def depth_map(image, log: Callable[[str], None] | None = None) -> Path:
    if not depth_is_installed():
        raise ToolError("The depth tool is not installed (“Install” button in "
                        "the Toolkit).")
    src = _to_src(image, "depth")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = settings.TMP_DIR / f"depth_out_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = settings.ROOT / "scripts" / "tools" / "run_depth.py"
    cmd = [sys.executable, str(runner), "--model-dir", str(DEPTH_MODEL_DIR),
           "--input", str(src), "--output-dir", str(out_dir)]
    _run_tool(cmd, log, "Depth estimation failed (see the log).",
              gpu_index=_gen_gpu_index())
    return _collect(out_dir, "depth", stamp)


# --------------------------------------------------------------------------- #
def modern_upscale(image, model_name: str,
                   log: Callable[[str], None] | None = None) -> Path:
    """Agrandissement par un modèle MODERNE (DAT, SPAN, PLKSR…) via spandrel.

    Aucune diffusion, aucun prompt, aucune graine : la même image donne
    toujours exactement le même résultat. C'est ce qui le distingue des
    upscales génératifs, dont « l'effet peinture » n'est pas un défaut de
    réglage mais leur fonctionnement même.

    Le facteur vient du MODÈLE, pas d'une cible : on ne redimensionne jamais
    après coup pour tomber juste. Un ×4 réduit ensuite à ×3 est propre (c'est
    du suréchantillonnage) ; un ×2 étiré jusqu'à ×3 est exactement
    l'interpolation qu'on cherche à fuir.
    """
    from .. import registry
    weights = registry.upscaler_path(model_name)
    if weights is None:
        raise ToolError(f"Upscaler not found: “{model_name}”.")
    src = _to_src(image, "upscale")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = settings.TMP_DIR / f"upscale_out_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"upscale-{stamp}.png"
    runner = settings.ROOT / "scripts" / "tools" / "run_spandrel.py"
    cmd = [sys.executable, str(runner), "--model", str(weights),
           "--input", str(src), "--output", str(out)]
    _run_tool(cmd, log, "The upscale failed (see the log).",
              gpu_index=_gen_gpu_index())
    if not out.is_file():
        raise ToolError("The upscale produced no image (see the log).")
    final = settings.OUTPUT_DIR / out.name
    out.replace(final)
    return final


def bg_remove_with_mask(
    image,
    log: Callable[[str], None] | None = None,
    *,
    variant: str = "auto",
    resolution: str = "auto",
    edge_refine: bool = True,
    decontaminate: bool = True,
    save_mask: bool = True,
) -> tuple[Path, Path | None]:
    """Run BiRefNet HR / Dynamic / Standard cutout and return (rgba_path, optional_mask_path)."""
    chosen = bg_preferred_variant() if variant == "auto" else variant
    if chosen not in BG_VARIANTS:
        raise ToolError(f"Unknown background removal model: {chosen}")
    model_dir = bg_model_dir(chosen)
    if not _model_present(model_dir):
        if variant == "auto" and bg_is_installed():
            chosen = bg_preferred_variant()
            model_dir = bg_model_dir(chosen)
        else:
            label = BG_VARIANTS[chosen]["label"]
            raise ToolError(f"{label} is not installed (“Install” button in the Toolkit).")
    src = _to_src(image, "nobg")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = settings.TMP_DIR / f"nobg_out_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = settings.ROOT / "scripts" / "tools" / "run_rembg.py"
    cmd = [
        sys.executable, str(runner),
        "--model-dir", str(model_dir),
        "--input", str(src),
        "--output-dir", str(out_dir),
        "--variant", chosen,
        "--resolution", str(resolution),
        "--edge-refine" if edge_refine else "--no-edge-refine",
        "--decontaminate" if decontaminate else "--no-decontaminate",
    ]
    if save_mask:
        cmd.append("--save-mask")
    _run_tool(cmd, log, "Background removal failed (see the log).",
              gpu_index=_gen_gpu_index())

    # Move the lossless PNG directly instead of decoding + re-encoding 8K images in PIL.
    cutouts = sorted(out_dir.glob("*_nobg.png")) or sorted(
        p for p in out_dir.rglob("*") if p.suffix.lower() in _IMG_EXT and not p.stem.endswith("_mask")
    )
    if not cutouts:
        raise ToolError("No image produced (see the log).")
    settings.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    final = settings.OUTPUT_DIR / f"nobg-{stamp}.png"
    shutil.move(str(cutouts[0]), str(final))

    mask_final: Path | None = None
    masks = sorted(out_dir.glob("*_mask.png"))
    if masks:
        mask_final = settings.OUTPUT_DIR / f"nobg-{stamp}_mask.png"
        shutil.move(str(masks[0]), str(mask_final))
    return final, mask_final


def bg_remove(
    image,
    log: Callable[[str], None] | None = None,
    *,
    variant: str = "auto",
    resolution: str = "auto",
    edge_refine: bool = True,
    decontaminate: bool = True,
) -> Path:
    cutout, _ = bg_remove_with_mask(
        image,
        log=log,
        variant=variant,
        resolution=resolution,
        edge_refine=edge_refine,
        decontaminate=decontaminate,
        save_mask=False,
    )
    return cutout


def sam_segment(image, x: int, y: int,
                log: Callable[[str], None] | None = None, *, backend="sam") -> tuple[Path, Path | None]:
    """Segment Anything au point (x, y). Renvoie (découpage PNG transparent,
    aperçu overlay) — l'overlay montre la zone sélectionnée en surbrillance."""
    if not sam_is_installed(backend):
        raise ToolError("Segment Anything is not installed (“Install” button "
                        "in the Toolkit).")
    src = _to_src(image, "sam")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = settings.TMP_DIR / f"sam_out_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    overlay = settings.TMP_DIR / f"sam_overlay_{stamp}.png"
    runner = settings.ROOT / "scripts" / "tools" / "run_sam.py"
    from .. import addons
    py = addons.python("sam2") if backend == "sam2" else sys.executable
    model_dir = addons.root("sam2") / "model" if backend == "sam2" else SAM_MODEL_DIR
    cmd = [str(py), str(runner), "--model-dir", str(model_dir), "--backend", backend,
           "--input", str(src), "--output-dir", str(out_dir),
           "--x", str(int(x)), "--y", str(int(y)),
           "--overlay-path", str(overlay)]
    _run_tool(cmd, log, "Segmentation failed (see the log).",
              gpu_index=_gen_gpu_index())
    return _collect(out_dir, "sam", stamp), (overlay if overlay.exists() else None)


DESCRIBE_MODES = ("full", "style", "plain")


def image_to_prompt(image, mode: str = "full", variants: int = 1,
                    log: Callable[[str], None] | None = None) -> list[str]:
    """Lit une image et en écrit un PROMPT (pas une légende).

    Tourne en sous-process, comme l'améliorateur : le modèle est chargé puis
    déchargé, donc rien ne reste en VRAM pendant la génération sd.cpp. Et comme
    l'améliorateur, c'est du TEXTE : il part sur le GPU dédié au texte quand il
    y en a un (la 1080 Ti, par exemple), ce qui laisse la carte de génération
    tranquille.
    """
    if not describe_is_installed():
        raise ToolError("The “Image → prompt” module is not installed "
                        "(install button in its own tab).")
    src = _to_src(image, "describe")
    settings.ensure_dirs()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_file = settings.TMP_DIR / f"describe_{stamp}.json"
    runner = settings.ROOT / "scripts" / "tools" / "run_describe.py"
    cmd = [sys.executable, str(runner), "--model-dir", str(DESCRIBE_MODEL_DIR),
           "--image", str(src), "--output", str(out_file),
           "--mode", mode if mode in DESCRIBE_MODES else "full",
           "--variants", str(max(1, min(4, int(variants or 1))))]
    _run_tool(cmd, log, "Reading the image failed (see the log).",
              gpu_index=_text_gpu_index())
    try:
        raw = out_file.read_text(encoding="utf-8").strip()
    except OSError:
        raw = ""
    out: list[str] = []
    if raw:
        try:
            out = [str(x).strip() for x in json.loads(raw) if str(x).strip()]
        except (ValueError, TypeError):
            out = [raw]
    if not out:
        raise ToolError("The model returned no text (see the log).")
    return out
