"""Artist-facing stills. Sampling, sidecars and GPU placement stay in the shared engine."""
from __future__ import annotations

import random
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from .. import downloader, model_catalog, registry, settings, transfers
from . import generate, sdcpp


MODELS = {
    "flux2-klein-4b": "Flux.2 Klein 4B · Sketch & edit",
    "flux2-klein-9b": "Flux.2 Klein 9B · Detail",
    "qwen-image-2.1-turbo": "Qwen Image 2.1 · Reference edit",
    "ideogram-4.6-dev": "Ideogram 4.6 · Typography",
    "krea2-realism": "Krea 2 Realism · Photography",
    "krea2-turbo": "Krea 2 Turbo · Concepts",
    "minimax-h3-image": "MiniMax H3 Image · Large canvas",
}
LOOKS = {
    "none": ("As written", ""),
    "arch": ("Architectural photo", "Architectural photography, corrected verticals, human scale, "
             "soft lateral daylight, finely resolved materials and natural reflections."),
    "product": ("Product lighting", "Precision product photograph, seamless studio sweep, "
                "large softbox reflections and controlled rim lighting."),
    "film": ("35 mm film", "Cinematic still on 35 mm film, fine grain, gentle highlight roll-off, "
             "natural skin tones, strong separation of foreground and background."),
    "poster": ("Mid-century poster", "Mid-century screen-printed poster, asymmetric paper cutouts, "
               "bold silhouettes, a limited ink palette and an uncluttered negative space."),
    "concept": ("Concept art", "Painterly environment concept art, clear value groups, "
                "readable silhouettes and atmospheric depth."),
    "clay": ("Clay render", "Matte neutral clay maquette, ambient occlusion, soft directional "
             "studio lighting, precise bevels and clear form shadows."),
}
SIZES = {
    "draft": {"wide": (1024, 576), "portrait": (576, 1024), "square": (768, 768)},
    "finish": {"wide": (1536, 864), "portrait": (864, 1536), "square": (1024, 1024)},
}


def model_for(key):
    if key not in MODELS:
        raise ValueError("Choose a Studio image model.")
    return registry.get_base_model(key, settings.load_prefs())


def default_model():
    return next((key for key in MODELS if registry.model_is_ready(model_for(key))), next(iter(MODELS)))


def install_image(key, log):
    model = model_for(key)
    job = model_catalog.JOB
    with job.session(), transfers.cancel_scope(job.check):
        for msg in downloader.download_model(model, log=log):
            log(msg)
        job.check()
        if not registry.model_is_ready(model):
            raise ValueError("Image weights incomplete. See the download log and retry to resume.")


def brief(text, look):
    if not (text or "").strip():
        raise ValueError("Describe an image or the edit you want.")
    if look not in LOOKS:
        raise ValueError("Choose an art direction.")
    return " ".join(filter(None, (text.strip(), LOOKS[look][1])))


def _sheet(paths, seed):
    """Four proof frames on a single PNG, leaving the full originals intact."""
    side = 640
    sheet = Image.new("RGB", (side * 2, (side + 28) * 2), "#181b1d")
    draw = ImageDraw.Draw(sheet)
    for i, path in enumerate(paths):
        x, y = (i % 2) * side, (i // 2) * (side + 28)
        with Image.open(path) as raw:
            thumb = ImageOps.contain(raw.convert("RGB"), (side-16, side-16), Image.Resampling.LANCZOS)
            sheet.paste(thumb, (x + (side-thumb.width)//2, y + (side-thumb.height)//2))
        draw.text((x+12, y+side), f"{i+1:02d}   /   SEED {seed+i}", fill="#f3f0e9")
    dest = sdcpp.unique_output("proof")
    sheet.save(dest)
    return dest


def render(prompt, start, aspect, quality, key, look, count, seed, log=print, *, preview_path=None):
    if aspect not in SIZES.get(quality, {}) or count not in (1, 4):
        raise ValueError("Choose a canvas and one or four variations.")
    prompt = brief(prompt, look)
    model = model_for(key)
    if not registry.model_is_ready(model):
        raise ValueError(f"Install {model.name} first.")
    seed = int(seed) if seed is not None and seed >= 0 else random.randrange(2**31 - 4)
    width, height = SIZES[quality][aspect]
    defaults = model.defaults
    settings.ensure_dirs()
    inputs = {}
    with tempfile.TemporaryDirectory(dir=settings.TMP_DIR, prefix="studio-") as directory:
        if start:
            source = Path(directory) / "reference.png"
            with Image.open(start) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
                if defaults.get("edit") == "full":
                    image.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
                    inputs["ref_image"] = source
                else:
                    image = ImageOps.fit(image, (width, height), Image.Resampling.LANCZOS)
                    inputs.update(init_image=source, strength=0.6)
                image.save(source)
        paths = generate.generate(
            model_id=key, prompt=prompt, negative="", cfg_scale=float(defaults["cfg_scale"]),
            steps=int(defaults["steps"]), sampler=defaults["sampler"],
            schedule=defaults.get("scheduler", "auto"), flow_shift=float(defaults.get("flow_shift") or 0),
            width=width, height=height, seed=seed, batch_count=int(count),
            save_prompt=True, preview_path=preview_path, log=log, **inputs)
    if not paths or not all(Path(p).is_file() for p in paths):
        raise sdcpp.EngineError("The engine returned no usable image. Check the log.")
    sheet = _sheet(paths, seed) if len(paths) == 4 else None
    return [str(p) for p in paths], sheet, seed
