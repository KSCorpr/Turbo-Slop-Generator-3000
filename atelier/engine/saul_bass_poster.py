"""1950s Saul Bass Cinema Poster restyling engine restricted to native image-editing models.

Curates ONLY Turbo-Slop-Generator's native full-reference image-editing models
(`qwen-image-2.1-turbo`, `minimax-h3-image`, `flux2-klein-9b`, `fibo2-edit-turbo`,
`fibo2-dev`), pairing each architecture with its tailored prompt structure,
negative prompt (where supported), sampling recipe, and aspect-preserving poster canvas.
"""
from __future__ import annotations

import math
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps

from .. import h3_image_fidelity, registry, settings
from . import generate as gen_engine

# Strictly native full image-editing models (`edit: full` in config/models.yaml).
EDIT_MODEL_IDS: tuple[str, ...] = (
    "qwen-image-2.1-turbo",
    "minimax-h3-image",
    "ideogram-4.6-dev",
    "flux2-klein-9b",
    "fibo2-edit-turbo",
    "fibo2-dev",
)


@dataclass(frozen=True)
class BassPalette:
    key: str
    label: str
    colors_short: str
    colors_detailed: str


PALETTES: dict[str, BassPalette] = {
    "vermilion": BassPalette(
        key="vermilion",
        label="Classic Vermilion & Charcoal (Vertigo / Anatomy of a Murder)",
        colors_short="vermilion orange-red, warm bone cream, and matte charcoal black",
        colors_detailed=(
            "strictly limited 3-color 1950s silkscreen palette of bold vermilion orange-red, "
            "warm off-white bone paper stock, and deep matte charcoal black"
        ),
    ),
    "golden_arm": BassPalette(
        key="golden_arm",
        label="Ochre Gold & Ink (The Man with the Golden Arm)",
        colors_short="mustard ochre gold, stark paper white, and heavy pitch black",
        colors_detailed=(
            "strictly limited 3-color mid-century print palette of bold mustard ochre gold, "
            "aged ivory paper white, and dense matte India-ink black"
        ),
    ),
    "cobalt_tangerine": BassPalette(
        key="cobalt_tangerine",
        label="Cobalt & Tangerine (Bonjour Tristesse / Exodus)",
        colors_short="deep cobalt blue, burnt tangerine orange, warm cream, and ink black",
        colors_detailed=(
            "strictly limited mid-century screenprint palette of deep cobalt blue, "
            "burnt tangerine orange, warm cream paper stock, and flat carbon black"
        ),
    ),
}

PALETTE_CHOICES: tuple[tuple[str, str], ...] = tuple(
    (p.label, p.key) for p in PALETTES.values()
)

ASPECT_MODES: tuple[tuple[str, str], ...] = (
    ("Match uploaded poster aspect ratio (recommended)", "match_poster"),
    ("Classic Cinema One-Sheet (2:3 vertical)", "poster_2_3"),
    ("Square album / key art (1:1)", "square_1_1"),
)


@dataclass(frozen=True)
class ModelEditRecipe:
    model_id: str
    steps: int
    cfg_scale: float
    sampler: str
    scheduler: str
    supports_negative: bool
    target_pixels: int
    max_pixels: int
    size_multiple: int
    prompt_template: str
    negative: str
    tip: str


RECIPES: dict[str, ModelEditRecipe] = {
    "qwen-image-2.1-turbo": ModelEditRecipe(
        model_id="qwen-image-2.1-turbo",
        steps=8,
        cfg_scale=1.0,
        sampler="euler",
        scheduler="auto",
        supports_negative=False,
        target_pixels=1_048_576,
        max_pixels=1_450_000,
        size_multiple=16,
        prompt_template=(
            "Transform this poster into an authentic 1950s cinema poster designed in the iconic "
            "graphic style of Saul Bass. Keep the main subject, symbolic silhouette, and exact "
            "title text from the original poster, but completely redraw the entire image as flat "
            "hand-cut construction paper shapes, jagged geometric cutouts, and stark minimalist "
            "silhouettes with bold negative space. Use a {colors_detailed}. Re-letter the poster "
            "title in asymmetric, hand-cut jagged mid-century Saul Bass display typography with a "
            "classic condensed 1950s movie billing credits block at the bottom. Flat matte "
            "silkscreen lithograph ink, slight off-register print edges, and subtle vintage matte "
            "paper grain; no photorealism, no 3D shading, and no smooth digital gradients."
        ),
        negative="",
        tip=(
            "**Qwen Image 2.1 Turbo** (Qwen3-VL · 8 steps, Euler, CFG 1.0) excels at imperative "
            "poster transformations and preserving/re-lettering the original poster title cleanly."
        ),
    ),
    "minimax-h3-image": ModelEditRecipe(
        model_id="minimax-h3-image",
        steps=6,
        cfg_scale=1.0,
        sampler="lcm",
        scheduler="auto",
        supports_negative=False,
        target_pixels=4_194_304,
        max_pixels=4_600_000,
        size_multiple=32,
        prompt_template=(
            "Reimagine this movie poster as an authentic 1950s Hollywood theatrical one-sheet "
            "created by graphic designer Saul Bass. Distill the poster's central figures, key "
            "objects, and dramatic tension into stark, iconic minimalist silhouettes and sharp "
            "hand-cut paper geometric blocks arranged with dynamic mid-century asymmetry and "
            "generous flat negative space. Render the entire poster in a {colors_detailed}, "
            "printed as flat matte screen-printed gouache planes with crisp hand-cut edges and "
            "subtle offset-lithograph misregistration. Preserve the original poster's title wording "
            "and cast credits, re-typesetting the title in erratic, angular hand-cut Saul Bass "
            "sans-serif display lettering paired with a clean condensed 1950s billing block along "
            "the lower edge. Finish with authentic aged matte poster-paper grain and dry ink "
            "texture; completely remove photographic rendering, smooth airbrush gradients, glossy "
            "3D lighting, and modern CGI polish."
        ),
        negative="",
        tip=(
            "**MiniMax H3 Image** (native 4 MP · 6 steps, LCM, CFG 1.0) produces crisp high-res "
            "theatrical posters with rich lithograph paper texture. Enable **Reference Fidelity LoRA** "
            "(if installed) to lock layout & subject identity even tighter."
        ),
    ),
    "flux2-klein-9b": ModelEditRecipe(
        model_id="flux2-klein-9b",
        steps=4,
        cfg_scale=1.0,
        sampler="euler",
        scheduler="auto",
        supports_negative=False,
        target_pixels=1_048_576,
        max_pixels=1_450_000,
        size_multiple=16,
        prompt_template=(
            "Transform the reference poster into a vintage 1950s Saul Bass cinema poster. "
            "Reduce the main subject and scene into bold, flat hand-cut paper silhouettes and "
            "sharp angular geometric shapes with stark negative space. Flat 1950s silkscreen "
            "palette of {colors_short}, pure flat ink fills with zero gradients or photorealistic "
            "shading. Keep the original title text and style it in quirky, jagged hand-cut Saul "
            "Bass mid-century sans-serif typography with condensed 1950s movie credits at the "
            "bottom. Aged matte lithograph poster print on textured off-white paper."
        ),
        negative="",
        tip=(
            "**Flux.2 Klein 9B** (4 steps, Euler, CFG 1.0) is the fastest editor and follows "
            "short, punchy, concrete graphic-design directives best."
        ),
    ),
    "fibo2-edit-turbo": ModelEditRecipe(
        model_id="fibo2-edit-turbo",
        steps=6,
        cfg_scale=1.3,
        sampler="euler",
        scheduler="auto",
        supports_negative=True,
        target_pixels=1_048_576,
        max_pixels=1_250_000,
        size_multiple=16,
        prompt_template=(
            "Restyle this entire poster into a vintage 1950s theatrical film poster in the iconic "
            "graphic design style of Saul Bass. Convert all photographic subjects, props, and "
            "backgrounds into flat, minimalist hand-cut paper silhouettes and sharp irregular "
            "geometric shapes with dramatic mid-century negative space. Apply a {colors_detailed} "
            "with completely flat matte screenprint ink blocks and slight lithograph grain. "
            "Preserve the original poster title and billing layout, redrawing the title in angular "
            "hand-cut Saul Bass sans-serif lettering with classic condensed 1950s movie credits "
            "at the bottom."
        ),
        negative=(
            "photorealistic, photograph, 3D render, CGI, smooth gradients, airbrush shading, "
            "soft studio lighting, glossy reflections, lens flare, bevels, metallic 3D text, "
            "modern blockbuster collage, painterly brushwork, blurred edges"
        ),
        tip=(
            "**Fibo 2.0 Edit Turbo** (6 steps, Euler, CFG 1.3 + negative prompt) stays faithful "
            "to the poster's structure while its negative prompt actively suppresses photorealism "
            "and 3D gradients."
        ),
    ),
    "fibo2-dev": ModelEditRecipe(
        model_id="fibo2-dev",
        steps=20,
        cfg_scale=5.0,
        sampler="euler",
        scheduler="auto",
        supports_negative=True,
        target_pixels=1_048_576,
        max_pixels=1_250_000,
        size_multiple=16,
        prompt_template=(
            "Style transformation of the reference poster into an authentic 1950s Saul Bass "
            "cinema one-sheet poster.\n"
            "Composition & Abstraction: Preserve the core subject, iconic motif, and overall "
            "hierarchy of the input poster, translating every figure and object into bold "
            "minimalist cut-paper silhouettes, jagged geometric blocks, and dynamic asymmetric "
            "negative space.\n"
            "Color Palette: Use a {colors_detailed}, strictly flat matte solid ink areas with no "
            "tonal gradients.\n"
            "Typography & Credits: Keep the original title wording and render it in irregular, "
            "angular hand-cut mid-century Saul Bass display lettering, accompanied by a clean "
            "condensed 1950s theatrical billing block at the bottom.\n"
            "Print Finish: Vintage 1950s offset lithograph / silkscreen poster on lightly aged "
            "matte paper stock with subtle ink registration character and fine paper grain."
        ),
        negative=(
            "photorealism, photography, 3D CGI, soft gradients, realistic skin shading, "
            "glossy highlights, modern digital movie poster, floating heads, lens flare, "
            "metallic beveled letters, neon glow, painterly oil texture"
        ),
        tip=(
            "**Fibo 2.0 Dev** (20 steps, Euler, CFG 5.0 + negative prompt) shines with structured "
            "art-direction briefs and gives strong CFG adherence to Saul Bass's flat graphic codes."
        ),
    ),
    "ideogram-4.6-dev": ModelEditRecipe(
        model_id="ideogram-4.6-dev",
        steps=12,
        cfg_scale=1.0,
        sampler="euler",
        scheduler="auto",
        supports_negative=False,
        target_pixels=1_048_576,
        max_pixels=1_500_000,
        size_multiple=16,
        prompt_template=(
            "Reimagine this reference movie poster as a genuine 1950s Saul Bass mid-century "
            "theatrical one-sheet poster. Preserve the main visual concept, key figure or symbol, "
            "and exact original title text from the reference, completely abstracting the artwork "
            "into stark hand-cut construction paper silhouettes, angular geometric blocks, and "
            "high-impact asymmetric negative space. Render exclusively in a {colors_detailed} with "
            "flat solid matte silkscreen ink fields and zero photorealistic shading, zero 3D bevels, "
            "and zero smooth gradients. Set the exact movie title in iconic jagged, irregular hand-cut "
            "Saul Bass 1950s display typography with a crisp condensed theatrical billing credits block "
            "at the bottom, printed on matte vintage poster stock with subtle off-register lithograph "
            "edges and light paper grain."
        ),
        negative="",
        tip=(
            "**Ideogram 4.6 Dev** (12 steps, Euler, logit-normal, CFG 1.0) excels at crisp poster "
            "typography, geometric layout, and faithful title preservation in graphic restyling "
            "(requires sd.cpp build 1217+)."
        ),
    ),
}


def available_edit_models(prefs: dict | None = None) -> list:
    """Return ONLY the native full image-editing BaseModel definitions in curated order."""
    prefs = prefs if prefs is not None else settings.load_prefs()
    by_id = {m.id: m for m in registry.load_base_models(prefs)}
    return [by_id[mid] for mid in EDIT_MODEL_IDS if mid in by_id]


def model_choices(prefs: dict | None = None) -> tuple[list[tuple[str, str]], str]:
    """Build dropdown choices showing ONLY native image-editing models, defaulting to first installed."""
    prefs = prefs if prefs is not None else settings.load_prefs()
    choices: list[tuple[str, str]] = []
    first_ready: str | None = None
    models = available_edit_models(prefs)
    for m in models:
        is_ready = registry.model_is_ready(m)
        if is_ready and first_ready is None:
            first_ready = m.id
        badge = "" if is_ready else " (not installed)"
        choices.append((f"{m.name}{badge}", m.id))
    default_id = first_ready or (models[0].id if models else EDIT_MODEL_IDS[0])
    return choices, default_id


def ideal_prompt(model_id: str, palette_key: str = "vermilion") -> tuple[str, str]:
    """Return the tailored (prompt, negative_prompt) for the given editing model & Saul Bass palette."""
    recipe = RECIPES.get(model_id, RECIPES[EDIT_MODEL_IDS[0]])
    palette = PALETTES.get(palette_key, PALETTES["vermilion"])
    text = recipe.prompt_template.format(
        colors_short=palette.colors_short,
        colors_detailed=palette.colors_detailed,
    )
    return text, recipe.negative


def target_dimensions(
    source_size: tuple[int, int] | None,
    model_id: str,
    aspect_mode: str = "match_poster",
) -> tuple[int, int]:
    """Compute aligned poster canvas dimensions preserving aspect ratio within each model's sweet spot."""
    recipe = RECIPES.get(model_id, RECIPES[EDIT_MODEL_IDS[0]])
    mult = recipe.size_multiple

    if aspect_mode == "poster_2_3":
        ratio = 2.0 / 3.0
    elif aspect_mode == "square_1_1":
        ratio = 1.0
    elif source_size and source_size[0] > 0 and source_size[1] > 0:
        ratio = max(0.35, min(2.85, float(source_size[0]) / float(source_size[1])))
    else:
        ratio = 2.0 / 3.0

    area = float(recipe.target_pixels)
    w = math.sqrt(area * ratio)
    h = math.sqrt(area / ratio)

    def _align(val: float) -> int:
        return max(mult * 16, int(round(val / mult)) * mult)

    tw, th = _align(w), _align(h)
    while (tw * th) > recipe.max_pixels and max(tw, th) > mult * 16:
        if tw >= th:
            tw -= mult
        else:
            th -= mult
    return tw, th


def transform_poster(
    image: Image.Image | str | Path,
    *,
    model_id: str,
    palette_key: str = "vermilion",
    prompt: str | None = None,
    negative: str | None = None,
    aspect_mode: str = "match_poster",
    steps: int | None = None,
    cfg_scale: float | None = None,
    sampler: str | None = None,
    scheduler: str | None = None,
    seed: int = -1,
    use_h3_fidelity_lora: bool = False,
    log: Callable[[str], None] = print,
) -> tuple[Path, int, tuple[int, int]]:
    """Run the selected native image-editing model on the uploaded poster."""
    if model_id not in RECIPES:
        raise ValueError(f"Unsupported editing model for Saul Bass Poster Studio: {model_id}")
    if image is None:
        raise ValueError("Upload a movie poster image first.")

    prefs = settings.load_prefs()
    model = registry.get_base_model(model_id, prefs)
    if model is None or not registry.model_is_ready(model):
        name = model.name if model else model_id
        raise RuntimeError(
            f"{name} is not installed yet. Download it in the Models tab or pick an installed editing model."
        )

    recipe = RECIPES[model_id]
    default_prompt, default_neg = ideal_prompt(model_id, palette_key)
    eff_prompt = (prompt or "").strip() or default_prompt
    eff_neg = (negative or "").strip() if negative is not None else default_neg
    eff_steps = max(1, int(steps if steps is not None else recipe.steps))
    eff_cfg = max(1.0, float(cfg_scale if cfg_scale is not None else recipe.cfg_scale))
    eff_sampler = (sampler or recipe.sampler).strip() or recipe.sampler
    eff_sched = (scheduler or recipe.scheduler).strip() or recipe.scheduler
    eff_seed = int(seed) if seed is not None and int(seed) >= 0 else random.randint(1, 2_147_483_647)

    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            rgb = ImageOps.exif_transpose(opened).convert("RGB")
    else:
        rgb = ImageOps.exif_transpose(image).convert("RGB")

    tw, th = target_dimensions(rgb.size, model_id, aspect_mode=aspect_mode)
    settings.ensure_dirs()

    h3_fid = bool(use_h3_fidelity_lora and model_id == "minimax-h3-image")
    if h3_fid and not h3_image_fidelity.ready():
        raise RuntimeError(
            "MiniMax H3 Image · Reference Fidelity LoRA is not installed yet. "
            "Uncheck the LoRA toggle or download it from Models."
        )

    log(
        f"Saul Bass 1950s Poster · {model.name} · canvas {tw}×{th} px · "
        f"{eff_steps} steps, CFG {eff_cfg:g}, {eff_sampler}/{eff_sched}, seed {eff_seed}"
    )

    with tempfile.TemporaryDirectory(prefix="saul-bass-poster-", dir=str(settings.TMP_DIR)) as tmp:
        ref_path = Path(tmp) / "poster_ref.png"
        rgb.save(ref_path, format="PNG")
        outputs = gen_engine.generate(
            model_id=model_id,
            prompt=eff_prompt,
            negative=eff_neg if (recipe.supports_negative and eff_cfg > 1.0) else "",
            steps=eff_steps,
            cfg_scale=eff_cfg,
            width=tw,
            height=th,
            seed=eff_seed,
            batch_count=1,
            sampler=eff_sampler,
            schedule=eff_sched,
            ref_image=[ref_path],
            h3_image_fidelity=h3_fid,
            log=log,
        )

    if not outputs:
        raise RuntimeError(f"{model.name} finished without producing an output image.")
    return outputs[0], eff_seed, (tw, th)
