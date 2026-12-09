"""Onglet de génération (un par modèle) : text-to-image / image-to-image,
presets sampler/scheduler, LoRA, fichiers locaux, envoi vers l'upscale.
"""
from __future__ import annotations

import json
import math
import random
import re

import gradio as gr

from .. import downloader, generation_weights, i18n, registry, sampling, settings, styles, taesd
from ..engine import generate as gen_engine
from ..i18n import t
from . import preview, widgets

# Les listes de samplers/schedulers ET leur documentation vivent dans
# atelier/sampling.py : un menu dont on ne sait pas quoi choisir n'est pas un
# menu, et la réponse dépend du MODÈLE (distillé, CFG 1.0, peu de pas).

# Préréglages de résolution PAR FAMILLE de modèle, alignés sur les résolutions
# natives d'entraînement (le modèle rend mieux sur ces formats).
#
#  • Flux.2 Klein : entraîné en ~1 MP, grille de 32 px, gère jusqu'à ~4 MP.
#    Formats natifs documentés : 1024², 1248×832, 1184×880, 1392×752, 1568×672…
#  • Krea 2 : famille SDXL/1024, multiples de 64 px : 1024², 1152×896, 1216×832,
#    1344×768, etc. (+ option 2K via VAE WAN).
RATIOS_FLUX2: dict[str, tuple[int, int]] = {
    "Square 1:1 — 1024×1024": (1024, 1024),
    "Square 1:1 — 1440×1440 (2K)": (1440, 1440),
    "Landscape 3:2 — 1248×832": (1248, 832),
    "Portrait 2:3 — 832×1248": (832, 1248),
    "Landscape 4:3 — 1184×880": (1184, 880),
    "Portrait 3:4 — 880×1184": (880, 1184),
    "Wide 16:9 — 1392×752": (1392, 752),
    "Vertical 9:16 — 752×1392": (752, 1392),
    "Cinema 21:9 — 1568×672": (1568, 672),
    "Custom (sliders)": (0, 0),
}
RATIOS_KREA2: dict[str, tuple[int, int]] = {
    "Square 1:1 — 1024×1024": (1024, 1024),
    "Square 1:1 — 1536×1536 (2K)": (1536, 1536),
    "Landscape 3:2 — 1216×832": (1216, 832),
    "Portrait 2:3 — 832×1216": (832, 1216),
    "Landscape 4:3 — 1152×896": (1152, 896),
    "Portrait 3:4 — 896×1152": (896, 1152),
    "Wide 16:9 — 1344×768": (1344, 768),
    "Vertical 9:16 — 768×1344": (768, 1344),
    "Custom (sliders)": (0, 0),
}
RATIOS_QWEN21: dict[str, tuple[int, int]] = {
    "Square 1:1 — 1024×1024": (1024, 1024),
    "Landscape 3:2 — 1248×832": (1248, 832),
    "Portrait 2:3 — 832×1248": (832, 1248),
    "Wide 16:9 — 1408×800": (1408, 800),
    "Vertical 9:16 — 800×1408": (800, 1408),
    "Square 1:1 — 2048×2048 (2K)": (2048, 2048),
    "Landscape 4:3 — 2400×1792 (2K)": (2400, 1792),
    "Portrait 3:4 — 1792×2400 (2K)": (1792, 2400),
    "Landscape 3:2 — 2528×1696 (2K)": (2528, 1696),
    "Portrait 2:3 — 1696×2528 (2K)": (1696, 2528),
    "Wide 16:9 — 2752×1536 (2K)": (2752, 1536),
    "Vertical 9:16 — 1536×2752 (2K)": (1536, 2752),
    "Custom (sliders)": (0, 0),
}
_CUSTOM_LABEL = "Custom (sliders)"
_MP_UNIT = 1024 * 1024

# Entrée « neutre » en tête du menu des styles perso : la sélectionner RETIRE
# le style appliqué (vide le champ système), sans rien supprimer d'enregistré.
_NONE_STYLE = "— None —"


def _style_choices() -> list[str]:
    return [_NONE_STYLE] + styles.list_styles()

# Barres de progression sd.cpp (« |####| 97/298 - 87MB/s[K », « |==>| 1/4 - … »).
# Capturées ligne par ligne, elles arrivent par CENTAINES et inondent le journal
# → re-rendu permanent = clignotement. On les DÉTECTE pour piloter la barre de
# progression, mais on ne les écrit PAS dans le texte du journal.
_PROGRESS_BAR = re.compile(r"\|[#=>\-\s]*\|")


def _ratios_for(family: str) -> dict[str, tuple[int, int]]:
    if family == "qwen21":
        return RATIOS_QWEN21
    if family == "minimax_h3_image":
        return {
            "Square 1:1 — 2048×2048 (4 MP · default)": (2048, 2048),
            "Landscape 4:3 — 2368×1760 (4 MP)": (2368, 1760),
            "Portrait 3:4 — 1760×2368 (4 MP)": (1760, 2368),
            "Landscape 3:2 — 2496×1664 (4 MP)": (2496, 1664),
            "Portrait 2:3 — 1664×2496 (4 MP)": (1664, 2496),
            "Wide 16:9 — 2720×1536 (4 MP)": (2720, 1536),
            "Vertical 9:16 — 1536×2720 (4 MP)": (1536, 2720),
            "Cinema 21:9 — 3136×1344 (4 MP)": (3136, 1344),
            "Square 1:1 — 4096×4096 (16 MP · best)": (4096, 4096),
            "Landscape 4:3 — 4736×3552 (16 MP)": (4736, 3552),
            "Portrait 3:4 — 3552×4736 (16 MP)": (3552, 4736),
            "Landscape 3:2 — 5024×3360 (16 MP)": (5024, 3360),
            "Portrait 2:3 — 3360×5024 (16 MP)": (3360, 5024),
            "Wide 16:9 — 5472×3072 (16 MP)": (5472, 3072),
            "Vertical 9:16 — 3072×5472 (16 MP)": (3072, 5472),
            "Cinema 21:9 — 6272×2688 (16 MP)": (6272, 2688),
            "Square 1:1 — 1024×1024 (1 MP, auto 4 MP → Lanczos)": (1024, 1024),
            _CUSTOM_LABEL: (0, 0),
        }
    if family == "moss_image_turbo":
        return {
            "Portrait 3:4 — 1344×1792 (2.4 MP · default)": (1344, 1792),
            "Landscape 4:3 — 1792×1344 (2.4 MP)": (1792, 1344),
            "Square 1:1 — 1536×1536 (2.4 MP)": (1536, 1536),
            "Wide 16:9 — 1920×1088 (2.1 MP)": (1920, 1088),
            "Vertical 9:16 — 1088×1920 (2.1 MP)": (1088, 1920),
            "Landscape 3:2 — 1728×1152 (2.0 MP)": (1728, 1152),
            "Portrait 2:3 — 1152×1728 (2.0 MP)": (1152, 1728),
            "Square 1:1 — 1024×1024 (1 MP)": (1024, 1024),
            "Square 1:1 — 2048×2048 (4 MP)": (2048, 2048),
            _CUSTOM_LABEL: (0, 0),
        }
    if family == "krea2_realism":
        return {"Portrait 9:14 — 1152×1792 (2 MP)": (1152, 1792),
                "Landscape 14:9 — 1792×1152 (2 MP)": (1792, 1152),
                "Square 1:1 — 1440×1440 (2 MP)": (1440, 1440),
                **RATIOS_KREA2}
    # startswith et non == : toute variante Krea à venir partagera
    # l'architecture du Turbo, donc ses résolutions natives. Une égalité stricte lui donnerait la grille de Flux.2, hors de
    # sa grille d'entraînement — et ça ne se verrait qu'à l'image produite.
    return RATIOS_KREA2 if family.startswith("krea2") else RATIOS_FLUX2


def _mp_presets_for(family: str) -> list[tuple[str, float]]:
    """Megapixel target presets tailored to each model family."""
    if family == "minimax_h3_image":
        return [
            ("1 MP (auto 4 MP → Lanczos)", 1.0),
            ("2 MP (auto 4 MP → Lanczos)", 2.0),
            ("4 MP · default", 4.0),
            ("6 MP", 6.0),
            ("8 MP", 8.0),
            ("12 MP", 12.0),
            ("16 MP · best", 16.0),
            ("20 MP", 20.0),
            ("Custom", 0.0),
        ]
    if family == "moss_image_turbo":
        return [
            ("1 MP", 1.0),
            ("2 MP", 2.0),
            ("2.4 MP · default", 2.3),
            ("4 MP", 4.0),
            ("8 MP", 8.0),
            ("16 MP", 16.0),
            ("Custom", 0.0),
        ]
    if family == "krea2_realism":
        return [
            ("1 MP", 1.0),
            ("2 MP · default", 2.0),
            ("4 MP", 4.0),
            ("8 MP", 8.0),
            ("16 MP", 16.0),
            ("Custom", 0.0),
        ]
    return [
        ("1 MP · default", 1.0),
        ("2 MP", 2.0),
        ("4 MP", 4.0),
        ("8 MP", 8.0),
        ("16 MP", 16.0),
        ("Custom", 0.0),
    ]


def _dimensions_for_mp(cur_w: int, cur_h: int, target_mp: float,
                       size_step: int, size_max: int,
                       ratios: dict[str, tuple[int, int]] | None = None) -> tuple[int, int]:
    """Scale the current aspect ratio to a target megapixel area on the model's grid."""
    if not target_mp or target_mp <= 0:
        return int(cur_w), int(cur_h)
    area = float(target_mp) * _MP_UNIT
    aspect = (float(cur_w) / float(cur_h)) if (cur_w and cur_h and cur_w > 0 and cur_h > 0) else 1.0
    if ratios:
        best_match, best_score = None, float("inf")
        for rw, rh in ratios.values():
            if rw <= 0 or rh <= 0:
                continue
            r_err = abs((rw / rh) - aspect) / aspect
            a_err = abs((rw * rh) - area) / area
            if r_err <= 0.015 and a_err <= 0.05:
                score = r_err + a_err
                if score < best_score:
                    best_match, best_score = (rw, rh), score
        if best_match is not None:
            return best_match
    w = math.sqrt(area * aspect)
    h = math.sqrt(area / aspect)
    if max(w, h) > size_max:
        scale = size_max / max(w, h)
        w *= scale
        h *= scale
    w_px = max(256, min(size_max, int(round(w / size_step)) * size_step))
    h_px = max(256, min(size_max, int(round(h / size_step)) * size_step))
    return w_px, h_px


def _mp_value_for(w: int, h: int, mp_presets: list[tuple[str, float]]) -> float:
    """Match pixel dimensions to the closest megapixel preset, or 0.0 (Custom)."""
    if not w or not h or w <= 0 or h <= 0:
        return 0.0
    actual = (float(w) * float(h)) / _MP_UNIT
    best_val, best_err = 0.0, 0.12
    for _, value in mp_presets:
        if value <= 0:
            continue
        err = abs(actual - value) / value
        if err < best_err:
            best_val, best_err = value, err
    return best_val


def _size_info(w: int, h: int) -> str:
    w_i, h_i = int(w or 0), int(h or 0)
    return f"{w_i}×{h_i} px ({w_i * h_i / 1e6:.1f} MP)"


def _defaults(model_id: str) -> dict:
    m = registry.get_base_model(model_id, settings.load_prefs())
    return m.defaults if m else {}


def _presets(model_id: str) -> list[dict]:
    m = registry.get_base_model(model_id, settings.load_prefs())
    return list(m.presets) if (m and m.presets) else []


def _save_edit_references(images, extra_files, job_id, max_references=3):
    """Prépare les PNG dans l'ordre affiché, sans modifier les fichiers importés."""
    from PIL import Image, ImageOps

    sources = [image for image in images if image is not None]
    extras = list(extra_files or [])
    if len(sources) + len(extras) > max_references:
        raise gr.Error(f"This model supports at most {max_references} reference images.")
    paths = []
    try:
        for i, source in enumerate([*sources, *extras], start=1):
            path = settings.TMP_DIR / f"edit_ref_{job_id}_{i}.png"
            paths.append(path)
            if i <= len(sources):
                source.save(path)
            else:
                with Image.open(source) as image:
                    ImageOps.exif_transpose(image).convert("RGB").save(path)
        return paths
    except (OSError, ValueError) as exc:
        for path in paths:
            path.unlink(missing_ok=True)
        raise gr.Error(f"Cannot read a reference image: {exc}") from exc


def _ratio_label(ratios: dict[str, tuple[int, int]], w: int, h: int) -> str:
    for label, (rw, rh) in ratios.items():
        if rw == w and rh == h:
            return label
    return _CUSTOM_LABEL


def build_generative_tab(model_id: str, title: str,
                         # Les trois destinations vivent désormais SOUS le même
                         # onglet racine « 🧰 Outils » : c'est lui qu'on
                         # sélectionne ici, chaque onglet enfant se chargeant
                         # ensuite de se mettre au premier plan.
                         pending_toolkit=None, tabs=None, toolkit_tab_id="tools",
                         pending_3d=None, threed_tab_id="tools",
                         pending_outpaint=None, outpaint_tab_id="tools",
                         model_links=None):
    prefs = settings.load_prefs()
    m = registry.get_base_model(model_id, prefs)
    d = m.defaults if m else {}

    # `id` EXPLICITE : « 📝 Image → prompt » renvoie son texte vers un onglet
    # nommé. Sans identifiant stable, la cible serait le libellé affiché, qui
    # change avec la langue — le retour tomberait à côté en anglais.
    with gr.Tab(title, id=model_id, elem_classes="generation-workspace") as model_tab:
        ready = taesd.model_ready(m, prefs)
        family = m.family if m else "flux2"
        ratios = _ratios_for(family)
        mp_presets = _mp_presets_for(family)
        default_w = int(d.get("width", 1024))
        default_h = int(d.get("height", 1024))
        size_step = d.get("size_multiple", 32 if family == "qwen21" else 16)
        fixed_sampling = family == "qwen21" or d.get("fixed_sampling", False)
        size_max = 6272 if family == "minimax_h3_image" else 4096
        # Capacité d'édition, déclarée par le catalogue (defaults.edit) :
        #   "full"     -> modèle d'édition natif (Flux.2) : UI images de référence ;
        #   "optional" -> édition possible AVEC un LoRA d'édition (Krea 2 Ostris
        #                 Edit) : UI img2img + case « Mode édition » ;
        #   absent     -> img2img classique seulement.
        _edit_kind = (m.defaults.get("edit") if m else None) or \
            ("full" if (m and m.family == "flux2") else "")
        is_edit = _edit_kind in (True, "full")
        edit_optional = _edit_kind == "optional"
        task = ("Image editing · reference required" if d.get("requires_reference")
                else "Text to image & image editing" if is_edit else "Text to image & image-to-image")

        def _active_q2_warning(current_model, cur_prefs):
            if model_id != "minimax-h3-image" or current_model is None:
                return ""
            custom_enc = ((cur_prefs.get("generation_custom_files") or {}).get(model_id) or {}).get("text_encoder")
            if isinstance(custom_enc, str) and custom_enc:
                name = custom_enc.lower()
            else:
                comp = next((c for c in current_model.components if c.role == "text_encoder"), None)
                resolved = registry.resolve_component_path(comp) if comp else None
                name = resolved.name.lower() if resolved else ""
            if "q2_k" in name:
                return (" · <span class='status-missing'>Q2_K_M text encoder active — "
                        "low precision can distort faces and proportions; install Q4_K_M or P-H3 in Models</span>")
            return ""

        def model_summary(available, current=m, cur_prefs=prefs):
            label = ("<span class='status-ok'>Weights ready</span>" if available
                     else "<span class='status-missing'>Weights needed</span>")
            return f"**{title}** · {task} · {label}{_active_q2_warning(current, cur_prefs)}"

        with gr.Row(elem_classes="workspace-heading"):
            model_status = gr.Markdown(model_summary(ready, m, prefs), elem_classes="model-summary", scale=5)
            if model_links is not None:
                model_links[model_id] = gr.Button("Manage weights", size="sm", scale=1,
                                                  min_width=130, elem_classes="manage-weights")

        def refresh_model_status():
            cur_prefs = settings.load_prefs()
            current = registry.get_base_model(model_id, cur_prefs)
            return model_summary(taesd.model_ready(current, cur_prefs), current, cur_prefs)

        variant_model = gr.State(model_id)

        with gr.Row():
            # ----- Entrées -----
            with gr.Column(scale=3, min_width=340, elem_classes="studio-controls"):
                prompt = gr.Textbox(label="Prompt", lines=3,
                                    placeholder="Describe your image or the edit you want…",
                                    elem_classes="studio-prompt")

                with gr.Group(elem_classes="primary-reference"):
                    init_image = gr.Image(
                        label="Image to edit" if is_edit else "Starting image (optional)", height=156,
                        elem_id=(f"{model_id}-reference" if d.get("max_references") else None),
                        type="pil", image_mode=("RGBA" if family == "qwen21"
                                                else "RGB"),
                        buttons=widgets.IMAGE_VIEW_ONLY)
                    if is_edit:
                        with gr.Accordion("More reference images", open=False):
                            with gr.Row():
                                ref_image2 = gr.Image(
                                    label="Reference 2 (optional)", type="pil", height=138,
                                    image_mode="RGBA" if family == "qwen21" else "RGB",
                                    buttons=widgets.IMAGE_VIEW_ONLY)
                                ref_image3 = gr.Image(
                                    label="Reference 3 (optional)", type="pil", height=138,
                                    image_mode="RGBA" if family == "qwen21" else "RGB",
                                    buttons=widgets.IMAGE_VIEW_ONLY)
                            if int(d.get("max_references", 3)) > 3:
                                extra_references = gr.File(
                                    label=f"Additional references ({d['max_references']} images total)",
                                    file_count="multiple", file_types=["image"],
                                    type="filepath", allow_reordering=True,
                                    elem_id=f"{model_id}-extra-references")
                            else:
                                extra_references = gr.State(None)
                    else:
                        ref_image2 = gr.State(None)
                        ref_image3 = gr.State(None)
                        extra_references = gr.State(None)
                    if is_edit:
                        strength = gr.State(0.6)
                        edit_mode = gr.State(False)
                        gr.Markdown(
                            "Refer to uploads in order as `<Picture 1>`, `<Picture 2>`, etc. "
                            "Example: Edit `<Picture 1>`. Replace the background with a studio backdrop."
                            if family == "minimax_h3_image" else "Describe the change in the prompt.",
                            elem_classes="hint")
                    else:
                        with gr.Accordion("Starting image options", open=False):
                            strength = gr.Slider(0.1, 1.0, value=0.6, step=0.05,
                                                 label="Transformation strength",
                                                 info="Lower values preserve more of the source.")
                            if edit_optional:
                                edit_mode = gr.Checkbox(value=False, label="Edit mode (editing LoRA required)")
                                if d.get("edit_lora"):
                                    edit_lora_btn = gr.Button("Install editing LoRA", size="sm")
                                    edit_lora_msg = gr.Markdown("")
                            else:
                                edit_mode = gr.State(False)

                negative = gr.Textbox(label="Negative prompt", lines=1,
                                      visible=d.get("supports_negative", False))

                weight_menus = generation_weights.menus(model_id, prefs=prefs, model=m)
                with gr.Row(elem_classes=["compact-fields", "variant-row"]):
                    diffusion_variant = gr.Dropdown(
                        **weight_menus[0], label="Model variant (installed weights)",
                        elem_id=f"{model_id}-weight-variant", allow_custom_value=False,
                        scale=4)
                    refresh_variants = gr.Button("Refresh variants", size="sm", scale=1, min_width=112)

                preset_list = list(m.presets) if (m and m.presets) else []
                with gr.Row(elem_classes="compact-fields"):
                    ratio = gr.Dropdown(
                        [t(k) for k in ratios],
                        value=t(_ratio_label(ratios, default_w, default_h)),
                        label="Aspect ratio", scale=3, min_width=210)
                    mp_preset = gr.Dropdown(
                        mp_presets,
                        value=_mp_value_for(default_w, default_h, mp_presets),
                        label="Image size (MP)", scale=2, min_width=165,
                        elem_id=f"{model_id}-mp-preset",
                        info=_size_info(default_w, default_h),
                        allow_custom_value=False)
                with gr.Row(elem_classes="compact-fields"):
                    preset = gr.Dropdown(
                        [t(p["name"]) for p in preset_list],
                        value=t(preset_list[0]["name"]) if preset_list else None,
                        label="Quality preset", scale=3, min_width=220,
                        elem_id=f"{model_id}-sampling-preset",
                        info=sampling.preset_description(preset_list[0]) if preset_list else None,
                        visible=bool(preset_list))
                # Keep the main action above the optional styling and advanced settings.
                with gr.Row(elem_classes="go-row"):
                    # Libellé court : le modèle est déjà écrit sur l'onglet.
                    run = gr.Button("Generate", variant="primary", size="lg",
                                    scale=4)
                    stop = gr.Button("Stop", variant="stop", scale=1,
                                     min_width=90)
                    clear_prompt = gr.Button("Clear", scale=1,
                                             min_width=110)
                status_md = gr.Markdown("Ready when you are. Ctrl / ⌘ + Enter to generate.", elem_classes="studio-status")

                # ----- 🎨 Styles : UN repli, puis des ONGLETS -----
                # Il y avait ici trois accordéons dans un quatrième : choisir
                # un style photo demandait deux dépliages, et rien ne montrait
                # que les deux autres banques existaient. Des onglets à
                # l'intérieur du repli coûtent le même espace une fois fermés,
                # mais ouverts ils montrent les trois pistes d'un coup d'œil.
                _photo_labels = styles.photo_style_labels()
                _art_labels = styles.bank_labels(styles.ART_STYLES_FILE)
                _photo_neg_note = ("" if d.get("supports_negative", False) else
                                   " · negatives have no effect here (CFG 1.0)")
                # Libellé traduit AVANT interpolation : une f-string composée
                # ne peut pas servir de clé de traduction (le nombre change).
                with gr.Accordion(
                        t("🎨 Styles — presets, photo, artistic ({n} styles)").format(
                              n=len(_photo_labels) + len(_art_labels)),
                        open=False) as styles_panel:
                    gr.Markdown(
                        "All three **stack**: the preset is prepended, the "
                        "photo and artistic styles dress up your subject. "
                        "Details of each in “🧹 Manage & help”.")

                    with gr.Tabs():
                        with gr.Tab("🎭 Custom preset"):
                            system_prompt = gr.Textbox(
                                label="Prepended to every generation",
                                lines=2,
                                placeholder="e.g. watercolor style, pastel "
                                            "palette, soft lighting")
                            with gr.Row():
                                style_pick = gr.Dropdown(
                                    _style_choices(), value=_NONE_STYLE, scale=3,
                                    label="Saved presets",
                                    info="“— None —” removes the applied style.",
                                    allow_custom_value=False)
                                style_name = gr.Textbox(
                                    label="Name of the preset to save", scale=2,
                                    placeholder="e.g. Pastel watercolor")
                            with gr.Row():
                                # NE PAS APPLIQUER ≠ SUPPRIMER. Le bouton rouge
                                # efface le préréglage du disque ; c'est rarement ce
                                # qu'on veut, donc l'action courante — juste ne plus
                                # l'appliquer — a son propre bouton, en premier.
                                style_off = gr.Button("✖️ Stop applying",
                                                      size="sm")
                                style_save = gr.Button("💾 Save", size="sm")
                                style_refresh = gr.Button("↻ Refresh", size="sm")
                            with gr.Row():
                                style_del = gr.Button(
                                    "🗑️ Delete this preset (permanent)",
                                    size="sm", variant="stop")
                            style_msg = gr.Markdown("", elem_classes="feedback")
                            # Suppression en DEUX temps : le 1er clic arme, le 2e
                            # confirme. Un clic distrait ne détruit plus rien.
                            style_armed = gr.State(None)

                        # Banque photo (© ghleg, MIT) : le sujet du prompt est
                        # inséré dans chaque style coché ; les négatifs des styles ne
                        # sont repris que si le modèle en tient compte (CFG > 1).
                        with gr.Tab(t("📷 Photo ({n})").format(n=len(_photo_labels))):
                            photo_pick = gr.Dropdown(
                                [], value=[], multiselect=True,
                                label="Styles to combine (by category)",
                                info="Quality, light, lens, film stock, mood… "
                                     "Your subject is inserted into every "
                                     "ticked style." + _photo_neg_note
                                     + " · Banque © ghleg, MIT.",
                                allow_custom_value=False)

                        # Banque artistique : sans négatifs, la description du style
                        # est simplement ajoutée après le sujet. 🎲 = wildcard.
                        with gr.Tab(t("🖍️ Artistic ({n})").format(n=len(_art_labels))):
                            art_pick = gr.Dropdown(
                                [], value=[], multiselect=True,
                                label="Styles to combine (by category)",
                                info="Anime, cartoon, comics, drawing, "
                                     "design, painting… Appended after your "
                                     "subject. Provenance of the collection "
                                     "is unconfirmed.",
                                allow_custom_value=False)
                            art_dice = gr.Button("🎲 Random (wildcard)", size="sm")

                styles_loaded = gr.State(False)

                def load_style_choices(loaded):
                    if loaded:
                        return gr.update(), gr.update(), True
                    return (gr.update(choices=styles.photo_style_labels()),
                            gr.update(choices=styles.bank_labels(styles.ART_STYLES_FILE)), True)

                styles_panel.expand(load_style_choices, inputs=[styles_loaded],
                                    outputs=[photo_pick, art_pick, styles_loaded],
                                    queue=False, show_progress="hidden")

                lora_choices = gen_engine.list_loras()
                with gr.Accordion("🧩 LoRA", open=False):
                    with gr.Row():
                        lora1 = gr.Dropdown(label="LoRA 1",
                                            choices=lora_choices,
                                            value=None, allow_custom_value=False)
                        lora1_w = gr.Slider(0.0, 5000.0, value=0.8, step=0.05,
                                            label="Weight")
                    with gr.Row():
                        lora2 = gr.Dropdown(label="LoRA 2",
                                            choices=lora_choices,
                                            value=None, allow_custom_value=False)
                        lora2_w = gr.Slider(0.0, 5000.0, value=0.8, step=0.05,
                                            label="Weight")
                    with gr.Row():
                        refresh_lora = gr.Button("↻ Refresh list", size="sm")
                        clear_lora = gr.Button("✖ Clear LoRAs", size="sm")
                    gr.Markdown(t("Drop your LoRA files into `{dir}`")
                                .format(dir=settings.LORA_DIR))
                with gr.Accordion("Encoder, VAE & local files", open=False):
                    encoder_variant = gr.Dropdown(
                        **weight_menus[1], label="Encoder variant (installed)",
                        allow_custom_value=False)
                    vae_variant = gr.Dropdown(
                        **weight_menus[2], label="VAE variant (installed)",
                        allow_custom_value=False)
                    tiny_mode = gr.Dropdown(
                        list(taesd.MODES), value=taesd.selected_mode(model_id, prefs),
                        label="Tiny autoencoder (TAESD)", info=taesd.info(m),
                        interactive=taesd.for_model(m) is not None,
                        elem_id=f"{model_id}-taesd-mode")
                    gr.Markdown("Selections are saved for this model. Choose Automatic to restore "
                                "the hardware target. Local / custom entries use files from the folder below.")
                    gr.Markdown(t(
                        "To use a model **downloaded elsewhere**: drop the "
                        "file(s) into `{dir}`, refresh installed variants, then choose a "
                        "Local / custom entry in the model, encoder or VAE menu.")
                        .format(dir=settings.CUSTOM_DIR))

                with gr.Accordion("Resolution & sampling · advanced", open=False):
                    if is_edit and d.get("supports_img2img", True):
                        outpaint = gr.Slider(
                            1.0, 2.0, value=1.0, step=0.1, label="Centred outpaint",
                            info="1.0 keeps the canvas size. Higher values extend it on every side.")
                    else:
                        outpaint = gr.State(1.0)
                    with gr.Row():
                        seed = gr.Number(value=-1, label="Seed (-1 = random)", precision=0)
                        batch = gr.Slider(1, 8, value=1, step=1, label="Images per run")
                    with gr.Row():
                        width = gr.Slider(256, size_max, value=d.get("width", 1024),
                                          step=size_step,
                                          label="Width")
                        height = gr.Slider(256, size_max, value=d.get("height", 1024),
                                           step=size_step,
                                           label="Height")
                    with gr.Row():
                        steps = gr.Slider(1, 60, value=d.get("steps", 8), step=1,
                                          label="Steps", interactive=not fixed_sampling)
                        cfg = gr.Slider(0.0, 12.0, value=d.get("cfg_scale", 1.0),
                                        step=0.1, label="CFG", interactive=not fixed_sampling,
                                        info=(f"Fixed CFG {d['cfg_scale']:g} and {d['steps']} steps."
                                              if fixed_sampling else
                                              "On sd.cpp, CFG disabled = 1.0 "
                                              "(normal for distilled models). 0.0 "
                                              "= pure unconditional: may IGNORE "
                                              "the prompt (Krea's “cfg 0” is its "
                                              "own convention, ≠ sd.cpp). >1 = "
                                              "guidance."))
                    # Menus ANNOTÉS (⭐ recommandé · △ peu adapté · ⚠️ déconseillé)
                    # et fiche qui suit la sélection. Le verdict dépend du MODÈLE :
                    # distillé à CFG 1.0, en flow matching, sur 4 à 8 pas — trois
                    # propriétés qui disqualifient la moitié du menu.
                    with gr.Row():
                        sampler = gr.Dropdown(
                            [choice for choice in sampling.choices("sampler", family)
                             if not fixed_sampling or choice[1] in
                             {p["sampler"] for p in preset_list}],
                            value=d.get("sampler", "euler"), label="Sampler", interactive=True,
                            info="⭐ recommended · △ poorly suited · ⚠️ "
                                 "discouraged for THIS model")
                        schedule = gr.Dropdown(
                            [choice for choice in sampling.choices("schedule", family)
                             if not fixed_sampling or choice[1] == d.get("scheduler", "auto")],
                            value=d.get("scheduler", "auto"),
                            label="Scheduler (sigmas)", interactive=not fixed_sampling,
                            info=("Fixed official sigmas for all presets."
                                  if fixed_sampling else
                                  "How the denoising steps are spread out"))
                    with gr.Row():
                        sampler_doc = gr.Markdown(
                            sampling.describe("sampler", d.get("sampler", "euler"),
                                              family), elem_classes="hint")
                        schedule_doc = gr.Markdown(
                            sampling.describe("schedule",
                                              d.get("scheduler", "auto"), family),
                            elem_classes="hint")
                    sampler.change(
                        lambda k: sampling.describe("sampler", k, family),
                        inputs=[sampler], outputs=[sampler_doc])
                    schedule.change(
                        lambda k: sampling.describe("schedule", k, family),
                        inputs=[schedule], outputs=[schedule_doc])
                    flow_shift = gr.Slider(
                        0.0, 12.0, value=float(d.get("flow_shift", 0.0)), step=0.1,
                        label="Flow shift", interactive=not fixed_sampling,
                        info="Leave at 0 (auto): the model picks the right value "
                             "for the resolution. Too low (1–2) leaves "
                             "GRAIN/noise at high resolution; ~3–4 reinforces "
                             "structure.")
                    circular = gr.Checkbox(
                        value=False,
                        label="Seamless pattern (circular)",
                        info="Wraps the edges so the image repeats seamlessly as a tileable pattern or texture.")

                    if family == "minimax_h3_image":
                        min_4mp_canvas = gr.Checkbox(
                            value=True,
                            label="Enforce 4 MP minimum canvas (official Lanczos downscale)",
                            info="When output is under 4 MP, generates at >= 4 MP on the native grid "
                                 "to prevent face/anatomy distortion, then Lanczos-downscales.")
                    else:
                        min_4mp_canvas = None

                    if family.startswith("fibo2") or family in {"krea2_realism", "moss_image", "moss_image_turbo", "qwen21", "minimax_h3_image", "ideogram4_6"}:
                        if family.startswith("fibo2"):
                            gr.Markdown(
                                "Fibo accepts plain instructions and layout JSON. Refer to inputs as "
                                "`<image_1>`, `<image_2>`, etc. Weights are CC BY-NC 4.0. "
                                "Commercial work requires Bria's license terms.")
                        elif family == "krea2_realism":
                            gr.Markdown("Euler / Simple, 6 steps, CFG 1. The author recommends around "
                                        "2 MP. Keep automatic memory placement on 12 GB cards.")
                        elif family == "qwen21":
                            gr.Markdown("For transparency, ask for an RGBA image with an alpha channel. "
                                        "Image editing uses the vision projector downloaded with the model.")
                        elif family == "ideogram4_6":
                            gr.Markdown(
                                "Ideogram 4.6 Dev defaults to **Euler, 12 steps, CFG 1** with the "
                                "resolution-aware **logit-normal** scheduler. Supports both natural-language "
                                "prompts and structured JSON captions, plus single- or multi-reference editing. "
                                "Reuses Qwen3-VL-8B and FLUX.2 VAE. Requires **sd.cpp build 1217+**.")
                        elif family == "minimax_h3_image":
                            gr.Markdown(
                                "MiniMax H3 Image defaults to **LCM, 6 steps, CFG 1** and works best "
                                "between **4 MP and 20 MP** (**2048×2048** default; **~16 MP** optimal "
                                "up to **6272×2688**). Targets under 4 MP generate on a 4 MP canvas "
                                "and Lanczos-downscale unless disabled above. Use detailed English "
                                "prompts and **Q4_K_M+** / **P-H3** / **INT8** text encoders (avoid `Q2_K_M`).")
                        elif family == "moss_image_turbo":
                            gr.Markdown(
                                "Juggernaut Moss Turbo has its DMD2 Turbo LoRA baked in: **6 steps** "
                                "(**7** for complex scenes), **CFG 1**, **Euler Ancestral / Simple**, "
                                "around **1.5–2.4 MP** (**1344×1792** default). Also accepts MOSS layout "
                                "JSON in the prompt.")
                        else:
                            gr.Markdown("MOSS accepts layout JSON in the prompt. Box coordinates are "
                                        "relative to the canvas center. Match the output dimensions to the layout. "
                                        "For eight steps, install the " +
                                        ("Kromoss DMD2 adapter" if model_id == "moss-image-kromoss" else "MOSS SFT DMD adapter") +
                                        " from Models.")


                # (« Générer » / « Annuler » sont en haut, sous le prompt.)

            # ----- Sorties : aperçu temps réel (Image dédiée) + résultats (Gallery)
            # L'aperçu est une gr.Image SÉPARÉE (un seul <img> mis à jour sur
            # place) et non fusionné dans la galerie : mettre à jour une Gallery
            # à chaque frame reconstruit toute la grille et fait « clignoter ».
            with gr.Column(scale=5, min_width=360, elem_classes="studio-canvas"):
                # (La ligne de statut est sous le bouton Générer, à gauche : la
                # progression se lit là où on vient de cliquer. Elle reste une
                # mise à jour « valeur seule », donc AUCUN overlay sur l'aperçu —
                # c'est l'overlay de gr.Progress qui le faisait clignoter.)
                preview_img = gr.Image(
                    label="Live preview", visible=False, height=560,
                    format="png", buttons=widgets.IMAGE_VIEW_ONLY,
                    show_label=True, interactive=False)
                gallery = gr.Gallery(
                    label="Results (caption = seed)",
                    columns=2, height=560, object_fit="contain", show_label=True,
                    format="png", buttons=widgets.IMAGE_BUTTONS)
                with gr.Row():
                    seed_box = gr.Textbox(label="Selected image's seed",
                                          interactive=False,
                                          buttons=widgets.TEXT_COPY,
                                          scale=2)
                    seed_reuse = gr.Button("♻️ Reuse this seed", size="sm",
                                           scale=1)
                send_tool = gr.Dropdown(
                    [(t("🌐 Depth"), "depth"),
                     (t("✂️ Background removal"), "bg"),
                     (t("🪄 Cut out an object (SAM)"), "sam")],
                    value=None, label="📤 Send the selection to the Toolkit",
                    visible=pending_toolkit is not None)
                send_3d = gr.Button("🧊 Send the selection to Image → 3D",
                                    size="sm",
                                    visible=pending_3d is not None)
                send_op = gr.Button("🖼️ Send the selection to Outpaint",
                                    size="sm",
                                    visible=pending_outpaint is not None)
                with gr.Accordion("Generation log", open=False):
                    logbox = gr.Textbox(label="Log", lines=8, max_lines=24,
                                        autoscroll=True, elem_classes="log-box")

        last_paths = gr.State([])
        last_seeds = gr.State([])
        sel_index = gr.State(0)

        # ----- Comportements -----
        variant_controls = [diffusion_variant, encoder_variant, vae_variant]

        def refresh_generation_variants():
            cur_prefs = settings.load_prefs()
            current = registry.get_base_model(model_id, cur_prefs)
            return (*[gr.update(**menu) for menu in generation_weights.menus(model_id, prefs=cur_prefs, model=current)],
                    gr.update(value=taesd.selected_mode(model_id, cur_prefs)),
                    model_summary(taesd.model_ready(current, cur_prefs), current, cur_prefs))

        gr.on(triggers=[model_tab.select, refresh_variants.click],
              fn=refresh_generation_variants, outputs=[*variant_controls, tiny_mode, model_status],
              queue=False, show_progress="hidden")

        def save_generation_variants(diffusion_choice, encoder_choice, vae_choice, tae_mode):
            try:
                generation_weights.save_selections(model_id, dict(zip(
                    generation_weights.ROLES, (diffusion_choice, encoder_choice, vae_choice))))
                taesd.save_mode(model_id, tae_mode)
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            return refresh_model_status()

        gr.on(triggers=[control.input for control in [*variant_controls, tiny_mode]],
              fn=save_generation_variants, inputs=[*variant_controls, tiny_mode], outputs=[model_status],
              queue=False, show_progress="hidden", trigger_mode="always_last")

        def refresh_loras():
            choices = gen_engine.list_loras()
            return gr.update(choices=choices), gr.update(choices=choices)

        refresh_lora.click(refresh_loras, outputs=[lora1, lora2])

        def clear_loras():
            return (gr.update(value=None), gr.update(value=0.8),
                    gr.update(value=None), gr.update(value=0.8))

        clear_lora.click(clear_loras, outputs=[lora1, lora1_w, lora2, lora2_w])

        # LoRA d'édition officiel (Mode édition) : téléchargé depuis le dépôt HF
        # déclaré par le catalogue (defaults.edit_lora), sélectionné en LoRA 1
        # (poids 1.0) et Mode édition coché — prêt à générer.
        if edit_optional and d.get("edit_lora"):
            def _get_edit_lora():
                try:
                    name = downloader.download_lora(d["edit_lora"])
                except Exception as exc:  # noqa: BLE001
                    raise gr.Error(str(exc))
                choices = gen_engine.list_loras()
                return (gr.update(choices=choices, value=name),
                        gr.update(choices=choices),
                        gr.update(value=1.0),
                        gr.update(value=True),
                        t("✅ Editing LoRA **{name}** installed, selected "
                          "(LoRA 1) and Edit mode switched on. Load an image "
                          "and describe the result you want.").format(name=name))

            edit_lora_btn.click(_get_edit_lora,
                                outputs=[lora1, lora2, lora1_w, edit_mode,
                                         edit_lora_msg])

        # --- Styles enregistrés (prompt système) ---
        # « — Aucun — » n'est pas un style enregistré : le choisir VIDE le champ
        # système (retire le style appliqué) sans rien supprimer.
        def _load_style(name):
            if not name or name == _NONE_STYLE:
                return gr.update(value="")
            return gr.update(value=styles.get_style(name))

        style_pick.change(_load_style, inputs=[style_pick],
                          outputs=[system_prompt])

        def _save_style(name, text):
            try:
                saved = styles.save_style(name, text)
            except ValueError as exc:
                raise gr.Error(str(exc))
            return (gr.update(choices=_style_choices(), value=saved),
                    gr.update(value=""))

        style_save.click(_save_style, inputs=[style_name, system_prompt],
                         outputs=[style_pick, style_name])

        # Supprimer : retire le style enregistré ET réinitialise (« Aucun » +
        # champ système vidé) — le texte appliqué ne « survit » plus à la
        # suppression de son preset.
        def _style_off():
            """Retire le style de la GÉNÉRATION. Ne touche à rien sur le disque."""
            return (gr.update(value=_NONE_STYLE), gr.update(value=""),
                    gr.update(value="✖️ " + t("Style removed from "
                                                  "generation. The preset is "
                                                  "kept.")),
                    None)

        style_off.click(_style_off,
                        outputs=[style_pick, system_prompt, style_msg,
                                 style_armed])

        def _delete_style(name, armed):
            if not name or name == _NONE_STYLE:
                return (gr.update(), gr.update(),
                        gr.update(value="⚠️ " + t("Pick a preset to "
                                                      "delete first.")),
                        None)
            if armed != name:
                # 1er clic : on arme et on prévient, sans rien détruire.
                return (gr.update(), gr.update(),
                        gr.update(value="⚠️ **" + t("Delete “{n}” for "
                                                        "good?").format(n=name)
                                  + "** " + t("Click again to confirm. To "
                                              "merely stop applying it, use "
                                              "“✖️ Stop applying”.")),
                        name)
            try:
                styles.delete_style(name)
            except ValueError as exc:      # préréglage livré : on explique
                return (gr.update(choices=_style_choices(), value=_NONE_STYLE),
                        gr.update(value=""), gr.update(value=f"ℹ️ {exc}"), None)
            return (gr.update(choices=_style_choices(), value=_NONE_STYLE),
                    gr.update(value=""),
                    gr.update(value="🗑️ " + t("“{n}” deleted.").format(n=name)),
                    None)

        style_del.click(_delete_style, inputs=[style_pick, style_armed],
                        outputs=[style_pick, system_prompt, style_msg,
                                 style_armed])

        def _refresh_styles():
            return gr.update(choices=_style_choices())

        style_refresh.click(_refresh_styles, outputs=[style_pick])

        # 🎲 Wildcard : ajoute un style artistique tiré au hasard (hors ceux déjà
        # sélectionnés) à la sélection courante.
        def _roll_art(current):
            lab = styles.random_bank_label(styles.ART_STYLES_FILE,
                                           exclude=current or [])
            if not lab:
                return gr.update()
            return gr.update(value=list(current or []) + [lab])

        art_dice.click(_roll_art, inputs=[art_pick], outputs=[art_pick])

        def on_ratio(label):
            w, h = ratios.get(i18n.to_source(label), (0, 0))
            if not w:
                return gr.update(), gr.update(), gr.update()
            return (gr.update(value=w), gr.update(value=h),
                    gr.update(value=_mp_value_for(w, h, mp_presets), info=_size_info(w, h)))

        ratio.change(on_ratio, inputs=[ratio], outputs=[width, height, mp_preset])

        def on_mp_preset(target_mp, cur_w, cur_h):
            if not target_mp or float(target_mp) <= 0:
                return gr.update(), gr.update(), gr.update(), gr.update()
            nw, nh = _dimensions_for_mp(
                int(cur_w or default_w), int(cur_h or default_h),
                float(target_mp), size_step, size_max, ratios=ratios)
            return (gr.update(value=nw), gr.update(value=nh),
                    gr.update(value=t(_ratio_label(ratios, nw, nh))),
                    gr.update(info=_size_info(nw, nh)))

        mp_preset.input(on_mp_preset, inputs=[mp_preset, width, height],
                        outputs=[width, height, ratio, mp_preset])

        def on_dims_input(cur_w, cur_h):
            w_i, h_i = int(cur_w or default_w), int(cur_h or default_h)
            return (gr.update(value=t(_ratio_label(ratios, w_i, h_i))),
                    gr.update(value=_mp_value_for(w_i, h_i, mp_presets), info=_size_info(w_i, h_i)))

        gr.on(triggers=[width.input, height.input], fn=on_dims_input,
              inputs=[width, height], outputs=[ratio, mp_preset],
              queue=False, show_progress="hidden")

        clear_prompt.click(lambda: ("", ""), outputs=[prompt, negative], queue=False)

        def _fit_to_ref(img):
            """img2img : cale la sortie sur le format de l'image de départ
            (côté long plafonné à 1024 px, ou 2048 px sur H3, grille propre au modèle)."""
            if img is None:
                return gr.update(), gr.update(), gr.update(), gr.update()
            w0, h0 = img.size
            cap = 2048 if family == "minimax_h3_image" else 1024
            longest = max(w0, h0) or 1
            sc = cap / longest if longest > cap else 1.0
            w = max(256, min(size_max, int(round(w0 * sc / size_step)) * size_step))
            h = max(256, min(size_max, int(round(h0 * sc / size_step)) * size_step))
            return (gr.update(value=w), gr.update(value=h),
                    gr.update(value=t(_ratio_label(ratios, w, h))),
                    gr.update(value=_mp_value_for(w, h, mp_presets), info=_size_info(w, h)))

        init_image.upload(_fit_to_ref, inputs=[init_image],
                          outputs=[width, height, ratio, mp_preset])

        if preset_list:
            preset_outputs = [sampler, schedule, steps, cfg, flow_shift, preset]

            def apply_preset(name):
                name = i18n.to_source(name)
                for p in preset_list:
                    if p["name"] == name:
                        controls = ({"interactive": not p.get("krea_distill")}
                                    if model_id == "krea2-turbo" else {})
                        values = (gr.update(value=p.get("sampler", "euler"), **controls),
                                  gr.update(value=p.get("scheduler", "auto"), **controls),
                                  gr.update(value=int(p.get("steps", 8)), **controls),
                                  gr.update(value=float(p.get("cfg_scale", 1.0)), **controls))
                        return (*values, gr.update(value=float(p.get("flow_shift", 0)), **controls),
                                gr.update(info=sampling.preset_description(p)))
                return tuple(gr.update() for _ in preset_outputs)

            # Input is user-only: updating this dropdown's explanation must not
            # start another preset request through its own output.
            preset.input(apply_preset, inputs=[preset], outputs=preset_outputs)

        def do_generate(selected_model_id, system_prompt, prompt, negative,
                        photo_styles, art_styles,
                        init_image,
                        ref_image2, ref_image3, strength, outpaint, edit_mode,
                        width, height, steps, cfg, sampler, schedule, flow_shift,
                        seed, batch, circular, lora1, lora1_w, lora2, lora2_w,
                        diffusion_variant=generation_weights.AUTO,
                        encoder_variant=generation_weights.AUTO,
                        vae_variant=generation_weights.AUTO, tae_mode="off", extra_references=None,
                        generation_preset=None, min_4mp_canvas=True):
            # NB : PAS de gr.Progress() ici — son overlay se dessine PAR-DESSUS
            # les sorties (dont l'aperçu) à chaque mise à jour → c'était LA cause
            # du clignotement « on voit la barre 1/8 entre deux pas ». Toute la
            # progression passe par la ligne de statut texte (status_md).
            import queue
            import threading
            import time

            started = time.monotonic()
            job_id = time.time_ns()
            if not (prompt or "").strip():
                raise gr.Error(t("Enter a prompt (describe the image, or the "
                                 "change to apply)."))
            if (d.get("requires_reference") and all(image is None for image in
                    (init_image, ref_image2, ref_image3)) and not extra_references):
                raise gr.Error("Fibo 2.0 Edit Turbo requires at least one reference image. Use Fibo 2.0 Dev for text-to-image.")

            try:
                variant_paths = generation_weights.resolve(
                    model_id, (diffusion_variant, encoder_variant, vae_variant))
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc

            full_prompt = prompt or ""
            is_moss = family.startswith("moss_image")
            layout_prompt = (is_moss or family.startswith("fibo2") or family == "ideogram4_6") and full_prompt.lstrip().startswith("{")
            if layout_prompt:
                try:
                    layout = json.loads(full_prompt)
                except ValueError as exc:
                    raise gr.Error(f"Invalid {'MOSS layout' if is_moss else 'Fibo caption'} JSON: {exc}") from exc
                if is_moss and (not isinstance(layout.get("items"), list) or not isinstance(layout.get("summary"), dict)):
                    raise gr.Error("MOSS layout JSON needs a summary object and an items list.")
            if not layout_prompt and (system_prompt or "").strip():
                full_prompt = f"{system_prompt.strip()}, {full_prompt}".strip(", ")

            # 📷 Styles photo Krea 2 (cumulables) : le sujet est inséré dans
            # chaque style choisi ; les négatifs des styles ne sont combinés que
            # si le modèle en tient compte (supports_negative / CFG > 1). Sur un
            # modèle distillé CFG 1.0 (Krea 2 Turbo, champ négatif masqué) ils
            # seraient du poids mort : on les laisse tomber.
            neg_text = negative or ""
            if photo_styles and not layout_prompt:
                full_prompt, photo_negs = styles.apply_photo_styles(
                    full_prompt, photo_styles)
                if d.get("supports_negative", False) and photo_negs:
                    extra = ", ".join(dict.fromkeys(photo_negs))
                    neg_text = (f"{neg_text}, {extra}".strip(", ")
                                if neg_text.strip() else extra)
            # 🎨 Styles artistiques (sans négatifs) : ajoutés après le sujet,
            # après d'éventuels styles photo (les deux banques s'empilent).
            if art_styles and not layout_prompt:
                full_prompt, _ = styles.apply_style_bank(
                    full_prompt, art_styles, styles.ART_STYLES_FILE)

            try:
                base_seed = int(seed)
            except (TypeError, ValueError):   # champ vidé -> aléatoire
                base_seed = -1
            if base_seed < 0:
                base_seed = random.randint(0, 2**31 - 1)

            settings.ensure_dirs()
            # Modèle d'édition (Flux.2 / Qwen 2.1) -> image(s) via -r ; sinon
            # img2img classique via -i (init_image) + force.
            init_path = None
            ref_paths: list = []
            of = float(outpaint) if outpaint else 1.0
            if is_edit and init_image is not None and of > 1.01:
                # Outpaint : on agrandit la toile et on demande au modèle de
                # remplir les bords. Fond = image étirée+floutée (continuation
                # plausible), image d'origine recollée au centre.
                from PIL import Image as _PI, ImageFilter as _IF
                ow, oh = init_image.size
                nw = max(256, min(size_max,
                                  int(round(ow * of / size_step)) * size_step))
                nh = max(256, min(size_max,
                                  int(round(oh * of / size_step)) * size_step))
                mode = "RGBA" if family == "qwen21" else "RGB"
                bg = init_image.convert(mode).resize((nw, nh), _PI.LANCZOS)
                bg = bg.filter(_IF.GaussianBlur(28))
                bg.paste(init_image.convert(mode),
                         ((nw - ow) // 2, (nh - oh) // 2))
                rp = settings.TMP_DIR / f"outpaint_ref_{job_id}.png"
                bg.save(rp)
                ref_paths.append(rp)
                width, height = nw, nh
                full_prompt = (full_prompt + ", extend and naturally fill the "
                               "outer borders to complete the scene seamlessly, "
                               "matching perspective, lighting and content").strip(", ")
            elif is_edit:
                ref_paths = _save_edit_references(
                    (init_image, ref_image2, ref_image3), extra_references,
                    job_id, int(d.get("max_references", 3)))
            elif edit_mode and init_image is not None:
                # Mode édition Ostris Edit (Krea 2) : l'image passe en référence
                # de contexte (-r + mmproj vision), pas en img2img. Un LoRA
                # d'édition doit être chargé pour que ça fasse quelque chose.
                # La référence est RÉDUITE (≤ 832 px de côté long) : ses tokens
                # s'ajoutent à la séquence du DiT, et une réf 1024² fait déborder
                # la VRAM d'une carte 12 Go (OOM constaté sur RTX 3060 : buffer
                # de calcul 2,5 Go + modèle Q5 8,4 Go). Le modèle est entraîné
                # avec des réfs réduites : aucune perte réelle de qualité.
                im = init_image
                longest = max(im.size)
                if longest > 832:
                    from PIL import Image as _PI
                    sc = 832 / longest
                    nw = max(64, int(round(im.width * sc / 16)) * 16)
                    nh = max(64, int(round(im.height * sc / 16)) * 16)
                    im = im.convert("RGB").resize((nw, nh), _PI.LANCZOS)
                rp = settings.TMP_DIR / f"edit_ref_{job_id}_1.png"
                im.save(rp)
                ref_paths.append(rp)
            elif init_image is not None:
                init_path = settings.TMP_DIR / f"i2i_init_{job_id}.png"
                init_image.save(init_path)

            loras = [(lora1, float(lora1_w)), (lora2, float(lora2_w))]
            loras = [(n, w) for n, w in loras if n]
            chosen_preset = next((p for p in preset_list
                                  if p["name"] == i18n.to_source(generation_preset)), {})

            preview_path = settings.TMP_DIR / f"preview_{time.time_ns()}_%03d.png"

            total = max(1, int(steps))
            step_re = re.compile(rf"(\d+)\s*/\s*{total}\b")
            q: "queue.Queue[str | None]" = queue.Queue()
            state: dict = {}

            def worker():
                try:
                    outs = gen_engine.generate(
                        model_id=selected_model_id or model_id, prompt=full_prompt,
                        negative=neg_text or "", steps=int(steps),
                        cfg_scale=float(cfg), width=int(width), height=int(height),
                        seed=base_seed, batch_count=int(batch), sampler=sampler,
                        schedule=schedule, flow_shift=float(flow_shift or 0.0),
                        init_image=init_path, strength=float(strength),
                        ref_image=(ref_paths or None), circular=bool(circular),
                        loras=loras,
                        **{key: True for key in ("moss_dmd", "krea_distill", "krea_realism_v2", "h3_image_fidelity", "h3_image_pdmd") if chosen_preset.get(key)},
                        **({"min_generation_area": 0}
                           if family == "minimax_h3_image" and not min_4mp_canvas else {}),
                        taesd_mode=tae_mode,
                        diffusion_override=variant_paths.get("diffusion"),
                        vae_override=variant_paths.get("vae"),
                        encoder_override=variant_paths.get("text_encoder"),
                        preview_path=preview_path, log=q.put)
                    state["outs"] = [str(p) for p in outs]
                except Exception as exc:  # noqa: BLE001
                    state["err"] = str(exc)
                finally:
                    q.put(None)

            threading.Thread(target=worker, daemon=True).start()
            logs: list[str] = []
            next_preview = 0
            next_preview_check = 0.0
            last_emit = 0.0
            last_log_len = 0
            status = t("⏳ Loading the model…")
            last_status = ""
            # UNE seule bascule d'affichage : aperçu VISIBLE, galerie MASQUÉE.
            # Ensuite, par frame, on ne change QUE des VALEURS (statut texte,
            # image de l'aperçu) → aucun overlay, aucun re-montage, aucun reflow.
            yield (status, gr.update(visible=True, value=None),
                   gr.update(visible=False), "", gr.update(), gr.update())
            while True:
                try:
                    line = q.get(timeout=0.3)
                except queue.Empty:
                    line = ""
                done = line is None
                if line and not done:
                    if "No latent to RGB projection known" in line:
                        status = ("Live preview requires a newer sd.cpp engine. "
                                  "Run update.bat, then restart the app.")
                    mt = step_re.search(line)
                    if mt:
                        cur = min(int(mt.group(1)), total)
                        status = t("🎨 Step {cur}/{total}").format(
                            cur=cur, total=total)
                    # Barres de progression sd.cpp : converties en statut texte,
                    # jamais ajoutées au journal (flood) ni affichées en overlay.
                    is_bar = bool(_PROGRESS_BAR.search(line)) or "\x1b" in line
                    if is_bar and not mt:  # barre de CHARGEMENT (tenseurs)
                        lm = re.search(r"(\d+)\s*/\s*(\d+)", line)
                        if lm and int(lm.group(2)) > 0:
                            status = t("⏳ Loading the model… {c}/{t}").format(
                                c=lm.group(1), t=lm.group(2))
                    if not is_bar:
                        logs.append(line)
                        if len(logs) > 800:
                            del logs[:-400]
                # sd.cpp écrit preview_000.png, preview_001.png, etc. Chaque
                # pas reste lisible même si plusieurs images arrivent entre
                # deux rafraîchissements de l'interface.
                now = time.monotonic()
                if done or now >= next_preview_check:
                    next_preview_check = now + 0.05
                    for idx, frame in preview.step_frames(preview_path, next_preview):
                        next_preview = idx + 1
                        last_emit = time.monotonic()
                        last_log_len = len(logs)
                        last_status = status
                        yield (status, gr.update(value=frame), gr.update(),
                               "\n".join(logs[-400:]), gr.update(), gr.update())
                if done:
                    break
                # Les autres mises à jour concernent le statut (≤4x/s) ou le
                # journal (≤1x/s). Les images sont émises ci-dessus sans délai.
                now = time.monotonic()
                log_changed = len(logs) != last_log_len
                status_changed = status != last_status
                if (status_changed and now - last_emit >= 0.25) \
                        or (log_changed and now - last_emit >= 1.0):
                    last_emit = now
                    last_log_len = len(logs)
                    last_status = status
                    yield (status, gr.update(), gr.update(),
                           "\n".join(logs[-400:]), gr.update(), gr.update())

            # Les images ont été copiées par Gradio dans son cache et ne sont
            # plus nécessaires sur le disque après la fin de sd-cli.
            for path in settings.TMP_DIR.glob(preview_path.name.replace("%03d", "*")):
                try:
                    path.unlink()
                except OSError:
                    pass

            for path in ref_paths + ([init_path] if init_path else []):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

            if "err" in state:
                logs.append(f"\n[ERROR] {state['err']}")
                # Fin (erreur) : on remet l'affichage normal (galerie visible).
                yield (t("❌ Error — see the log below."),
                       gr.update(visible=False), gr.update(visible=True),
                       "\n".join(logs), gr.update(), gr.update())
                return
            if next_preview == 0:
                logs.append("[WARNING] sd.cpp did not write a live preview. "
                            "Run update.bat to refresh the engine; check the "
                            "generation log for preview decode errors.")
            paths = state.get("outs", [])

            seeds = [base_seed + i for i in range(len(paths))]
            items = [(p, f"seed {s}") for p, s in zip(paths, seeds)]
            # Fin : on masque l'aperçu et on RÉAFFICHE la galerie avec les résultats
            # (elle avait été masquée au début → il FAUT visible=True ici).
            yield (t("✅ Done — {n} image(s).").format(n=len(paths))
                   + f" · {time.monotonic() - started:.1f} s",
                   gr.update(visible=False, value=None),
                   gr.update(value=items, visible=True),
                   "\n".join(logs), paths, seeds)

        _gen_io = dict(
            fn=do_generate,
            inputs=[variant_model, system_prompt, prompt, negative,
                    photo_pick, art_pick,
                    init_image,
                    ref_image2, ref_image3, strength, outpaint, edit_mode, width,
                    height, steps, cfg, sampler, schedule, flow_shift, seed, batch,
                    circular,
                    lora1, lora1_w, lora2, lora2_w,
                    diffusion_variant, encoder_variant, vae_variant, tiny_mode, extra_references],
            outputs=[status_md, preview_img, gallery, logbox,
                     last_paths, last_seeds],
        )
        _gen_io.update(widgets.GPU_QUEUE, show_progress="minimal",
                       show_progress_on=[status_md], stream_every=0.15)
        if family == "moss_image" or model_id == "krea2-turbo":
            _gen_io["inputs"].append(preset)
        elif family == "minimax_h3_image":
            _gen_io["inputs"].extend([preset, min_4mp_canvas])
        gen_evt = run.click(**_gen_io)
        # QOL : Ctrl+Entrée (ou Cmd+Entrée) depuis le prompt lance la
        # génération. Un champ multiligne n'a pas de « validation » naturelle,
        # et faire l'aller-retour jusqu'au bouton à chaque essai est le geste
        # qu'on répète le plus dans cette application.
        submit_evt = prompt.submit(**_gen_io)
        widgets.stop_into_status(stop, gen_engine.cancel, status_md,
                                 [gen_evt, submit_evt])

        # --- Seed : vidé -> -1 ; sélection -> affichage copiable ; réutiliser ---
        def _seed_default(v):
            return -1 if v in (None, "") else gr.update()

        seed.change(_seed_default, inputs=[seed], outputs=[seed])

        def _on_select(seeds, evt: gr.SelectData):
            i = evt.index if isinstance(evt.index, int) else 0
            s = seeds[i] if (seeds and 0 <= i < len(seeds)) else ""
            return i, str(s)

        gallery.select(_on_select, inputs=[last_seeds],
                       outputs=[sel_index, seed_box])

        def _reuse_seed(seeds, idx):
            if seeds and isinstance(idx, int) and 0 <= idx < len(seeds):
                return gr.update(value=int(seeds[idx]))
            return gr.update()

        seed_reuse.click(_reuse_seed, inputs=[last_seeds, sel_index],
                         outputs=[seed])

        if pending_toolkit is not None and tabs is not None:
            def _send_toolkit(paths, idx, dest):
                if not paths or not dest:
                    raise gr.Error(t("Generate then select an image."))
                i = idx if isinstance(idx, int) and 0 <= idx < len(paths) else 0
                return ((paths[i], dest), gr.Tabs(selected=toolkit_tab_id),
                        gr.update(value=None))

            pending_toolkit.send(send_tool.input,
                _send_toolkit, inputs=[last_paths, sel_index, send_tool],
                outputs=[tabs, send_tool])

        # Envoi de l'image sélectionnée vers l'onglet « Image → 3D ».
        if pending_3d is not None and tabs is not None:
            def _send_3d(paths, idx):
                if not paths:
                    raise gr.Error(t("Generate then select an image."))
                i = idx if isinstance(idx, int) and 0 <= idx < len(paths) else 0
                return paths[i], gr.Tabs(selected=threed_tab_id)

            pending_3d.send(send_3d.click, _send_3d,
                            inputs=[last_paths, sel_index], outputs=[tabs])

        # Envoi de l'image sélectionnée vers l'onglet « Outpaint ».
        if pending_outpaint is not None and tabs is not None:
            def _send_outpaint(paths, idx):
                if not paths:
                    raise gr.Error(t("Generate then select an image."))
                i = idx if isinstance(idx, int) and 0 <= idx < len(paths) else 0
                return paths[i], gr.Tabs(selected=outpaint_tab_id)

            pending_outpaint.send(send_op.click, _send_outpaint,
                                  inputs=[last_paths, sel_index], outputs=[tabs])

        # Le champ Prompt est RENVOYÉ à l'appelant. C'est ce qui permet à
        # « 📝 Image → prompt » d'y déposer son texte directement, au clic,
        # plutôt que d'attendre un événement de changement d'onglet : une
        # sélection programmatique ne déclenche pas `Tabs.select`, donc le
        # texte n'arrivait jamais (vérifié dans le navigateur avant de câbler
        # autrement).
        return prompt
