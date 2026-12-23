"""PBR material map generator tab for V-Ray for 3ds Max (Metallic / Roughness + Reflection / Specular)."""
from __future__ import annotations

import gradio as gr

from .. import model_catalog, pbr as artifacts
from ..engine import pbr as pbr_engine
from . import widgets
from .media_tabs import stream_task


def _apply_preset(preset_key: str):
    p = artifacts.PRESETS.get(preset_key, artifacts.PRESETS["balanced"])
    return (
        p.delight_strength,
        p.detail_preserve,
        p.normal_strength,
        p.height_contrast,
        p.roughness,
        p.roughness_contrast,
        p.metalness,
        p.reflection_strength,
    )


def generate_pbr_stream(
    img,
    engine_mode,
    delight,
    detail_p,
    norm_s,
    height_c,
    rough_lvl,
    rough_c,
    metal_lvl,
    refl_s,
    is_seamless,
):
    if not img:
        raise gr.Error("Load a texture image first.")
    holder: dict[str, pbr_engine.PbrResult] = {}

    def _run(logger):
        res = pbr_engine.generate_pbr(
            img,
            mode=engine_mode,
            delight_strength=float(delight),
            height_contrast=float(height_c),
            normal_strength=float(norm_s),
            detail_preserve=float(detail_p),
            roughness=float(rough_lvl),
            roughness_contrast=float(rough_c),
            metalness=float(metal_lvl),
            reflection_strength=float(refl_s),
            seamless=bool(is_seamless),
            normal_format="directx",
            log=logger,
        )
        holder["res"] = res
        return res.zip_path

    for st, done_path, lines in stream_task(_run):
        res = holder.get("res") if done_path else None
        if res is not None:
            yield (
                st,
                str(res.paths["basecolor"]),
                str(res.paths["roughness"]),
                str(res.paths["metalness"]),
                str(res.paths["normal"]),
                str(res.paths["bump"]),
                str(res.paths["displacement"]),
                str(res.paths["reflection"]),
                str(res.paths["specular"]),
                str(res.zip_path),
                lines,
            )
        else:
            yield (
                st,
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                lines,
            )


def build_pbr_tab() -> None:
    """Build the flat (0-accordion) V-Ray for 3ds Max PBR Maps tab under Tools & 3D."""
    default_preset = artifacts.PRESETS["balanced"]
    with gr.Tab("🧱 PBR Maps", id="pbr"):
        gr.Markdown(
            "### V-Ray for 3ds Max PBR Generator (DirectX Normals)\n"
            "**VRayMtl (Metallic / Roughness):** set **Reflect** = white (`255`, Fresnel ON) and enable **BRDF → Use roughness**. "
            "Plug **Base Color** → `Diffuse` *(sRGB)* · **Roughness** → `RGlossiness` *(Linear, white = matte)* · "
            "**Metalness** → `Metalness` *(Linear, white = metal)* · **Normal** → `VRayNormalMap` → `Bump` "
            "*(Linear, DirectX `-Y` native — no green flip needed)* · **Bump** → `VRayMtl Bump` / `Additional bump` "
            "*(Linear, micro-relief)* · **Displacement** → `VRayDisplacementMod` *(Linear, halo-free macro elevation)*. "
            "Also exports **Reflection** & **Specular** *(Linear)* for classic V-Ray / custom Reflect setups."
        )

        def _install_status() -> str:
            parts: list[str] = []
            if artifacts.tatami_ready():
                parts.append("✅ **Comfy Tatami** (Native `sd.cpp` · Apache-2.0)")
            if artifacts.ready():
                parts.append("✅ **Marigold v1** (PyTorch FP16)")
            if parts:
                return " · ".join(parts)
            return "Optional AI engines not installed yet (Fast analytical is ready right away)."

        with gr.Row():
            mode = gr.Radio(
                [
                    ("Fast analytical (instant · full resolution · 0 download)", "analytical"),
                    ("Comfy Tatami · Native sd.cpp PBR (SOTA · seamless wrap · float32 Height · zero venv)", "tatami"),
                    ("AI PBR · Marigold v1 (PyTorch FP16 · Albedo, Roughness, Metalness, Normals)", "ai"),
                ],
                value="analytical",
                label="Extraction engine",
                elem_id="pbr-mode",
                scale=3,
            )
            with gr.Column(scale=2):
                with gr.Row():
                    install_tatami = gr.Button(
                        "Install Comfy Tatami (Native sd.cpp)",
                        size="sm",
                        elem_id="pbr-install-tatami",
                    )
                    install = gr.Button(
                        "Install / repair Marigold AI (~4.3 GB)",
                        size="sm",
                        elem_id="pbr-install",
                    )
                installed = gr.Markdown(
                    _install_status(),
                    elem_id="pbr-installed",
                )

        with gr.Row():
            with gr.Column(scale=3):
                source = gr.Image(
                    label="Source texture",
                    type="filepath",
                    height=300,
                    buttons=widgets.IMAGE_BUTTONS,
                    elem_id="pbr-source",
                )
                with gr.Row():
                    preset = gr.Dropdown(
                        list(artifacts.PRESET_CHOICES),
                        value=default_preset.key,
                        label="Material preset",
                        elem_id="pbr-preset",
                        scale=2,
                    )
                    seamless = gr.Checkbox(
                        value=False,
                        label="Seamless / tileable texture",
                        elem_id="pbr-seamless",
                        scale=1,
                    )

                with gr.Group():
                    with gr.Row():
                        delight_strength = gr.Slider(
                            0.0, 1.0, step=0.05, value=default_preset.delight_strength,
                            label="Delight Base Color (remove shadows)",
                        )
                        detail_preserve = gr.Slider(
                            0.0, 1.0, step=0.05, value=default_preset.detail_preserve,
                            label="Micro-detail preservation",
                        )
                    with gr.Row():
                        normal_strength = gr.Slider(
                            0.2, 5.0, step=0.1, value=default_preset.normal_strength,
                            label="Normal strength (DirectX -Y)",
                        )
                        height_contrast = gr.Slider(
                            0.2, 3.0, step=0.05, value=default_preset.height_contrast,
                            label="Bump / Displacement contrast",
                        )
                    with gr.Row():
                        roughness = gr.Slider(
                            0.0, 1.0, step=0.02, value=default_preset.roughness,
                            label="Roughness (0 = mirror · 1 = matte)",
                        )
                        roughness_contrast = gr.Slider(
                            0.2, 2.5, step=0.05, value=default_preset.roughness_contrast,
                            label="Roughness contrast",
                        )
                    with gr.Row():
                        metalness = gr.Slider(
                            0.0, 1.0, step=0.05, value=default_preset.metalness,
                            label="Metalness (0 = non-metal · 1 = bare metal)",
                        )
                        reflection_strength = gr.Slider(
                            0.0, 2.0, step=0.05, value=default_preset.reflection_strength,
                            label="Reflection / Specular strength",
                        )

                with gr.Row():
                    run = gr.Button(
                        "🧱 Generate V-Ray PBR maps",
                        variant="primary",
                        size="lg",
                        scale=3,
                        elem_id="pbr-run",
                    )
                    stop = gr.Button("⏹️ Stop", variant="stop", scale=1)
                status = gr.Markdown("", elem_id="pbr-status")

            with gr.Column(scale=5):
                with gr.Row():
                    out_basecolor = gr.Image(
                        label="Base Color (Diffuse · sRGB)",
                        height=210,
                        format="png",
                        buttons=widgets.IMAGE_BUTTONS,
                        elem_id="pbr-out-basecolor",
                    )
                    out_roughness = gr.Image(
                        label="Roughness (Use roughness · Linear)",
                        height=210,
                        format="png",
                        buttons=widgets.IMAGE_BUTTONS,
                        elem_id="pbr-out-roughness",
                    )
                    out_metalness = gr.Image(
                        label="Metalness (Linear)",
                        height=210,
                        format="png",
                        buttons=widgets.IMAGE_BUTTONS,
                        elem_id="pbr-out-metalness",
                    )
                    out_normal = gr.Image(
                        label="Normal (DirectX -Y · Linear)",
                        height=210,
                        format="png",
                        buttons=widgets.IMAGE_BUTTONS,
                        elem_id="pbr-out-normal",
                    )
                with gr.Row():
                    out_bump = gr.Image(
                        label="Bump (Micro-relief · Linear)",
                        height=210,
                        format="png",
                        buttons=widgets.IMAGE_BUTTONS,
                        elem_id="pbr-out-bump",
                    )
                    out_displacement = gr.Image(
                        label="Displacement (Macro height · Linear)",
                        height=210,
                        format="png",
                        buttons=widgets.IMAGE_BUTTONS,
                        elem_id="pbr-out-displacement",
                    )
                    out_reflection = gr.Image(
                        label="Reflection (Linear)",
                        height=210,
                        format="png",
                        buttons=widgets.IMAGE_BUTTONS,
                        elem_id="pbr-out-reflection",
                    )
                    out_specular = gr.Image(
                        label="Specular (F0 · Linear)",
                        height=210,
                        format="png",
                        buttons=widgets.IMAGE_BUTTONS,
                        elem_id="pbr-out-specular",
                    )
                zip_out = gr.File(
                    label="Complete V-Ray PBR pack (.zip — Base Color, Roughness, Metalness, Normal DX, Bump, Displacement, Reflection & Specular)",
                    elem_id="pbr-zip",
                )
                log = gr.Textbox(
                    label="Log",
                    lines=6,
                    autoscroll=True,
                    elem_classes="log-box",
                    elem_id="pbr-log",
                )

        preset.change(
            _apply_preset,
            inputs=[preset],
            outputs=[
                delight_strength,
                detail_preserve,
                normal_strength,
                height_contrast,
                roughness,
                roughness_contrast,
                metalness,
                reflection_strength,
            ],
            queue=False,
        )

        def _install_tatami():
            for st, _, lines in stream_task(
                lambda logger: model_catalog.install("addon:pbr", variant="tatami", log=logger)
            ):
                yield st, _install_status(), lines

        def _install_ai():
            for st, _, lines in stream_task(
                lambda logger: model_catalog.install("addon:pbr", variant="marigold", log=logger)
            ):
                yield st, _install_status(), lines

        install_tatami.click(
            _install_tatami,
            outputs=[status, installed, log],
            **widgets.GPU_QUEUE,
        )
        install.click(
            _install_ai,
            outputs=[status, installed, log],
            **widgets.GPU_QUEUE,
        )

        evt = run.click(
            generate_pbr_stream,
            inputs=[
                source,
                mode,
                delight_strength,
                detail_preserve,
                normal_strength,
                height_contrast,
                roughness,
                roughness_contrast,
                metalness,
                reflection_strength,
                seamless,
            ],
            outputs=[
                status,
                out_basecolor,
                out_roughness,
                out_metalness,
                out_normal,
                out_bump,
                out_displacement,
                out_reflection,
                out_specular,
                zip_out,
                log,
            ],
            **widgets.GPU_QUEUE,
        )
        widgets.stop_into_log(stop, pbr_engine.cancel, log, [evt])
