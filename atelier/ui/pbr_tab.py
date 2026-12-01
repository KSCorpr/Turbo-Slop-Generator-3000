"""PBR material map generator tab (Color, Normal, Bump, Roughness, Specular, Reflection)."""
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
        p.bump_contrast,
        p.normal_strength,
        p.detail_preserve,
        p.roughness_bias,
        p.roughness_contrast,
        p.metallic_bias,
        p.specular_strength,
        p.reflection_strength,
        p.invert_bump,
        p.invert_roughness,
    )


def build_pbr_tab() -> None:
    """Build the flat (0-accordion) PBR Maps tab under Tools & 3D."""
    default_preset = artifacts.PRESETS["balanced"]
    with gr.Tab("🧱 PBR Maps", id="pbr"):
        gr.Markdown(
            "### PBR Material Map Generator\n"
            "Extract **Color (Albedo)**, **Normal**, **Bump (Height)**, **Roughness**, "
            "**Specular**, and **Reflection** maps (plus **Metallic** & **AO** in the ZIP pack) "
            "from any texture. **Fast analytical** works instantly at full native resolution "
            "(2K / 4K / 8K, 0 download); optional **AI PBR** uses public Marigold IID + Normals "
            "fused with full-res micro-detail."
        )

        with gr.Row():
            mode = gr.Radio(
                [
                    ("Fast analytical (instant · full resolution · 0 download)", "analytical"),
                    ("AI PBR · Marigold IID + Normals (de-lit Albedo, Roughness, Metallic, Normals)", "ai"),
                ],
                value="analytical",
                label="Extraction engine",
                elem_id="pbr-mode",
                scale=3,
            )
            with gr.Column(scale=2):
                install = gr.Button(
                    "Install / repair AI PBR (~4.3 GB FP16 weights)",
                    size="sm",
                    elem_id="pbr-install",
                )
                installed = gr.Markdown(
                    "AI PBR installed." if artifacts.ready() else
                    "Optional AI PBR not installed yet (Fast analytical is ready right away).",
                    elem_id="pbr-installed",
                )

        with gr.Row():
            with gr.Column(scale=3):
                source = gr.Image(
                    label="Source texture",
                    type="pil",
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
                    normal_format = gr.Radio(
                        [
                            ("OpenGL (+Y · Blender / Godot)", "opengl"),
                            ("DirectX (-Y · Unreal / Unity)", "directx"),
                        ],
                        value="opengl",
                        label="Normal convention",
                        elem_id="pbr-normal-format",
                        scale=2,
                    )

                with gr.Group():
                    with gr.Row():
                        seamless = gr.Checkbox(
                            value=True,
                            label="Seamless / tileable (wrap edges)",
                            elem_id="pbr-seamless",
                        )
                        invert_bump = gr.Checkbox(
                            value=default_preset.invert_bump,
                            label="Invert Bump / Height",
                            elem_id="pbr-invert-bump",
                        )
                        invert_roughness = gr.Checkbox(
                            value=default_preset.invert_roughness,
                            label="Invert Roughness (Glossiness)",
                            elem_id="pbr-invert-roughness",
                        )
                    with gr.Row():
                        delight_strength = gr.Slider(
                            0.0, 1.0, step=0.05, value=default_preset.delight_strength,
                            label="Delight Color (remove shadows)",
                        )
                        detail_preserve = gr.Slider(
                            0.0, 1.0, step=0.05, value=default_preset.detail_preserve,
                            label="Micro-detail preservation",
                        )
                    with gr.Row():
                        normal_strength = gr.Slider(
                            0.2, 5.0, step=0.1, value=default_preset.normal_strength,
                            label="Normal strength",
                        )
                        bump_contrast = gr.Slider(
                            0.2, 3.0, step=0.05, value=default_preset.bump_contrast,
                            label="Bump contrast",
                        )
                    with gr.Row():
                        roughness_bias = gr.Slider(
                            0.0, 1.0, step=0.02, value=default_preset.roughness_bias,
                            label="Roughness bias",
                        )
                        roughness_contrast = gr.Slider(
                            0.2, 2.5, step=0.05, value=default_preset.roughness_contrast,
                            label="Roughness contrast",
                        )
                    with gr.Row():
                        specular_strength = gr.Slider(
                            0.0, 2.0, step=0.05, value=default_preset.specular_strength,
                            label="Specular strength",
                        )
                        reflection_strength = gr.Slider(
                            0.0, 2.0, step=0.05, value=default_preset.reflection_strength,
                            label="Reflection strength",
                        )
                        metallic_bias = gr.Slider(
                            0.0, 1.0, step=0.05, value=default_preset.metallic_bias,
                            label="Metallic / Reflectance prior",
                        )

                with gr.Row():
                    run = gr.Button(
                        "🧱 Generate PBR maps",
                        variant="primary",
                        size="lg",
                        scale=3,
                        elem_id="pbr-run",
                    )
                    stop = gr.Button("⏹️ Stop", variant="stop", scale=1)
                status = gr.Markdown("", elem_id="pbr-status")

            with gr.Column(scale=5):
                with gr.Row():
                    out_color = gr.Image(
                        label="Color (Albedo)",
                        height=230,
                        format="png",
                        buttons=widgets.IMAGE_BUTTONS,
                        elem_id="pbr-out-color",
                    )
                    out_normal = gr.Image(
                        label="Normal",
                        height=230,
                        format="png",
                        buttons=widgets.IMAGE_BUTTONS,
                        elem_id="pbr-out-normal",
                    )
                    out_bump = gr.Image(
                        label="Bump (Height)",
                        height=230,
                        format="png",
                        buttons=widgets.IMAGE_BUTTONS,
                        elem_id="pbr-out-bump",
                    )
                with gr.Row():
                    out_roughness = gr.Image(
                        label="Roughness",
                        height=230,
                        format="png",
                        buttons=widgets.IMAGE_BUTTONS,
                        elem_id="pbr-out-roughness",
                    )
                    out_specular = gr.Image(
                        label="Specular",
                        height=230,
                        format="png",
                        buttons=widgets.IMAGE_BUTTONS,
                        elem_id="pbr-out-specular",
                    )
                    out_reflection = gr.Image(
                        label="Reflection",
                        height=230,
                        format="png",
                        buttons=widgets.IMAGE_BUTTONS,
                        elem_id="pbr-out-reflection",
                    )
                zip_out = gr.File(
                    label="Complete PBR pack (.zip — includes Color, Normal, Bump, Roughness, Specular, Reflection, Metallic & AO)",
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
                bump_contrast,
                normal_strength,
                detail_preserve,
                roughness_bias,
                roughness_contrast,
                metallic_bias,
                specular_strength,
                reflection_strength,
                invert_bump,
                invert_roughness,
            ],
            queue=False,
        )

        def _install_ai():
            for st, _, lines in stream_task(lambda logger: model_catalog.install("addon:pbr", log=logger)):
                done = "AI PBR installed." if artifacts.ready() else (
                    "Optional AI PBR not installed yet (Fast analytical is ready right away)."
                )
                yield st, done, lines

        install.click(
            _install_ai,
            outputs=[status, installed, log],
            **widgets.GPU_QUEUE,
        )

        def _generate(
            img,
            engine_mode,
            delight,
            bump_c,
            norm_s,
            detail_p,
            rough_b,
            rough_c,
            metal_b,
            spec_s,
            refl_s,
            is_seamless,
            norm_fmt,
            inv_bump,
            inv_rough,
        ):
            if img is None:
                raise gr.Error("Load a texture image first.")
            for st, res, lines in stream_task(
                lambda logger: pbr_engine.generate_pbr(
                    img,
                    mode=engine_mode,
                    delight_strength=float(delight),
                    bump_contrast=float(bump_c),
                    normal_strength=float(norm_s),
                    detail_preserve=float(detail_p),
                    roughness_bias=float(rough_b),
                    roughness_contrast=float(rough_c),
                    metallic_bias=float(metal_b),
                    specular_strength=float(spec_s),
                    reflection_strength=float(refl_s),
                    seamless=bool(is_seamless),
                    normal_format=str(norm_fmt),
                    invert_bump=bool(inv_bump),
                    invert_roughness=bool(inv_rough),
                    log=logger,
                )
            ):
                if res is not None:
                    yield (
                        st,
                        str(res.paths["color"]),
                        str(res.paths["normal"]),
                        str(res.paths["bump"]),
                        str(res.paths["roughness"]),
                        str(res.paths["specular"]),
                        str(res.paths["reflection"]),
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
                        lines,
                    )

        evt = run.click(
            _generate,
            inputs=[
                source,
                mode,
                delight_strength,
                bump_contrast,
                normal_strength,
                detail_preserve,
                roughness_bias,
                roughness_contrast,
                metallic_bias,
                specular_strength,
                reflection_strength,
                seamless,
                normal_format,
                invert_bump,
                invert_roughness,
            ],
            outputs=[
                status,
                out_color,
                out_normal,
                out_bump,
                out_roughness,
                out_specular,
                out_reflection,
                zip_out,
                log,
            ],
            **widgets.GPU_QUEUE,
        )
        widgets.stop_into_log(stop, pbr_engine.cancel, log, [evt])
