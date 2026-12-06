"""Image-to-SVG tab powered by Baidu Unlimited-SVG (0.5B active MoE, MIT license)."""
from __future__ import annotations

import gradio as gr

from .. import model_catalog, unlimited_svg as artifacts
from ..engine import unlimited_svg as svg_engine
from . import widgets
from .media_tabs import stream_task


def _apply_preset(preset_key: str):
    p = artifacts.PRESETS.get(preset_key, artifacts.PRESETS["cad"])
    return p.temperature, p.max_tokens


def run_unlimited_svg_stream(img, temperature, max_tokens):
    if not img:
        raise gr.Error("Load a source image first.")
    holder: dict[str, svg_engine.SvgResult] = {}

    def _run(logger):
        res = svg_engine.convert_to_svg(
            img,
            temperature=float(temperature),
            max_tokens=int(max_tokens),
            log=logger,
        )
        holder["res"] = res
        return res.svg_path

    for st, done_path, lines in stream_task(_run):
        res = holder.get("res") if done_path else None
        if res is not None:
            summary = f"{st} ({res.size_kb:.1f} KB · {res.element_count} SVG elements)"
            yield (
                summary,
                svg_engine.preview_html(res.svg_code),
                str(res.svg_path),
                res.svg_code,
                lines,
            )
        else:
            yield st, gr.update(), gr.update(), gr.update(), lines


def build_unlimited_svg_tab() -> None:
    """Build the flat (0-accordion) Image-to-SVG tab under Tools & 3D."""
    default_preset = artifacts.PRESETS["cad"]
    with gr.Tab("✒️ Image to SVG", id="unlimited-svg"):
        gr.Markdown(
            "### Unlimited-SVG · Image to Editable Vector Graphics (Baidu · MIT)\n"
            "Redraws logos, CAD drawings, diagrams, charts, flat illustrations, or photos into "
            "structured multi-layer **`.svg`** code using a **2048 × 2048** global encoder and "
            "only **~0.5B active parameters** per token. Keep temperature at **`0.0`** for CAD / "
            "diagrams / logos and raise it to **`0.5–0.8`** for natural scenes or photos."
        )

        with gr.Row():
            install = gr.Button(
                "Install / repair Unlimited-SVG (~6.68 GB · MIT)",
                size="sm",
                elem_id="svg-install",
            )
            installed = gr.Markdown(
                "Unlimited-SVG installed." if artifacts.ready() else
                "Not installed yet — click Install / repair once (isolated Python venv + 6.68 GB weights).",
                elem_id="svg-installed",
            )

        with gr.Row():
            with gr.Column(scale=3):
                source = gr.Image(
                    label="Source image",
                    type="filepath",
                    height=320,
                    buttons=widgets.IMAGE_BUTTONS,
                    elem_id="svg-source",
                )
                preset = gr.Dropdown(
                    list(artifacts.PRESET_CHOICES),
                    value=default_preset.key,
                    label="Vectorization preset",
                    elem_id="svg-preset",
                )
                with gr.Row():
                    temperature = gr.Slider(
                        0.0,
                        1.0,
                        step=0.05,
                        value=default_preset.temperature,
                        label="Sampling temperature (0 = deterministic CAD/logo)",
                        elem_id="svg-temperature",
                    )
                    max_tokens = gr.Slider(
                        4096,
                        30000,
                        step=1024,
                        value=default_preset.max_tokens,
                        label="Max SVG tokens",
                        elem_id="svg-max-tokens",
                    )
                with gr.Row():
                    run = gr.Button(
                        "✒️ Convert image to SVG",
                        variant="primary",
                        size="lg",
                        scale=3,
                        elem_id="svg-run",
                    )
                    stop = gr.Button("⏹️ Stop", variant="stop", scale=1)
                status = gr.Markdown("", elem_id="svg-status")

            with gr.Column(scale=5):
                preview = gr.HTML(
                    value=svg_engine.preview_html(""),
                    label="Rendered SVG preview",
                    elem_id="svg-preview",
                )
                svg_file = gr.File(
                    label="Editable vector output (.svg)",
                    elem_id="svg-file",
                )
                svg_code = gr.Textbox(
                    label="SVG markup",
                    lines=8,
                    max_lines=16,
                    interactive=False,
                    elem_id="svg-code",
                )
                log = gr.Textbox(
                    label="Log",
                    lines=5,
                    autoscroll=True,
                    elem_classes="log-box",
                    elem_id="svg-log",
                )

        preset.change(
            _apply_preset,
            inputs=[preset],
            outputs=[temperature, max_tokens],
            queue=False,
        )

        def install_unlimited_svg():
            for st, _, lines in stream_task(
                lambda logger: model_catalog.install("addon:unlimited-svg", log=logger)
            ):
                done = "Unlimited-SVG installed." if artifacts.ready() else (
                    "Not installed yet — click Install / repair once (isolated Python venv + 6.68 GB weights)."
                )
                yield st, done, lines

        install.click(
            install_unlimited_svg,
            outputs=[status, installed, log],
            **widgets.GPU_QUEUE,
        )

        evt = run.click(
            run_unlimited_svg_stream,
            inputs=[source, temperature, max_tokens],
            outputs=[status, preview, svg_file, svg_code, log],
            **widgets.GPU_QUEUE,
        )
        widgets.stop_into_log(stop, svg_engine.cancel, log, [evt])
