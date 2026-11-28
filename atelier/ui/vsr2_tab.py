"""Kandinsky 6.0 VSR 2.0 video & image super-resolution UI tab (0 accordions)."""
from __future__ import annotations

from pathlib import Path

import gradio as gr

from .. import vsr2 as artifacts, model_catalog
from ..engine import vsr2
from . import widgets
from .media_tabs import seed_source_preview, stream_task


def size_info(source, scale) -> str:
    if not source:
        return "Import a video or image to see the output dimensions."
    try:
        w, h = vsr2.source_dimensions(Path(source))
        target = vsr2.target_size((w, h), float(scale or artifacts.DEFAULT_SCALE))
        return f"{w} × {h} → **{target[0]} × {target[1]} px** (×{float(scale):g})."
    except Exception as exc:  # noqa: BLE001
        return str(exc)


def build_vsr2_tab() -> None:
    """Build the Kandinsky VSR 2.0 tab under Tools & 3D (flat layout, 0 accordions)."""
    with gr.Tab("🎞️ Kandinsky VSR 2.0", id="vsr2"):
        gr.Markdown(
            "### Kandinsky 6.0 VSR 2.0 · Distilled 2-step Video & Image Upscaler\n"
            "Latent-upscaler + rectified-flow super-resolution (**×2 / ×2.25 / ×4**) in **2 steps/tile** "
            "via Diffusers `Kandinsky6SRPipeline` (preserves video soundtrack; sequential offload fits 11–12 GB GPUs)."
        )
        with gr.Row():
            install = gr.Button(
                "Install / repair Kandinsky VSR 2.0 (~17.5 GB weights)",
                size="sm",
                elem_id="vsr2-install",
            )
            installed = gr.Markdown(
                "Installed." if artifacts.ready() else
                "Install once: isolated Diffusers >= 0.42 runtime + 17.45 GB of pinned weights. Also in Models.",
                elem_id="vsr2-installed",
            )

        with gr.Row():
            with gr.Column(scale=3):
                source = gr.File(
                    label="Source video or image (MP4 / MOV / PNG / JPG)",
                    file_types=sorted(vsr2.VIDEOS | vsr2.IMAGES),
                    type="filepath",
                    elem_id="vsr2-source",
                )
                preview = gr.Image(
                    label="Source preview",
                    interactive=False,
                    visible=False,
                    height=220,
                    buttons=widgets.IMAGE_VIEW_ONLY,
                    elem_id="vsr2-preview",
                )
                source_info = gr.Markdown()
                with gr.Row():
                    scale = gr.Radio(
                        [("×2 (faster)", 2), ("×2.25", 2.25), ("×4 (ultra)", 4)],
                        value=artifacts.DEFAULT_SCALE,
                        label="Upscale factor",
                        elem_id="vsr2-scale",
                        scale=2,
                    )
                    steps = gr.Slider(
                        1, 6, step=1, value=artifacts.DEFAULT_STEPS,
                        label="Steps per tile (2 distilled default)",
                        scale=2,
                    )
                dimensions = gr.Markdown(
                    "Import a video or image to see the output dimensions.",
                    elem_id="vsr2-size",
                )
                with gr.Group():
                    with gr.Row():
                        noise_scale = gr.Slider(
                            0.1, 1.0, step=0.05, value=0.7,
                            label="Detail noise scale (default 0.7)",
                            scale=2,
                        )
                        overlap = gr.Slider(
                            0.0, 0.5, step=0.05, value=0.2,
                            label="Tile overlap",
                            scale=2,
                        )
                    with gr.Row():
                        seed = gr.Number(value=42, precision=0, label="Seed (-1 = random)", scale=1)
                        dtype = gr.Radio(
                            [("Auto (FP16 Turing / BF16 Ampere+)", "auto"),
                             ("FP16", "fp16"),
                             ("BF16", "bf16")],
                            value="auto",
                            label="Precision",
                            scale=2,
                        )
                        memory_mode = gr.Radio(
                            [("Auto", "auto"),
                             ("Sequential offload (11-12 GB)", "sequential"),
                             ("Model offload (16-20 GB)", "model"),
                             ("Keep on GPU (24 GB+)", "gpu")],
                            value="auto",
                            label="Memory placement",
                            scale=2,
                        )

                with gr.Row():
                    run = gr.Button("🚀 Upscale with Kandinsky VSR 2.0", variant="primary", scale=3, elem_id="vsr2-run")
                    stop = gr.Button("⏹️ Stop", variant="stop", scale=1)
                status = gr.Markdown("", elem_id="vsr2-status")

            with gr.Column(scale=4):
                result_video = gr.Video(
                    label="Upscaled video (audio preserved)",
                    visible=False,
                    elem_id="vsr2-video-result",
                )
                result_image = gr.Image(
                    label="Upscaled image",
                    type="filepath",
                    buttons=widgets.IMAGE_BUTTONS,
                    visible=True,
                    elem_id="vsr2-image-result",
                )
                download = gr.File(label="Download output", interactive=False, elem_id="vsr2-file")
                log = gr.Textbox(
                    label="Log",
                    lines=10,
                    autoscroll=True,
                    elem_classes="log-box",
                    elem_id="vsr2-log",
                )

        def refresh_status():
            return (
                "Installed." if artifacts.ready() else
                "Install once: isolated Diffusers >= 0.42 runtime + 17.45 GB of pinned weights. Also in Models."
            )

        def install_action():
            yield "Installing Kandinsky VSR 2.0…", "", refresh_status()
            for state, _, text in stream_task(lambda report: model_catalog.install("addon:vsr2", log=report)):
                yield state, text, refresh_status()

        install.click(install_action, outputs=[status, log, installed], **widgets.GPU_QUEUE)
        source.change(seed_source_preview, inputs=source, outputs=[preview, source_info], queue=False)
        for trigger in (source.change, scale.change):
            trigger(size_info, inputs=[source, scale], outputs=dimensions, queue=False)

        def run_vsr2(src, sc, st, ns, ov, s, dt, mem):
            is_vid = bool(src) and Path(src).suffix.lower() in vsr2.VIDEOS
            for state, path, text in stream_task(
                lambda report: vsr2.upscale(
                    src,
                    scale=float(sc),
                    steps=int(st),
                    noise_scale=float(ns),
                    overlap=float(ov),
                    seed=int(s) if s is not None else 42,
                    dtype=dt,
                    memory_mode=mem,
                    log=report,
                )
            ):
                if path:
                    if is_vid:
                        yield (
                            state,
                            gr.update(value=path, visible=True),
                            gr.update(visible=False),
                            path,
                            text,
                        )
                    else:
                        yield (
                            state,
                            gr.update(visible=False),
                            gr.update(value=path, visible=True),
                            path,
                            text,
                        )
                else:
                    yield state, gr.update(), gr.update(), gr.update(), text

        evt = run.click(
            run_vsr2,
            inputs=[source, scale, steps, noise_scale, overlap, seed, dtype, memory_mode],
            outputs=[status, result_video, result_image, download, log],
            **widgets.GPU_QUEUE,
        )
        widgets.stop_into_status(stop, vsr2.JOB.cancel, status, [evt])
