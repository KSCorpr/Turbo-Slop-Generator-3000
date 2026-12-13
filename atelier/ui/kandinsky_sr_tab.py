"""Kandinsky ImageSR 2.0 one-step diffusion upscaler UI tab."""
from __future__ import annotations

import gradio as gr
from PIL import Image

from .. import kandinsky_sr as artifacts, model_catalog
from ..engine import kandinsky_sr
from . import widgets
from .media_tabs import seed_source_preview, stream_task


def size_info(source, scale, folder=None) -> str:
    try:
        paths = kandinsky_sr.collect_batch_sources(source, folder=folder)
    except ValueError as exc:
        return str(exc)
    if not paths:
        return "Import one or more images (or enter a folder path) to see the output dimensions."
    factor = int(scale)
    if len(paths) == 1:
        try:
            width, height = kandinsky_sr.image_dimensions(paths[0])
            target = kandinsky_sr.target_size((width, height), factor)
            return f"{width} × {height} → **{target[0]} × {target[1]} px** (×{factor})."
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            return str(exc)

    pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for path in paths:
        try:
            dims = kandinsky_sr.image_dimensions(path)
            target = kandinsky_sr.target_size(dims, factor)
            pairs.append((dims, target))
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            return f"{path.name}: {exc}"

    unique_dims = {dims for dims, _ in pairs}
    if len(unique_dims) == 1:
        (w, h), (tw, th) = pairs[0]
        return (
            f"**{len(paths)} images queued** (all {w} × {h} → **{tw} × {th} px**, ×{factor}) "
            "— model loads once."
        )
    sample = ", ".join(
        f"{w}×{h}→{tw}×{th}" for (w, h), (tw, th) in pairs[:3]
    )
    suffix = ", …" if len(pairs) > 3 else ""
    return (
        f"**{len(paths)} images queued** at ×{factor} ({sample}{suffix}) "
        "— model loads once."
    )


def batch_source_preview(source, folder=None):
    hidden = gr.update(value=None, visible=False)
    try:
        paths = kandinsky_sr.collect_batch_sources(source, folder=folder)
    except ValueError as exc:
        return hidden, str(exc)
    if not paths:
        return hidden, ""
    preview_update, info = seed_source_preview(str(paths[0]))
    if len(paths) == 1:
        return preview_update, info
    return (
        preview_update,
        f"Batch: {len(paths)} images queued (previewing 1/{len(paths)}: {paths[0].name}).",
    )


def creativity_info(scale, creativity) -> str:
    factor = 2 if int(scale or 4) == 2 else 4
    level = max(0, min(8, int(creativity if creativity is not None else artifacts.DEFAULT_CREATIVITY)))
    timestep = artifacts.CREATIVITY_TIMESTEPS[factor][level]
    hint = (
        "faithful / minimal invention (best for text & line art)" if level <= 2
        else "calibrated default balance" if level == 4
        else "more invented micro-detail" if level >= 6
        else "moderate detail synthesis"
    )
    return f"Creativity {level}/8 → calibrated `one_step_t = {timestep:g}` at ×{factor} ({hint})."


def build_kandinsky_sr_tab() -> None:
    with gr.Tab("Kandinsky SR 2.0 upscale", id="kandinsky-sr"):
        gr.Markdown(
            "### Kandinsky ImageSR 2.0 · one-step diffusion upscaler\n"
            "Prompt-free 5B one-step super-resolution (×2 / ×4) with 1024 px Hanning-blended tiles and "
            "calibrated creativity levels 0–8 (MIT + Apache-2.0). Deterministic (no seed). "
            "Drop one or multiple images (or a local folder) — for batches, the model loads once and "
            "exports individual PNGs plus a downloadable ZIP archive. Transparency is retained."
        )
        with gr.Row():
            install = gr.Button(
                "Install / repair Kandinsky ImageSR 2.0",
                size="sm",
                elem_id="kandinsky-sr-install",
            )
            installed = gr.Markdown(
                "Installed." if artifacts.ready() else
                "Install once: isolated Diffusers 0.41+ runtime + 10.42 GB of weights. Also available in Models."
            )
        with gr.Row():
            with gr.Column():
                source = gr.File(
                    label="Source image(s) — single or batch",
                    file_count="multiple",
                    file_types=sorted(kandinsky_sr.IMAGES),
                    type="filepath",
                    elem_id="kandinsky-sr-source",
                )
                folder = gr.Textbox(
                    label="Or local folder path (optional batch)",
                    placeholder="e.g. C:\\textures\\raw",
                    info="Optional: process every supported image inside a local folder in a single model load.",
                    elem_id="kandinsky-sr-folder",
                )
                preview = gr.Image(
                    label="Source preview",
                    interactive=False,
                    visible=False,
                    height=260,
                    buttons=widgets.IMAGE_VIEW_ONLY,
                    elem_id="kandinsky-sr-preview",
                )
                source_info = gr.Markdown()
                scale = gr.Radio(
                    [("×2", 2), ("×4 (default)", 4)],
                    value=4,
                    label="Upscale factor",
                    elem_id="kandinsky-sr-scale",
                )
                dimensions = gr.Markdown(
                    "Import one or more images (or enter a folder path) to see the output dimensions.",
                    elem_id="kandinsky-sr-size",
                )
                creativity = gr.Slider(
                    0, 8, step=1, value=artifacts.DEFAULT_CREATIVITY,
                    label="Creativity (calibrated 0–8)",
                    info="0 = faithful (line art / text), 4 = calibrated default, 8 = maximum detail invention.",
                    elem_id="kandinsky-sr-creativity",
                )
                creativity_note = gr.Markdown(
                    creativity_info(4, artifacts.DEFAULT_CREATIVITY),
                    elem_id="kandinsky-sr-creativity-note",
                )
                with gr.Accordion("Memory, precision & tile overlap", open=False):
                    gr.Markdown(
                        "**Auto** checks free VRAM and reserves space for the largest output. "
                        "With StrataRing it can process two tiles per pass and fall back to one "
                        "if memory runs low. Select a manual mode to keep one tile per pass."
                    )
                    memory_mode = gr.Dropdown(
                        [
                            ("Auto (recommended — adapts to free VRAM)", "auto"),
                            ("StrataRing hybrid (pinned 2-slot DMA + interleaved VRAM cache)", "strata"),
                            ("StrataRing pure 2-slot (minimum VRAM · 6–8 GB GPUs)", "strata_pure"),
                            ("Sequential layer offload (Diffusers group offload · <=12 GB GPUs)", "sequential"),
                            ("Model CPU offload (16 GB GPUs)", "model"),
                            ("Full GPU resident (24 GB+ GPUs)", "gpu"),
                        ],
                        value="auto",
                        label="Memory mode",
                    )
                    dtype = gr.Dropdown(
                        [
                            ("Auto (BF16 on Ampere+, FP16 on Turing)", "auto"),
                            ("BF16 (RTX 30xx / 40xx / 50xx)", "bf16"),
                            ("FP16 (RTX 20xx / Turing)", "fp16"),
                        ],
                        value="auto",
                        label="Precision",
                    )
                    overlap = gr.Slider(
                        0.0, 0.5, step=0.05, value=0.25,
                        label="Tile overlap fraction",
                        info="Default 0.25 matches the official benchmark; higher reduces seams at extra cost.",
                    )
                with gr.Row():
                    start = gr.Button(
                        "Upscale with Kandinsky SR 2.0",
                        variant="primary",
                        elem_id="kandinsky-sr-run",
                    )
                    stop = gr.Button("Stop")
            with gr.Column():
                result = gr.Image(
                    label="Upscaled image",
                    interactive=False,
                    format="png",
                    height=480,
                    buttons=widgets.IMAGE_BUTTONS,
                    elem_id="kandinsky-sr-result",
                )
                batch_gallery = gr.Gallery(
                    label="Batch results",
                    buttons=widgets.GALLERY_BUTTONS,
                    columns=4,
                    height=280,
                    visible=False,
                    object_fit="contain",
                    elem_id="kandinsky-sr-gallery",
                )
                download = gr.File(
                    label="Download PNG / Batch ZIP",
                    interactive=False,
                    elem_id="kandinsky-sr-download",
                )
        status = gr.Markdown(elem_id="kandinsky-sr-status")
        log = gr.Textbox(label="Progress", lines=8, autoscroll=True)

        source.change(batch_source_preview, inputs=[source, folder], outputs=[preview, source_info], queue=False)
        folder.change(batch_source_preview, inputs=[source, folder], outputs=[preview, source_info], queue=False)
        source.change(size_info, inputs=[source, scale, folder], outputs=dimensions, queue=False)
        folder.change(size_info, inputs=[source, scale, folder], outputs=dimensions, queue=False)
        scale.change(size_info, inputs=[source, scale, folder], outputs=dimensions, queue=False)
        scale.change(creativity_info, inputs=[scale, creativity], outputs=creativity_note, queue=False)
        creativity.change(creativity_info, inputs=[scale, creativity], outputs=creativity_note, queue=False)

        def install_ksr():
            for state, _, text in stream_task(
                lambda report: model_catalog.install("addon:kandinsky-sr", log=report)
            ):
                yield state, text, (
                    "Installed." if artifacts.ready() else "Installation / download needed."
                )

        def run_upscale(src, fld, sc, creat, ov, dt, mem):
            bundle: dict[str, object] = {}

            def _task(report):
                outputs, dl = kandinsky_sr.upscale_batch(
                    src,
                    int(sc),
                    int(creat),
                    overlap=float(ov),
                    dtype=dt,
                    memory_mode=mem,
                    folder=fld,
                    log=report,
                )
                bundle["outputs"] = outputs
                bundle["download"] = dl
                return dl

            for state, path, text in stream_task(_task):
                if state == "Completed.":
                    outputs = bundle.get("outputs") or []
                    dl = bundle.get("download")
                    if len(outputs) > 1:
                        gallery_items = [(str(p), p.name) for p in outputs]
                        yield (
                            f"Completed ({len(outputs)} images).",
                            str(outputs[0]),
                            gr.update(value=gallery_items, visible=True),
                            str(dl) if dl else path,
                            text,
                        )
                    else:
                        single = str(outputs[0]) if outputs else path
                        yield state, single, gr.update(value=[], visible=False), single, text
                else:
                    yield state, None, gr.update(value=[], visible=False), None, text

        install.click(install_ksr, outputs=[status, log, installed], **widgets.GPU_QUEUE)
        start.click(
            run_upscale,
            inputs=[source, folder, scale, creativity, overlap, dtype, memory_mode],
            outputs=[status, result, batch_gallery, download, log],
            **widgets.GPU_QUEUE,
        )

        def cancel():
            return model_catalog.JOB.cancel() if model_catalog.JOB._busy else kandinsky_sr.JOB.cancel()

        widgets.stop_into_status(stop, cancel, status, [])
