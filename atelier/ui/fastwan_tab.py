"""FastWan 2.2 5B FullAttn video workspace under Tools & 3D (3-step T2V / I2V)."""
from __future__ import annotations

import tempfile
from pathlib import Path

import gradio as gr
from PIL import Image

from .. import fastwan as catalog
from .. import settings
from ..engine import fastwan as engine
from ..engine.local_jobs import LocalJob
from . import widgets

_JOB = LocalJob()

_ASPECT_CHOICES = [
    ("Widescreen 16:9", "wide"),
    ("Portrait 9:16", "portrait"),
    ("Square 1:1", "square"),
]

_QUALITY_CHOICES = [
    ("Draft (640×384 / 512² · fast)", "draft"),
    ("Finish (832×480 / 640² · higher detail)", "finish"),
]

_MOTION_CHOICES = [
    ("Prompt only", "prompt"),
    ("Static tripod", "static"),
    ("Slow push-in", "push"),
    ("Gentle orbit", "orbit"),
    ("Lateral track", "track"),
    ("Crane rise", "rise"),
]

_VARIANT_CHOICES = [
    ("Auto (Q8 on 12 GB · Q6 on 11 GB)", "auto"),
    *catalog.VARIANTS,
]


def _effective_variant(choice: str) -> str:
    return catalog.preferred(settings.load_prefs()) if choice == "auto" else choice


def _status_text(variant_choice: str = "auto") -> str:
    variant = _effective_variant(variant_choice)
    if catalog.ready(variant):
        return f"✅ **FastWan 2.2 ({variant.upper()}) SHA-256 verified weights are ready.**"
    size_hint = "12.9 GB" if variant == "q8" else "11.7 GB"
    return (
        f"⚠️ **FastWan 2.2 ({variant.upper()}) pack not installed** (~{size_hint} total; "
        "UMT5 Q8 + Wan 2.2 VAE are shared between Q6 and Q8). Click **Install / verify FastWan pack** below."
    )


def build_fastwan_tab(tab_id: str = "fastwan-video") -> None:
    """Build the FastWan 2.2 5B tab under Tools & 3D (flat layout, 0 accordions)."""
    with gr.Tab("⚡ FastWan 2.2 Video", id=tab_id):
        gr.Markdown(
            "### FastWan 2.2 · 5B FullAttn (3-step T2V / I2V via native `sd-cli`)\n"
            "Fast 3-step text-to-video or image-to-video at 16 fps using verified GGUF weights "
            "(**Q8** on 12 GB GPUs, **Q6** on 11 GB GPUs), tiled VAE, automatic VRAM retry, "
            "and optional lossless PNG frame sequence export."
        )

        with gr.Group():
            with gr.Row():
                variant = gr.Dropdown(
                    _VARIANT_CHOICES,
                    value="auto",
                    label="Model precision",
                    elem_id="fastwan-variant",
                    scale=2,
                )
                install_btn = gr.Button(
                    "Install / verify FastWan pack",
                    variant="secondary",
                    elem_id="fastwan-install",
                    scale=1,
                )
            pack_status = gr.Markdown(_status_text("auto"), elem_id="fastwan-status")

        with gr.Row():
            with gr.Column(scale=3):
                prompt = gr.Textbox(
                    label="Prompt (scene & motion)",
                    placeholder="Slow dolly through misty pine forest at dawn, shafts of warm sunlight, drifting fog...",
                    lines=3,
                    elem_id="fastwan-prompt",
                )
                start_image = gr.Image(
                    label="First frame (optional — leave empty for Text-to-Video)",
                    type="pil",
                    height=200,
                    buttons=widgets.IMAGE_BUTTONS,
                    elem_id="fastwan-start-image",
                )

                with gr.Row():
                    aspect = gr.Dropdown(
                        _ASPECT_CHOICES,
                        value="wide",
                        label="Aspect ratio",
                        elem_id="fastwan-aspect",
                    )
                    quality = gr.Dropdown(
                        _QUALITY_CHOICES,
                        value="draft",
                        label="Quality",
                        elem_id="fastwan-quality",
                    )
                    seconds = gr.Radio(
                        [(f"{s} s ({s * engine.FPS + 1} frames)", s) for s in (2, 3, 5)],
                        value=3,
                        label="Duration",
                        elem_id="fastwan-seconds",
                    )

                with gr.Row():
                    motion = gr.Dropdown(
                        _MOTION_CHOICES,
                        value="prompt",
                        label="Camera motion",
                        elem_id="fastwan-motion",
                    )
                    seed = gr.Number(
                        value=-1,
                        precision=0,
                        label="Seed (-1 = random)",
                        elem_id="fastwan-seed",
                    )
                    export_png = gr.Checkbox(
                        value=False,
                        label="Export lossless PNG sequence (.zip)",
                        elem_id="fastwan-export-png",
                    )
                    spark_attn = gr.Checkbox(
                        value=False,
                        label="Spark-Attn (Ampere RTX 30xx+ · build 1231+)",
                        elem_id="fastwan-spark-attn",
                    )

                with gr.Row():
                    run_btn = gr.Button(
                        "Generate FastWan video",
                        variant="primary",
                        elem_id="fastwan-run",
                        scale=2,
                    )
                    stop_btn = gr.Button(
                        "Stop",
                        variant="stop",
                        elem_id="fastwan-stop",
                        scale=1,
                    )

            with gr.Column(scale=2):
                out_video = gr.Video(
                    label="Generated video (MP4)",
                    elem_id="fastwan-output",
                )
                out_archive = gr.File(
                    label="PNG frame sequence (.zip)",
                    visible=False,
                    elem_id="fastwan-archive",
                )
                run_status = gr.Markdown("", elem_id="fastwan-run-status")
                log_box = gr.Textbox(
                    label="Engine log",
                    lines=12,
                    max_lines=20,
                    interactive=False,
                    elem_classes="log-box",
                    elem_id="fastwan-log",
                )

        variant.change(_status_text, inputs=[variant], outputs=[pack_status], queue=False)

        def install_fastwan(var_choice):
            selected = _effective_variant(var_choice)

            def _do(log):
                with _JOB.session():
                    catalog.verified(selected, download=True, check=_JOB.check, log=log)
                return _status_text(var_choice)

            for state, val, log_txt in widgets.stream_result(_do):
                if state == "Completed.":
                    yield val, state, log_txt
                elif state.startswith("Failed:"):
                    yield _status_text(var_choice), state, log_txt
                else:
                    yield gr.update(), state, log_txt

        install_btn.click(
            install_fastwan,
            inputs=[variant],
            outputs=[pack_status, run_status, log_box],
            **widgets.GPU_QUEUE,
        )

        def do_fastwan(text, img, asp, qual, secs, mot, sd, var_choice, png_zip, spark_on):
            if not (text or "").strip():
                raise gr.Error("Describe what should move in the shot.")

            def _do(log):
                with _JOB.session():
                    with tempfile.TemporaryDirectory(prefix="fastwan-ui-", dir=str(settings.TMP_DIR)) as tmp:
                        start_path = None
                        if isinstance(img, Image.Image):
                            start_path = Path(tmp) / "first.png"
                            img.save(start_path)
                        mp4, archive, used_seed = engine.render(
                            prompt=text,
                            start=start_path,
                            aspect=asp,
                            quality=qual,
                            seconds=int(secs),
                            motion=mot,
                            seed=int(sd) if sd is not None else -1,
                            variant=var_choice,
                            export_png=bool(png_zip),
                            spark_attn=bool(spark_on),
                            log=log,
                            check=_JOB.check,
                        )
                        return str(mp4), (str(archive) if archive else None), used_seed

            for state, val, log_txt in widgets.stream_result(_do):
                if state == "Completed." and isinstance(val, tuple):
                    vid_path, zip_path, used_seed = val
                    yield (
                        vid_path,
                        gr.update(value=zip_path, visible=bool(zip_path)),
                        f"Saved `{Path(vid_path).name}` (seed {used_seed}).",
                        log_txt,
                    )
                elif state.startswith("Failed:"):
                    yield gr.update(), gr.update(visible=False), state, log_txt
                else:
                    yield gr.update(), gr.update(), state, log_txt

        run_btn.click(
            do_fastwan,
            inputs=[prompt, start_image, aspect, quality, seconds, motion, seed, variant, export_png, spark_attn],
            outputs=[out_video, out_archive, run_status, log_box],
            **widgets.GPU_QUEUE,
        )
        def _stop_fastwan():
            from ..engine import sdcpp as _sdcpp
            _sdcpp.cancel_running()
            return _JOB.cancel()

        stop_btn.click(_stop_fastwan, outputs=[run_status], queue=False)
