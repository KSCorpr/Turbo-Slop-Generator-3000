"""LTX-2.5 22B Audio+Video workspace under Tools & 3D (native sd-cli)."""
from __future__ import annotations

import gradio as gr

from .. import ltx_video as catalog
from .. import settings
from ..engine import ltx_video as engine
from ..engine.local_jobs import LocalJob
from . import widgets

_JOB = LocalJob()

_VARIANT_CHOICES = [
    ("Auto (Distilled UD-Q3_K_XL · 11–12 GB recommended)", "auto"),
    *catalog.VARIANTS,
]


def _effective_variant(choice: str) -> str:
    return catalog.preferred(settings.load_prefs()) if choice == "auto" else choice


def _status_text(variant_choice: str = "auto") -> str:
    variant = _effective_variant(variant_choice)
    spec = catalog.get_spec(variant)
    if catalog.ready(variant, include_audio=True, include_upscaler=True):
        return (
            f"✅ **LTX-2.5 ({spec.key}) SHA-256 verified weights are ready** "
            "(transformer + Gemma 4 12B Q4_K_M/Q6_K + Conv VAE + Audio VAE + ×2 Spatial Upscaler)."
        )
    total = catalog.total_size_gb(variant, include_audio=True, include_upscaler=True)
    return (
        f"⚠️ **LTX-2.5 ({spec.key}) pack not installed** (~{total:.1f} GB total, 100% ungated; "
        f"{catalog.SHARED_SIZE_GB:.1f} GB shared Gemma 4 + VAEs + ×2 upscaler across all variants). "
        "Click **Install / verify LTX-2.5 pack** below."
    )


def _variant_defaults(choice: str):
    variant = _effective_variant(choice)
    spec = catalog.get_spec(variant)
    return (
        _status_text(choice),
        gr.update(value=spec.default_steps, interactive=not spec.distilled),
        gr.update(value=spec.default_cfg, interactive=not spec.distilled),
        gr.update(
            interactive=not spec.distilled,
            value="" if spec.distilled else engine.DEFAULT_NEGATIVE,
        ),
    )


def build_ltx_video_tab(tab_id: str = "ltx-2.5-video") -> None:
    """Build the LTX-2.5 22B Audio+Video tab under Tools & 3D (flat layout, 0 accordions)."""
    with gr.Tab("🎬 LTX-2.5 Video + Audio", id=tab_id):
        gr.Markdown(
            "### LTX-2.5 · 22B Synchronized Audio + Video (native `sd-cli` · 100% ungated GGUF)\n"
            "Generates **24 fps video + synchronized stereo audio** in one pass — **Text-to-Video**, "
            "**Image-to-Video**, **First/Last-Frame interpolation**, and **multi-shot scenes**. "
            "**Distilled** runs in **8 steps (+ 3-step ×2 spatial latent hires)** at CFG 1.0 (~6–10× faster than H3) "
            "using Unsloth Dynamic 2.0 GGUF + Gemma 4 12B Q4_K_M/Q6_K tuned for **11–12 GB VRAM + 64 GB RAM**."
        )

        with gr.Group():
            with gr.Row():
                variant = gr.Dropdown(
                    _VARIANT_CHOICES,
                    value="auto",
                    label="LTX-2.5 checkpoint",
                    elem_id="ltx-variant",
                    scale=3,
                )
                install_btn = gr.Button(
                    "Install / verify LTX-2.5 pack",
                    variant="secondary",
                    elem_id="ltx-install",
                    scale=1,
                )
            pack_status = gr.Markdown(_status_text("auto"), elem_id="ltx-status")

        with gr.Row():
            with gr.Column(scale=3):
                prompt = gr.Textbox(
                    label="Prompt (describe visuals, camera moves, cuts AND sound / dialogue)",
                    placeholder=(
                        "Wide cinematic tracking shot of a red vintage convertible driving along a coastal cliff road "
                        "at golden hour, ocean waves crashing far below, engine purring warmly and sea wind rushing..."
                    ),
                    lines=4,
                    elem_id="ltx-prompt",
                )
                negative = gr.Textbox(
                    label="Negative prompt (Dev checkpoint only — CFG 1.0 Distilled ignores negative)",
                    value="",
                    placeholder=engine.DEFAULT_NEGATIVE,
                    interactive=False,
                    lines=1,
                    elem_id="ltx-negative",
                )

                with gr.Row():
                    first_frame = gr.Image(
                        label="First frame (optional — Image-to-Video)",
                        type="filepath",
                        height=190,
                        buttons=widgets.IMAGE_BUTTONS,
                        elem_id="ltx-first-frame",
                    )
                    last_frame = gr.Image(
                        label="Last frame (optional — requires First frame)",
                        type="filepath",
                        height=190,
                        buttons=widgets.IMAGE_BUTTONS,
                        elem_id="ltx-last-frame",
                    )

                with gr.Row():
                    resolution = gr.Dropdown(
                        list(engine.RESOLUTIONS),
                        value="640x384",
                        label="Base resolution",
                        elem_id="ltx-resolution",
                        scale=2,
                    )
                    frames = gr.Dropdown(
                        list(engine.FRAME_CHOICES),
                        value=121,
                        label="Duration (24 fps · 8k+1)",
                        elem_id="ltx-frames",
                        scale=1,
                    )

                with gr.Row():
                    steps = gr.Slider(
                        minimum=4,
                        maximum=40,
                        step=1,
                        value=8,
                        interactive=False,
                        label="Steps (Distilled fixed 8 · Dev 20–30)",
                        elem_id="ltx-steps",
                    )
                    cfg_scale = gr.Slider(
                        minimum=1.0,
                        maximum=7.0,
                        step=0.5,
                        value=1.0,
                        interactive=False,
                        label="CFG (Distilled 1.0 · Dev 3.0)",
                        elem_id="ltx-cfg",
                    )
                    seed = gr.Number(
                        value=-1,
                        precision=0,
                        label="Seed (-1 = random)",
                        elem_id="ltx-seed",
                    )

                with gr.Row():
                    enable_audio = gr.Checkbox(
                        value=True,
                        label="Synchronized stereo audio",
                        elem_id="ltx-audio",
                    )
                    hires_upscale = gr.Checkbox(
                        value=True,
                        label="×2 Spatial Latent Hires (e.g. 640×384 → 1280×768)",
                        elem_id="ltx-hires",
                    )
                    spark_attn = gr.Checkbox(
                        value=False,
                        label="Spark-Attn (Ampere RTX 30xx+ · build 1231+)",
                        elem_id="ltx-spark-attn",
                    )

                with gr.Row():
                    run_btn = gr.Button(
                        "Generate LTX-2.5 video",
                        variant="primary",
                        elem_id="ltx-run",
                        scale=2,
                    )
                    stop_btn = gr.Button(
                        "Stop",
                        variant="stop",
                        elem_id="ltx-stop",
                        scale=1,
                    )

            with gr.Column(scale=2):
                out_video = gr.Video(
                    label="Generated video (MP4 + AAC audio)",
                    elem_id="ltx-output",
                )
                run_status = gr.Markdown("", elem_id="ltx-run-status")
                log_box = gr.Textbox(
                    label="Engine log",
                    lines=14,
                    max_lines=22,
                    interactive=False,
                    elem_classes="log-box",
                    elem_id="ltx-log",
                )

        variant.change(
            _variant_defaults,
            inputs=[variant],
            outputs=[pack_status, steps, cfg_scale, negative],
            queue=False,
        )

        def install_ltx_video(var_choice):
            selected = _effective_variant(var_choice)

            def _do(log):
                with _JOB.session():
                    catalog.verified(
                        selected,
                        include_audio=True,
                        include_upscaler=True,
                        download=True,
                        check=_JOB.check,
                        log=log,
                    )
                return _status_text(var_choice)

            for state, val, log_txt in widgets.stream_result(_do):
                if state == "Completed.":
                    yield val, state, log_txt
                elif state.startswith("Failed:"):
                    yield _status_text(var_choice), state, log_txt
                else:
                    yield gr.update(), state, log_txt

        install_btn.click(
            install_ltx_video,
            inputs=[variant],
            outputs=[pack_status, run_status, log_box],
            **widgets.GPU_QUEUE,
        )

        def do_ltx_video(
            prompt_txt,
            neg_txt,
            var_choice,
            first_img,
            last_img,
            res_val,
            frame_val,
            steps_val,
            cfg_val,
            seed_val,
            audio_on,
            hires_on,
            spark_on,
        ):
            def _do(log):
                with _JOB.session():
                    return engine.render(
                        prompt_txt,
                        variant=var_choice,
                        negative=neg_txt,
                        resolution=res_val,
                        frames=int(frame_val),
                        steps=int(steps_val),
                        cfg_scale=float(cfg_val),
                        seed=-1 if seed_val is None else int(seed_val),
                        first_frame=first_img,
                        last_frame=last_img,
                        enable_audio=bool(audio_on),
                        hires_upscale=bool(hires_on),
                        spark_attn=bool(spark_on),
                        log=log,
                        check=_JOB.check,
                    )

            for state, val, log_txt in widgets.stream_result(_do):
                if state == "Completed." and val is not None:
                    mp4_path, used_seed = val
                    yield str(mp4_path), f"✅ Done (seed {used_seed}) — `{mp4_path.name}`", log_txt
                else:
                    yield gr.update(), state, log_txt

        run_btn.click(
            do_ltx_video,
            inputs=[
                prompt,
                negative,
                variant,
                first_frame,
                last_frame,
                resolution,
                frames,
                steps,
                cfg_scale,
                seed,
                enable_audio,
                hires_upscale,
                spark_attn,
            ],
            outputs=[out_video, run_status, log_box],
            **widgets.GPU_QUEUE,
        )

        stop_btn.click(
            lambda: (_JOB.cancel(), "Canceling LTX-2.5 job…")[1],
            outputs=[run_status],
            queue=False,
        )
