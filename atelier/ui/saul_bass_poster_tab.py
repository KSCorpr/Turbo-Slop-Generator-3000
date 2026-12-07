"""Tools & 3D → 1950s Saul Bass Poster Studio (native image-editing models only)."""
from __future__ import annotations

import queue
import threading
from collections import deque

import gradio as gr
from PIL import Image

from .. import h3_image_fidelity, registry, sampling, settings
from ..engine import comfy_backend, saul_bass_poster as engine, sdcpp
from . import widgets


def _stream_runner(fn):
    messages: "queue.Queue[str | None]" = queue.Queue()
    result: dict = {}

    def worker():
        try:
            result["value"] = fn(messages.put)
        except Exception as exc:  # noqa: BLE001
            result["error"] = str(exc)
        finally:
            messages.put(None)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    lines: deque[str] = deque(maxlen=250)
    yield "Working…", None, ""
    done = False
    while not done:
        try:
            item = messages.get(timeout=0.25)
        except queue.Empty:
            continue
        if item is None:
            done = True
        else:
            lines.append(item)
        for _ in range(200):
            try:
                item = messages.get_nowait()
            except queue.Empty:
                break
            if item is None:
                done = True
                break
            lines.append(item)
        if not done:
            yield "Working…", None, "\n".join(lines)
    thread.join()
    if "error" in result:
        yield "Failed: " + result["error"], None, "\n".join(lines)
    else:
        yield "Completed.", result.get("value"), "\n".join(lines)


def _model_info_md(model_id: str) -> str:
    recipe = engine.RECIPES.get(model_id, engine.RECIPES[engine.EDIT_MODEL_IDS[0]])
    prefs = settings.load_prefs()
    m = registry.get_base_model(model_id, prefs)
    backend = "ComfyUI" if prefs.get("generation_backend") == "comfyui" else "sd.cpp"
    ready_str = "✅ Installed" if (m and registry.model_is_ready(m)) else "⚠️ Not installed (download in Models)"
    return f"{ready_str} (backend: `{backend}`) — {recipe.tip}"


def _canvas_note(img, model_id: str, aspect_mode: str) -> str:
    size = img.size if isinstance(img, Image.Image) else None
    tw, th = engine.target_dimensions(size, model_id, aspect_mode=aspect_mode)
    if size is not None:
        return f"Poster `{size[0]}×{size[1]}` → output canvas **`{tw}×{th}` px** (`{tw * th / 1e6:.2f} MP`)."
    return f"Upload a poster to preview canvas size (default **`{tw}×{th}` px**)."


def build_saul_bass_poster_tab(tab_id: str = "saul-bass-poster") -> None:
    """Build Tools & 3D → 1950s Saul Bass Poster Studio (flat 0-accordion layout)."""
    choices, default_model = engine.model_choices()
    default_palette = "vermilion"
    default_recipe = engine.RECIPES[default_model]
    default_prompt, default_neg = engine.ideal_prompt(default_model, default_palette)
    h3_lora_ready = h3_image_fidelity.ready()

    with gr.Tab("🎬 50s Saul Bass Poster", id=tab_id):
        gr.Markdown(
            "### 🎬 1950s Saul Bass Poster Studio (Native Image-Editing Models Only)\n"
            "Transforms any movie poster into a **1950s Saul Bass mid-century graphic poster** "
            "(cut-paper silhouettes, bold geometric blocks, limited matte silkscreen palette, "
            "jagged hand-cut display lettering & condensed 1950s billing credits). "
            "Lists **only native full image-editing models** and automatically loads the ideal "
            "prompt & sampling recipe calibrated for each architecture."
        )

        last_seed_state = gr.State(None)

        with gr.Row():
            with gr.Column(scale=3):
                src_poster = gr.Image(
                    label="Source poster",
                    type="pil",
                    buttons=widgets.IMAGE_VIEW_ONLY,
                    height=300,
                    elem_id="saul-bass-source",
                )

                with gr.Row():
                    model_dd = gr.Dropdown(
                        choices,
                        value=default_model,
                        label="Image-editing model",
                        elem_id="saul-bass-model",
                        scale=2,
                    )
                    palette_dd = gr.Dropdown(
                        list(engine.PALETTE_CHOICES),
                        value=default_palette,
                        label="1950s Saul Bass color palette",
                        elem_id="saul-bass-palette",
                        scale=2,
                    )
                model_note = gr.Markdown(
                    _model_info_md(default_model),
                    elem_id="saul-bass-model-note",
                )

                with gr.Row():
                    aspect_dd = gr.Dropdown(
                        list(engine.ASPECT_MODES),
                        value="match_poster",
                        label="Poster output aspect",
                        elem_id="saul-bass-aspect",
                        scale=2,
                    )
                    use_h3_fidelity = gr.Checkbox(
                        value=bool(default_model == "minimax-h3-image" and h3_lora_ready),
                        visible=(default_model == "minimax-h3-image"),
                        label="Use H3 Reference Fidelity LoRA (E10)" + ("" if h3_lora_ready else " — download in Models"),
                        elem_id="saul-bass-h3-lora",
                        scale=2,
                    )
                canvas_md = gr.Markdown(
                    _canvas_note(None, default_model, "match_poster"),
                    elem_id="saul-bass-canvas",
                )

                prompt_box = gr.Textbox(
                    label="Ideal prompt for the selected editing model (editable)",
                    value=default_prompt,
                    lines=6,
                    elem_id="saul-bass-prompt",
                )
                negative_box = gr.Textbox(
                    label="Negative prompt (used when model supports CFG > 1.0)",
                    value=default_neg,
                    lines=2,
                    visible=default_recipe.supports_negative,
                    elem_id="saul-bass-negative",
                )
                reset_prompt_btn = gr.Button(
                    "🔄 Load ideal prompt for selected model & palette",
                    size="sm",
                    elem_id="saul-bass-reset-prompt",
                )

                with gr.Row():
                    steps = gr.Slider(
                        1, 30, step=1, value=default_recipe.steps,
                        label="Steps", elem_id="saul-bass-steps", scale=2,
                    )
                    cfg_scale = gr.Slider(
                        1.0, 7.0, step=0.1, value=default_recipe.cfg_scale,
                        label="CFG scale", elem_id="saul-bass-cfg", scale=2,
                    )
                with gr.Row():
                    sampler = gr.Dropdown(
                        sampling.SAMPLERS,
                        value=default_recipe.sampler,
                        label="Sampler",
                        elem_id="saul-bass-sampler",
                        scale=2,
                    )
                    scheduler = gr.Dropdown(
                        sampling.SCHEDULES,
                        value=default_recipe.scheduler,
                        label="Scheduler",
                        elem_id="saul-bass-scheduler",
                        scale=2,
                    )
                with gr.Row():
                    seed = gr.Number(
                        value=-1, precision=0, label="Seed (-1 = random)",
                        elem_id="saul-bass-seed", scale=2,
                    )
                    reuse_seed = gr.Button("🔒 Reuse last seed", size="sm", scale=1)

                with gr.Row():
                    run_btn = gr.Button(
                        "🎬 Transform into 1950s Saul Bass poster",
                        variant="primary",
                        size="lg",
                        scale=3,
                        elem_id="saul-bass-run",
                    )
                    stop_btn = gr.Button("⏹️ Cancel", variant="stop", scale=1)
                status = gr.Markdown("", elem_id="saul-bass-status")

            with gr.Column(scale=4):
                result_img = gr.Image(
                    label="1950s Saul Bass poster",
                    height=580,
                    type="filepath",
                    buttons=widgets.IMAGE_BUTTONS,
                    elem_id="saul-bass-result",
                )
                log = gr.Textbox(
                    label="Log",
                    lines=10,
                    autoscroll=True,
                    elem_classes="log-box",
                    elem_id="saul-bass-log",
                )

        def on_model_or_palette_change(model_id, palette_key, img, aspect_mode):
            recipe = engine.RECIPES.get(model_id, engine.RECIPES[engine.EDIT_MODEL_IDS[0]])
            p_text, neg_text = engine.ideal_prompt(model_id, palette_key)
            lora_ready = h3_image_fidelity.ready()
            return (
                gr.update(value=_model_info_md(model_id)),
                gr.update(value=p_text),
                gr.update(value=neg_text, visible=recipe.supports_negative),
                gr.update(value=recipe.steps),
                gr.update(value=recipe.cfg_scale),
                gr.update(value=recipe.sampler),
                gr.update(value=recipe.scheduler),
                gr.update(
                    visible=(model_id == "minimax-h3-image"),
                    value=bool(model_id == "minimax-h3-image" and lora_ready),
                    label="Use H3 Reference Fidelity LoRA (E10)" + ("" if lora_ready else " — download in Models"),
                ),
                gr.update(value=_canvas_note(img, model_id, aspect_mode)),
            )

        for trigger in (model_dd.change, palette_dd.change, reset_prompt_btn.click):
            trigger(
                on_model_or_palette_change,
                inputs=[model_dd, palette_dd, src_poster, aspect_dd],
                outputs=[
                    model_note,
                    prompt_box,
                    negative_box,
                    steps,
                    cfg_scale,
                    sampler,
                    scheduler,
                    use_h3_fidelity,
                    canvas_md,
                ],
                queue=False,
            )

        for trigger in (src_poster.change, aspect_dd.change):
            trigger(
                _canvas_note,
                inputs=[src_poster, model_dd, aspect_dd],
                outputs=[canvas_md],
                queue=False,
            )

        reuse_seed.click(
            lambda last: gr.update(value=last) if last is not None else gr.update(),
            inputs=[last_seed_state],
            outputs=[seed],
            queue=False,
        )

        def run_saul_bass_poster(
            img,
            model_id,
            palette_key,
            prompt_text,
            neg_text,
            aspect_mode,
            st_val,
            cfg_val,
            samp_val,
            sched_val,
            seed_val,
            h3_fid_val,
        ):
            if img is None:
                raise gr.Error("Upload a source movie poster first.")

            def _work(logger):
                return engine.transform_poster(
                    img,
                    model_id=model_id,
                    palette_key=palette_key,
                    prompt=prompt_text,
                    negative=neg_text,
                    aspect_mode=aspect_mode,
                    steps=int(st_val),
                    cfg_scale=float(cfg_val),
                    sampler=samp_val,
                    scheduler=sched_val,
                    seed=int(seed_val) if seed_val is not None else -1,
                    use_h3_fidelity_lora=bool(h3_fid_val),
                    log=logger,
                )

            for st, value, text in _stream_runner(_work):
                if value is not None:
                    out_path, used_seed, (tw, th) = value
                    yield (
                        f"{st} · `{tw}×{th}` · seed `{used_seed}`",
                        str(out_path),
                        used_seed,
                        text,
                    )
                else:
                    yield st, gr.update(), gr.update(), text

        def _cancel():
            msg = sdcpp.cancel_active()
            if settings.load_prefs().get("generation_backend") == "comfyui":
                comfy_backend.interrupt()
            return msg

        evt = run_btn.click(
            run_saul_bass_poster,
            inputs=[
                src_poster,
                model_dd,
                palette_dd,
                prompt_box,
                negative_box,
                aspect_dd,
                steps,
                cfg_scale,
                sampler,
                scheduler,
                seed,
                use_h3_fidelity,
            ],
            outputs=[status, result_img, last_seed_state, log],
            **widgets.GPU_QUEUE,
        )
        widgets.stop_into_log(stop_btn, _cancel, log, [evt])
