"""Tools & 3D → Vintage restore tab powered exclusively by Fibo 2.0 Edit Turbo."""
from __future__ import annotations

import queue
import threading
from collections import deque

import gradio as gr
from PIL import Image

from .. import registry, sampling, settings
from ..engine import comfy_backend, sdcpp, vintage_restore as engine
from . import widgets


def _variant_choices() -> tuple[list[tuple[str, str]], str]:
    m = registry.get_base_model(engine.MODEL_ID, settings.load_prefs())
    if m is None:
        return [
            ("INT8 ConvRot (8.41 GB · recommended)", "diffusion_models/fibo2_edit_turbo_int8_convrot.safetensors"),
            ("BF16 (16.45 GB · maximum precision)", "diffusion_models/fibo2_edit_turbo_bf16.safetensors"),
        ], "diffusion_models/fibo2_edit_turbo_int8_convrot.safetensors"
    diff = next(c for c in m.components if c.role == "diffusion")
    choices = []
    for rel in diff.selectable:
        label = (
            "INT8 ConvRot (8.41 GB · recommended · 11-12 GB GPU)"
            if "int8" in rel.lower()
            else "BF16 (16.45 GB · full precision · RAM offload)"
        )
        choices.append((label, rel))
    return choices, diff.requested()


def _status_text() -> str:
    prefs = settings.load_prefs()
    backend = "ComfyUI" if prefs.get("generation_backend") == "comfyui" else "sd.cpp"
    if engine.is_ready(prefs):
        return f"✅ **Fibo 2.0 Edit Turbo installed and ready** (backend: `{backend}` · change in Settings)."
    return (
        "⚠️ **Fibo 2.0 Edit Turbo weights missing** — click **Install / download Fibo 2.0 Edit Turbo** "
        "(reuses existing Qwen3-VL-4B, mmproj, and Flux.2 VAE weights if already downloaded)."
    )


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
    lines: deque[str] = deque(maxlen=200)
    yield "Working…", None, ""
    done = False
    while not done:
        try:
            item = messages.get(timeout=0.3)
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


def _preview_plan(img, auto_crop, resize_mode) -> str:
    if not isinstance(img, Image.Image):
        return "Import a damaged or black-and-white photo to preview crop & optimal resolution."
    orig_w, orig_h = img.size
    _, info = engine.prepare_image(img, auto_crop_borders=bool(auto_crop), resize_mode=resize_mode)
    tw, th = info["target_size"]
    crop_note = (
        f" · borders trimmed to {info['cropped_size'][0]}×{info['cropped_size'][1]}"
        if info["cropped"] else ""
    )
    return (
        f"Source `{orig_w}×{orig_h}`{crop_note} → Fibo canvas **`{tw}×{th}` px** "
        f"(`{tw * th / 1e6:.2f} MP`, ×16 aligned)."
    )


def build_vintage_restore_tab(tab_id: str = "vintage-restore") -> None:
    """Build Tools & 3D → Vintage restore (flat 0-accordion layout)."""
    variants, default_var = _variant_choices()
    default_preset = engine.PRESETS["hitchcock_technicolor"]

    with gr.Tab("🕰️ Vintage restore", id=tab_id):
        gr.Markdown(
            "### 🕰️ Vintage restore · Photo Restoration & Colorization (Fibo 2.0 Edit Turbo)\n"
            "Removes tears, hairs, scratches, dust, and stains and restores monochrome or faded photos. "
            "Automatically trims uniform scanner margins and caps resolution near **~1.0 MP (≤ 1.25 MP)** "
            "where Fibo 2 preserves identities cleanly. Runs on your active backend (`sd.cpp` or `ComfyUI`)."
        )

        with gr.Group():
            with gr.Row():
                variant = gr.Dropdown(
                    variants,
                    value=default_var,
                    label="Fibo 2.0 Edit Turbo precision",
                    elem_id="vintage-variant",
                    scale=2,
                )
                install_btn = gr.Button(
                    "⬇️ Install / download Fibo 2.0 Edit Turbo",
                    size="sm",
                    elem_id="vintage-install",
                    scale=2,
                )
                ready_md = gr.Markdown(_status_text(), elem_id="vintage-ready")

        last_seed_state = gr.State(None)

        with gr.Row():
            with gr.Column(scale=3):
                src_image = gr.Image(
                    label="Damaged / black-and-white photo",
                    type="pil",
                    buttons=widgets.IMAGE_VIEW_ONLY,
                    height=260,
                    elem_id="vintage-source",
                )
                with gr.Row():
                    auto_crop = gr.Checkbox(
                        value=default_preset.auto_crop_default,
                        label="Auto-crop scanner borders (recommended)",
                        elem_id="vintage-autocrop",
                        scale=1,
                    )
                    resize_mode = gr.Dropdown(
                        list(engine.RESIZE_MODES),
                        value="optimal_1mp",
                        label="Pre-resize resolution",
                        elem_id="vintage-resize",
                        scale=2,
                    )
                plan_md = gr.Markdown(
                    "Import a damaged or black-and-white photo to preview crop & optimal resolution.",
                    elem_id="vintage-plan",
                )

                preset = gr.Dropdown(
                    [(p.label, k) for k, p in engine.PRESETS.items()],
                    value=default_preset.key,
                    label="Restoration & colorization preset",
                    elem_id="vintage-preset",
                )
                prompt = gr.Textbox(
                    label="Restoration instruction",
                    value=default_preset.prompt,
                    lines=4,
                    elem_id="vintage-prompt",
                )
                negative = gr.Textbox(
                    label="Negative prompt (active when CFG > 1.0)",
                    value=default_preset.negative,
                    lines=2,
                    elem_id="vintage-negative",
                )

                with gr.Row():
                    steps = gr.Slider(
                        1, 20, step=1, value=default_preset.steps,
                        label="Steps", elem_id="vintage-steps", scale=2,
                    )
                    cfg_scale = gr.Slider(
                        1.0, 4.0, step=0.1, value=default_preset.cfg_scale,
                        label="CFG (1.3 enables negative prompt)",
                        elem_id="vintage-cfg", scale=2,
                    )
                with gr.Row():
                    sampler = gr.Dropdown(
                        sampling.SAMPLERS,
                        value=default_preset.sampler,
                        label="Sampler",
                        scale=2,
                    )
                    scheduler = gr.Dropdown(
                        sampling.SCHEDULES,
                        value=default_preset.scheduler,
                        label="Scheduler",
                        scale=2,
                    )
                with gr.Row():
                    seed = gr.Number(
                        value=-1, precision=0, label="Seed (-1 = random)",
                        elem_id="vintage-seed", scale=2,
                    )
                    reuse_seed = gr.Button("🔒 Reuse last seed", size="sm", scale=1)

                with gr.Row():
                    run_btn = gr.Button(
                        "🕰️ Restore photo",
                        variant="primary",
                        scale=3,
                        elem_id="vintage-run",
                    )
                    stop_btn = gr.Button("⏹️ Cancel", variant="stop", scale=1)
                status = gr.Markdown("", elem_id="vintage-status")

            with gr.Column(scale=4):
                result_gallery = gr.Image(
                    label="Restored photograph",
                    height=520,
                    type="filepath",
                    buttons=widgets.IMAGE_BUTTONS,
                    elem_id="vintage-result",
                )
                log = gr.Textbox(
                    label="Log",
                    lines=10,
                    autoscroll=True,
                    elem_classes="log-box",
                    elem_id="vintage-log",
                )

        def on_preset_change(key):
            p = engine.PRESETS.get(key, default_preset)
            return (
                gr.update(value=p.prompt),
                gr.update(value=p.negative),
                gr.update(value=p.steps),
                gr.update(value=p.cfg_scale),
                gr.update(value=p.sampler),
                gr.update(value=p.scheduler),
                gr.update(value=p.auto_crop_default),
            )

        preset.input(
            on_preset_change,
            inputs=[preset],
            outputs=[prompt, negative, steps, cfg_scale, sampler, scheduler, auto_crop],
            queue=False,
        )

        for trig in (src_image.change, auto_crop.change, resize_mode.change):
            trig(_preview_plan, inputs=[src_image, auto_crop, resize_mode], outputs=[plan_md], queue=False)

        def on_reuse_seed(last_s):
            if last_s is None:
                return gr.update(), "No previous seed available yet."
            return gr.update(value=int(last_s)), f"🔒 Locked seed: `{int(last_s)}`"

        reuse_seed.click(on_reuse_seed, inputs=[last_seed_state], outputs=[seed, status], queue=False)

        def on_install(var_rel):
            for state, _, text in _stream_runner(
                lambda report: engine.install_model(var_rel, log=report)
            ):
                yield state, text, _status_text()

        install_btn.click(
            on_install,
            inputs=[variant],
            outputs=[status, log, ready_md],
            **widgets.GPU_QUEUE,
        )

        def on_restore(img, preset_k, prompt_txt, neg_txt, steps_v, cfg_v, samp_v, sched_v, seed_v, crop_v, res_v, var_rel):
            def _job(report):
                return engine.restore(
                    img,
                    preset_key=preset_k,
                    prompt=prompt_txt,
                    negative=neg_txt,
                    steps=int(steps_v),
                    cfg_scale=float(cfg_v),
                    sampler=samp_v,
                    scheduler=sched_v,
                    seed=int(seed_v) if seed_v is not None else -1,
                    auto_crop_borders=bool(crop_v),
                    resize_mode=res_v,
                    diffusion_variant=var_rel,
                    log=report,
                )

            for state, payload, text in _stream_runner(_job):
                if payload is not None:
                    paths, used_seed, _ = payload
                    out_p = str(paths[0]) if paths else None
                    yield (
                        f"✅ Photo restored! · **Seed:** `{used_seed}`",
                        out_p,
                        text,
                        used_seed,
                    )
                else:
                    yield state, gr.update(), text, gr.update()

        evt = run_btn.click(
            on_restore,
            inputs=[src_image, preset, prompt, negative, steps, cfg_scale, sampler, scheduler, seed, auto_crop, resize_mode, variant],
            outputs=[status, result_gallery, log, last_seed_state],
            **widgets.GPU_QUEUE,
        )

        def cancel_active():
            if settings.load_prefs().get("generation_backend") == "comfyui":
                comfy_backend.interrupt()
            return sdcpp.cancel_active()

        widgets.stop_into_status(stop_btn, cancel_active, status, [evt])
