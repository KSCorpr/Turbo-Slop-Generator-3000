"""A short path from a visual idea to a selected frame and a shot."""
from __future__ import annotations

import html
from pathlib import Path
import tempfile
import threading

import gradio as gr

from .. import __version__, fastwan, hardware, history, model_catalog, registry, settings
from ..engine import fastwan as motion
from ..engine import generate, sdcpp, studio
from ..engine.local_jobs import LocalJob
from . import preview, widgets


PROFILES = (("Auto", "auto"), ("3060 + 1080", "home"), ("2080 Ti", "office"))


def profile_key(prefs):
    if prefs.get("system_mode") != "auto":
        return None
    if prefs.get("studio_profile", "auto") == "auto" and prefs.get("auto_gpu_index") is not None:
        return None
    return prefs.get("studio_profile", "auto")


def header_html(prefs):
    cards = hardware.detect_gpus()
    gpu = hardware.select_gpu(cards, settings.generation_gpu_index(prefs))
    label = f"{html.escape(gpu.name)} · {gpu.vram_gb:g} GB" if gpu else "CPU mode"
    if profile_key(prefs) == "home":
        secondary = hardware.select_gpu(cards, prefs.get("text_gpu_index"))
        if gpu and secondary and gpu.index != secondary.index:
            label += f" · {html.escape(secondary.name)} for Image → prompt"
        else:
            label += " · GTX not detected"
    elif profile_key(prefs) is None:
        label += " · Custom"
    return ("<div id='atelier-header'><div class='studio-brand'>"
            "<span class='studio-mark' aria-hidden='true'>TS</span>"
            "<div><h1>TURBO SLOP <span>3000</span></h1>"
            f"<p class='sub'>Image &amp; motion · v{__version__}</p></div></div>"
            f"<span class='chip {'ok' if gpu else 'warn'}'>{label}</span></div>")


def build_profile_bar():
    prefs = settings.load_prefs()
    with gr.Row(elem_id="studio-head", equal_height=True):
        header = gr.HTML(header_html(prefs), scale=5, min_width=305)
        with gr.Row(elem_id="studio-hardware", equal_height=True):
            buttons = [gr.Button(label, size="sm", scale=2 if key == "home" else 1,
                                 min_width=68, elem_id=f"profile-{key}",
                                 variant="primary" if profile_key(prefs) == key else "secondary")
                       for label, key in PROFILES]
    return header, buttons


def refresh_header():
    prefs = settings.load_prefs()
    return (header_html(prefs), *(gr.update(variant="primary" if key == profile_key(prefs) else "secondary")
                                  for _, key in PROFILES))


def _variant(value):
    return fastwan.preferred(settings.load_prefs()) if value == "auto" else value


def _availability(task, model_id, variant, aspect, quality, seconds):
    video = task == "video"
    width, height = (motion if video else studio).SIZES[quality][aspect]
    if video:
        selected = _variant(variant)
        ready = fastwan.ready(selected)
        name = f"FastWan 2.2 · {selected.upper()}"
        size = "12.9 GB" if selected == "q8" else "11.7 GB"
        note = f"{int(seconds)*motion.FPS+1} frames · 16 fps · silent · centre crop"
        download = f"Install {name} pack · up to {size}"
    else:
        model = studio.model_for(model_id)
        ready = registry.model_is_ready(model)
        name = model.name
        note = f"{model.defaults['steps']} steps"
        download = f"Install {name}"
    message = f"**{name}** · {width} × {height} · {note}"
    return (message, gr.update(value=download, visible=not ready),
            gr.update(value="Render shot" if video else "Create images", interactive=ready, visible=ready))


def build_studio_tab():
    model_id = studio.default_model()
    defaults = ("image", model_id, "auto", "wide", "finish", 2)
    info, installation, run = _availability(*defaults)
    with gr.Tab("Studio", id="studio") as tab:
        with gr.Row(elem_id="studio-workspace"):
            with gr.Column(scale=5, min_width=350, elem_id="studio-inputs"):
                task = gr.Radio([("Image", "image"), ("Video", "video")], value="image",
                                label="Create", show_label=False, container=False,
                                elem_id="studio-task", elem_classes="studio-segment")
                with gr.Column() as still_options:
                    prompt = gr.Textbox(label="Art direction", lines=3, max_lines=7,
                                        placeholder="Describe a scene, or tell the model how to change the reference…",
                                        elem_id="studio-brief")
                    with gr.Row():
                        model = gr.Dropdown([(v, k) for k, v in studio.MODELS.items()],
                                            value=model_id, label="Image model", scale=4,
                                            min_width=167, elem_id="studio-model")
                        look = gr.Dropdown([(v[0], k) for k, v in studio.LOOKS.items()],
                                           value="none", label="Look", scale=3, min_width=130)
                    count = gr.Radio([("Single image", 1), ("4 variations + proof sheet", 4)],
                                     value=1, label="Variations", show_label=False, container=False)
                with gr.Column(visible=False) as shot_options:
                    script = gr.Textbox(label="Movement", lines=3, max_lines=7, elem_id="studio-motion",
                                        placeholder="Describe the action and what should stay still…")
                    with gr.Row():
                        movement = gr.Dropdown([("As written", "prompt"), ("Locked camera", "static"),
                                                ("Dolly in", "push"), ("Orbit", "orbit"),
                                                ("Track right", "track"), ("Crane up", "rise")],
                                               value="prompt", label="Camera", min_width=130)
                        variant = gr.Dropdown([("Auto", "auto"), *fastwan.VARIANTS],
                                              value="auto", label="FastWan 2.2 · 5B", min_width=130)
                    with gr.Row():
                        seconds = gr.Radio([("2 s", 2), ("3 s", 3), ("5 s", 5)], label="Duration",
                                           value=2, min_width=155, scale=3)
                        png = gr.Checkbox(value=False, label="PNG sequence for After Effects", min_width=130, scale=2)
                with gr.Row():
                    aspect = gr.Dropdown([("Wide", "wide"), ("Portrait", "portrait"), ("Square", "square")],
                                         value="wide", label="Framing", min_width=108)
                    quality = gr.Dropdown([("Draft", "draft"), ("Final", "finish")],
                                          value="finish", label="Size", min_width=96)
                    seed = gr.Number(label="Seed · −1 random", value=-1, precision=0, minimum=-1,
                                     maximum=2147483643, min_width=115, elem_id="studio-seed")
                source = gr.Image(label="Reference or first frame · optional", type="filepath", format="png",
                                  height=154, sources=["upload", "clipboard"], buttons=widgets.IMAGE_VIEW_ONLY,
                                  elem_id="studio-reference")
                available = gr.Markdown(info, elem_classes="studio-status")
                with gr.Row(elem_classes="go-row"):
                    install = gr.Button(installation["value"], visible=installation["visible"], scale=4,
                                        variant="primary", elem_id="studio-install")
                    go = gr.Button(run["value"], variant="primary", scale=4, interactive=run["interactive"],
                                   visible=run["visible"], elem_id="studio-render")
                    stop = gr.Button("Stop", scale=1, min_width=68, elem_id="studio-stop")
            with gr.Column(scale=8, min_width=340, elem_classes="studio-canvas"):
                with gr.Column() as still_results:
                    live = gr.HTML(visible=False, elem_id="studio-live")
                    gallery = gr.Gallery(label="Select a frame", columns=2, rows=2, height=494,
                                         object_fit="contain", interactive=False, allow_preview=True,
                                         buttons=widgets.GALLERY_BUTTONS, elem_id="studio-gallery")
                    with gr.Row():
                        reuse = gr.Button("Edit selection", size="sm", interactive=False)
                        lock = gr.Button("Reuse seed", size="sm", interactive=False)
                        animate = gr.Button("Animate selection", size="sm", interactive=False,
                                            elem_id="studio-animate")
                    sheet = gr.File(label="PNG proof sheet", visible=False, interactive=False)
                with gr.Column(visible=False) as shot_results:
                    clip = gr.Video(label="Shot · MP4", interactive=False, height=494,
                                    buttons=["download", "fullscreen"], elem_id="studio-clip")
                    frames = gr.File(label="Numbered PNG frames · import at 16 fps",
                                     visible=False, interactive=False, elem_id="studio-frames")
                status = gr.Markdown("Choose a frame to edit it or use it as the start of a shot.",
                                     elem_id="studio-message")
                with gr.Accordion("Render log", open=False):
                    logbox = gr.Textbox(show_label=False, lines=6, interactive=False,
                                        autoscroll=True, elem_classes="log-box")
        results = gr.State([])
        chosen = gr.State(0)
        base_seed = gr.State(-1)
        options = [task, model, variant, aspect, quality, seconds]
        availability = [available, install, go]

        def refresh():
            return _availability, options, availability

        gr.on(triggers=[tab.select, *(field.change for field in options)], fn=_availability,
              inputs=options, outputs=availability, queue=False, show_progress="hidden")

        def switch(value):
            is_still = value == "image"
            return [gr.update(visible=show) for show in (is_still, is_still, not is_still, not is_still)]

        task.change(switch, task, [still_options, still_results, shot_options, shot_results],
                    queue=False, show_progress="hidden")

        active = threading.Event()
        installing = threading.Event()
        rendering_image = threading.Event()
        session = LocalJob()

        def install_studio(kind, key, version):
            def action(log):
                if kind == "video":
                    model_catalog.install(fastwan.PACKAGE, _variant(version), log=log)
                else:
                    studio.install_image(key, log)
            installing.set()
            try:
                for state, _, text in widgets.stream_result(action):
                    yield state, text
            finally:
                installing.clear()

        install.click(install_studio, [task, model, variant], [status, logbox],
                      **widgets.GPU_QUEUE).then(*refresh(), queue=False)

        def render_studio(kind, key, version, shape, size, duration, ref, text, style, amount,
                          number, direction, camera, as_frames):
            def action(log):
                with session.session():
                    if kind == "image":
                        rendering_image.set()
                    active.set()
                    try:
                        if kind == "video":
                            return motion.render(direction, ref, shape, size, duration, camera,
                                                 number, version, as_frames, log=log, check=session.check)
                        return studio.render(text, ref, shape, size, key, style, amount, number,
                                             log=log, preview_path=template)
                    finally:
                        active.clear()
                        rendering_image.clear()

            with tempfile.TemporaryDirectory(dir=settings.TMP_DIR, prefix="live-",
                                             ignore_cleanup_errors=True) as folder:
                template = None
                if kind == "image" and settings.load_prefs().get("generation_backend") != "comfyui":
                    cli = settings.find_sd_cli()
                    if cli and "--preview-path" in sdcpp.supported_options(cli):
                        template = Path(folder) / "step-%03d.png"
                next_frame = 0
                for state, result, text_log in widgets.stream_result(action, tick=bool(template)):
                    if template and result is None and (not state or state == "Working…"):
                        for idx, frame in preview.step_frames(template, next_frame):
                            next_frame = idx + 1
                            yield {status: f"Live preview · step {next_frame}",
                                   live: gr.update(value=preview.html(frame), visible=True),
                                   gallery: gr.update(visible=False)}
                    if state is None:
                        continue
                    if result is None:
                        updates = {logbox: text_log}
                        if not next_frame or state != "Working…":
                            updates[status] = state
                        if next_frame and state != "Working…":
                            updates.update({gallery: gr.update(visible=True), live: gr.update(visible=False)})
                        yield updates
                        continue
                    output, extra, actual = result
                    download = gr.update(value=str(extra) if extra else None, visible=bool(extra))
                    if kind == "video":
                        yield {status: f"Shot ready · seed {actual}", logbox: text_log,
                               clip: str(output), frames: download}
                    else:
                        items = [(path, f"{i+1:02d}   /   Seed {actual+i}") for i, path in enumerate(output)]
                        single = len(items) == 1
                        yield {status: f"{len(items)} ready · selected seed {actual}", logbox: text_log,
                               live: gr.update(value="", visible=False),
                               gallery: gr.update(value=items, visible=True, columns=1 if single else 2,
                                                  preview=single, selected_index=0 if single else None),
                               results: output, chosen: 0, base_seed: actual, sheet: download,
                               reuse: gr.update(interactive=True), lock: gr.update(interactive=True),
                               animate: gr.update(interactive=True)}

        go.click(render_studio, [*options, source, prompt, look, count, seed, script, movement, png],
                 [status, logbox, clip, frames, gallery, results, chosen, base_seed, sheet, reuse, lock, animate, live],
                 show_progress="minimal", **widgets.GPU_QUEUE)

        def cancel_studio():
            if not active.is_set():
                return model_catalog.JOB.cancel() if installing.is_set() else "No Studio job in progress."
            session.cancel()
            return generate.cancel() if rendering_image.is_set() else sdcpp.cancel_active()

        def selected(paths, index):
            if not paths or not isinstance(index, int) or not 0 <= index < len(paths) or not Path(paths[index]).is_file():
                raise gr.Error("Select a saved frame first.")
            return paths[index]

        def choose(paths, number, event: gr.SelectData):
            selected(paths, event.index)
            return event.index, f"Frame {event.index+1} selected · seed {number + event.index}"

        gallery.select(choose, [results, base_seed], [chosen, status], queue=False)
        lock.click(lambda number, index: number + index, [base_seed, chosen], seed, queue=False)
        reuse.click(lambda paths, index: ("image", selected(paths, index), "Describe your edit in Art direction."),
                    [results, chosen], [task, source, status], queue=False)

        def to_video(path):
            return "video", path, "First frame loaded. Describe the movement and choose a camera."

        animate.click(lambda paths, index: to_video(selected(paths, index)),
                      [results, chosen], [task, source, status], queue=False)
        stop.click(cancel_studio, outputs=status, queue=False, show_progress="hidden")

        def from_gallery(name):
            try:
                path = history.details(name)["path"]
            except (ValueError, OSError) as exc:
                raise gr.Error("Select an image in Gallery first.") from exc
            return gr.Tabs(selected="studio"), *to_video(path)

        return refresh, (from_gallery, [task, source, status])
