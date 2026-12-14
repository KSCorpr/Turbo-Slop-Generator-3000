"""Top header bar with one-click RTX hardware profile routing."""
from __future__ import annotations

import html

import gradio as gr

from .. import __version__, hardware, settings

PROFILES = (("Auto", "auto"), ("3060 + 1080", "home"), ("2080 Ti", "office"))


def profile_key(prefs: dict) -> str | None:
    if prefs.get("system_mode") != "auto":
        return None
    if prefs.get("studio_profile", "auto") == "auto" and prefs.get("auto_gpu_index") is not None:
        return None
    return prefs.get("studio_profile", "auto")


def header_html(prefs: dict) -> str:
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
    return (
        "<div id='atelier-header'><div class='studio-brand'>"
        "<span class='studio-mark' aria-hidden='true'>TS</span>"
        "<div><h1>TURBO SLOP <span>3000</span></h1>"
        f"<p class='sub'>Local image &amp; video · v{__version__}</p></div></div>"
        f"<span class='chip {'ok' if gpu else 'warn'}'>{label}</span></div>"
    )


def build_profile_bar():
    prefs = settings.load_prefs()
    with gr.Row(elem_id="studio-head", equal_height=True):
        header = gr.HTML(header_html(prefs), scale=5, min_width=305)
        with gr.Row(elem_id="studio-hardware", equal_height=True):
            buttons = [
                gr.Button(
                    label,
                    size="sm",
                    scale=2 if key == "home" else 1,
                    min_width=68,
                    elem_id=f"profile-{key}",
                    variant="primary" if profile_key(prefs) == key else "secondary",
                )
                for label, key in PROFILES
            ]
    return header, buttons


def refresh_header():
    prefs = settings.load_prefs()
    return (
        header_html(prefs),
        *(
            gr.update(variant="primary" if key == profile_key(prefs) else "secondary")
            for _, key in PROFILES
        ),
    )
