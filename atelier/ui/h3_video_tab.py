"""MiniMax H3 Video & HyperFlow H3 Flash workspace (video + stereo audio).

Designed to run cleanly on 11-12 GB NVIDIA cards with 64 GB system RAM
(e.g. RTX 2080 Ti 11 GB or RTX 3060 12 GB + GTX 1080) using HyperFlow H3 Flash
GGUF Q4_K_M (4-8 steps), P-H3 4B or shared Qwen3-VL-32B text encoder, Sol-H3
distilled video VAE, auto-fit RAM offloading, and attention chunk budgeting.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import gradio as gr
from PIL import Image

from .. import h3_video as catalog
from .. import settings
from ..engine import h3_video as engine
from ..engine import sdcpp
from . import widgets
from .widgets import stream_result as _stream_runner


def _status_text(
    diff_key: str,
    enc_key: str,
    vae_key: str,
    hires_upscaler_key: str = catalog.DEFAULT_HIRES_UPSCALER,
    adapter_key: str = catalog.DEFAULT_ADAPTER,
) -> str:
    files = catalog.resolve_files(diff_key, enc_key, vae_key)
    missing = [k for k, v in files.items() if v is None]
    if hires_upscaler_key != catalog.DEFAULT_HIRES_UPSCALER:
        if catalog.resolve_hires_upscaler(hires_upscaler_key) is None:
            missing.append("hires_upscaler")
    if adapter_key != catalog.DEFAULT_ADAPTER:
        if catalog.resolve_adapter(adapter_key) is None:
            missing.append("adapter")
    if catalog.ready(diff_key, enc_key, vae_key) and "hires_upscaler" not in missing and "adapter" not in missing:
        return "✅ **Selected H3 Video weights are installed and ready.**"
    return (
        f"⚠️ **Missing components ({', '.join(missing)})** — click "
        "**Install / download selected H3 Video pack** to fetch them (shared H3 Image encoders are reused automatically)."
    )


def build_h3_video_tab(tab_id: str = "minimax-h3-video") -> None:
    """Build the MiniMax H3 Video tab under Tools & 3D (flat layout, 0 accordions)."""
    diff_default = catalog.DEFAULT_DIFFUSION
    enc_default = catalog.first_installed_encoder()
    vae_default = catalog.first_installed_vae()

    with gr.Tab("🎬 MiniMax H3 Video", id=tab_id):
        gr.Markdown(
            "### MiniMax H3 Video · HyperFlow H3 Flash & pi-H3 1.5 (Video + Stereo Audio)\n"
            "Runs locally via `sd-cli` with **auto-fit GPU/RAM/disk residency**, **Flash Attention** across DiT + TE + VAE, "
            "**spatial + temporal VAE tiling**, and **attention chunk budgeting** tuned for **11–12 GB GPUs + 64 GB RAM**. "
            "Use **HyperFlow H3 Flash** (4–8 steps) or **Base FL2VA + pi-H3 1.5** (2–4 steps via DGL, build 1158+); "
            "shared MiniMax H3 Image text encoders are reused without duplicating disk space."
        )

        with gr.Group():
            with gr.Row():
                diffusion = gr.Dropdown(
                    [(e.label, e.key) for e in catalog.DIFFUSION_VARIANTS.values()],
                    value=diff_default,
                    label="Video diffusion checkpoint",
                    elem_id="h3v-diffusion",
                    scale=2,
                )
                encoder = gr.Dropdown(
                    [(e.label, e.key) for e in catalog.ENCODER_VARIANTS.values()],
                    value=enc_default,
                    label="Text encoder (shared with H3 Image)",
                    elem_id="h3v-encoder",
                    scale=2,
                )
                vae = gr.Dropdown(
                    [(e.label, e.key) for e in catalog.VIDEO_VAE_VARIANTS.values()],
                    value=vae_default,
                    label="Video VAE",
                    elem_id="h3v-vae",
                    scale=2,
                )
                adapter = gr.Dropdown(
                    list(catalog.ADAPTER_CHOICES),
                    value=catalog.DEFAULT_ADAPTER,
                    label="Speed adapter (pi-H3 1.5)",
                    elem_id="h3v-adapter",
                    scale=2,
                )
            with gr.Row():
                install_btn = gr.Button(
                    "⬇️ Install / download selected H3 Video pack",
                    size="sm",
                    elem_id="h3v-install",
                    scale=2,
                )
                ready_md = gr.Markdown(
                    _status_text(diff_default, enc_default, vae_default),
                    elem_id="h3v-ready",
                )

        last_seed_state = gr.State(None)
        last_video_state = gr.State(None)

        with gr.Row():
            with gr.Column(scale=3):
                prompt = gr.Textbox(
                    label="Video & audio prompt",
                    lines=4,
                    placeholder=(
                        "Describe the scene, camera motion, lighting, and soundtrack "
                        "(e.g. 'A rally car drifting down an alpine snowy mountain pass at sunset, "
                        "engine roar echoing off granite cliffs, snow spray, cinematic drone tracking shot')."
                    ),
                    elem_id="h3v-prompt",
                )

                with gr.Row():
                    res_preset = gr.Dropdown(
                        [(lbl, f"{w}x{h}") for lbl, (w, h) in engine.RESOLUTION_PRESETS],
                        value="864x480",
                        label="Resolution (multiples of 32)",
                        scale=2,
                    )
                    frames = gr.Dropdown(
                        [(lbl, count) for lbl, count in engine.FRAME_PRESETS],
                        value=56,
                        label="Duration (24 fps · 17k + 5 grid)",
                        scale=2,
                    )

                with gr.Row():
                    steps = gr.Dropdown(
                        [
                            ("4 steps (HyperFlow Flash · fastest)", 4),
                            ("6 steps (HyperFlow Flash · recommended)", 6),
                            ("8 steps (HyperFlow Flash · detailed)", 8),
                            ("20 steps (Base H3)", 20),
                            ("30 steps (Base H3 · high quality)", 30),
                        ],
                        value=6,
                        label="Steps",
                        scale=2,
                    )
                    attn_budget = gr.Dropdown(
                        [
                            ("Auto (free VRAM, resolution and clip length)", 0.0),
                            ("0.25 GiB (safest for 11-12 GB / long clips)", 0.25),
                            ("0.5 GiB (recommended for 2080 Ti / 3060)", 0.5),
                            ("1.0 GiB (faster · more VRAM)", 1.0),
                            ("2.0 GiB (sd.cpp default · 16+ GB)", 2.0),
                        ],
                        value=0.0,
                        label="Attention chunk budget",
                        scale=2,
                    )

                with gr.Row():
                    seed = gr.Number(
                        value=-1,
                        precision=0,
                        label="Seed (-1 = random)",
                        scale=2,
                        elem_id="h3v-seed",
                    )
                    reuse_seed = gr.Button("🔒 Reuse last seed", size="sm", scale=1)
                    temporal_tiling = gr.Checkbox(
                        value=True,
                        label="Temporal VAE tiling",
                        scale=1,
                    )
                    int8_gguf_gemm = gr.Checkbox(
                        value=True,
                        label="INT8 DiT GEMM (GGUF speedup · build 1152+)",
                        scale=1,
                    )
                    attn_mode = gr.Dropdown(
                        list(catalog.ATTN_MODES),
                        value="auto",
                        label="Sparse attention (Ampere+)",
                        elem_id="h3v-attn-mode",
                        scale=2,
                    )

                with gr.Group():
                    video_mode = gr.Radio(
                        list(catalog.VIDEO_MODES),
                        value="t2va",
                        label="Generation mode",
                        elem_id="h3v-mode",
                    )
                    mode_hint = gr.Markdown(
                        "**T2VA (Text → Video + Audio):** Generates video and stereo audio from your prompt alone "
                        "(uses any `T2VA / FL2VA` checkpoint — no separate T2VA weight file is needed).",
                        elem_id="h3v-mode-hint",
                    )
                    with gr.Row():
                        init_img = gr.Image(
                            label="First frame (I2VA / FL2VA)",
                            type="pil",
                            buttons=widgets.IMAGE_VIEW_ONLY,
                            height=160,
                            visible=False,
                        )
                        end_img = gr.Image(
                            label="Last frame (FL2VA, optional)",
                            type="pil",
                            buttons=widgets.IMAGE_VIEW_ONLY,
                            height=160,
                            visible=False,
                        )
                        ref_img = gr.Image(
                            label="Reference image (Ref2VA only)",
                            type="pil",
                            buttons=widgets.IMAGE_VIEW_ONLY,
                            height=160,
                            visible=False,
                        )
                        extend_src = gr.Video(
                            label="Source video to extend (MP4 / AVI)",
                            elem_id="h3v-extend-video",
                            height=180,
                            visible=False,
                        )
                    overlap_frames = gr.Dropdown(
                        list(catalog.OVERLAP_PRESETS),
                        value=22,
                        label="Audio/video overlap (seamless context)",
                        elem_id="h3v-overlap",
                        visible=False,
                    )

                with gr.Row():
                    hires_enable = gr.Checkbox(
                        value=False,
                        label="2-stage latent hires refine (T2VA / Ref2VA only)",
                        scale=2,
                    )
                    hires_upscaler = gr.Dropdown(
                        list(catalog.HIRES_UPSCALER_CHOICES),
                        value=catalog.DEFAULT_HIRES_UPSCALER,
                        label="Hires latent upscaler",
                        elem_id="h3v-hires-upscaler",
                        scale=2,
                    )
                    hires_target = gr.Dropdown(
                        [
                            ("1216×672 (720p 16:9)", "1216x672"),
                            ("672×1216 (720p 9:16)", "672x1216"),
                            ("960×960 (Square HD)", "960x960"),
                        ],
                        value="1216x672",
                        label="Hires target",
                        scale=2,
                    )
                    hires_steps = gr.Slider(
                        2, 8, value=4, step=1, label="Hires steps", scale=1
                    )

                with gr.Row():
                    run_btn = gr.Button(
                        "🎬 Generate H3 Video + Audio",
                        variant="primary",
                        scale=3,
                        elem_id="h3v-run",
                    )
                    stop_btn = gr.Button("⏹️ Cancel", variant="stop", scale=1)
                status = gr.Markdown("", elem_id="h3v-status")

            with gr.Column(scale=4):
                video_out = gr.Video(
                    label="Generated video (24 fps + stereo audio)",
                    elem_id="h3v-result",
                )
                with gr.Row():
                    send_extend_btn = gr.Button(
                        "⏩ Extend this video",
                        size="sm",
                        elem_id="h3v-send-extend",
                    )
                download = gr.File(label="Download MP4", interactive=False)
                log = gr.Textbox(
                    label="Log",
                    lines=14,
                    autoscroll=True,
                    elem_classes="log-box",
                )

        def _refresh_ready(diff_k, enc_k, vae_k, up_k, ad_k):
            return _status_text(diff_k, enc_k, vae_k, up_k, ad_k)

        def _on_mode_change(mode, cur_diff, enc_k, vae_k, up_k, ad_k):
            target_diff = catalog.preferred_diffusion_for_mode(mode, cur_diff)
            if mode == "fl2va":
                hint = (
                    "**I2VA / FL2VA:** Provide a **First frame** (and optional **Last frame**) "
                    "to guide the animation using a `T2VA / FL2VA` checkpoint."
                )
            elif mode == "ref2va":
                hint = (
                    "**Ref2VA:** Provide a **Reference image** (and mention `<Picture 1>` in the prompt) "
                    "using a `Ref2VA` checkpoint."
                )
            elif mode == "extend":
                hint = (
                    "**Extend (Video + Audio Continuation):** Anchors the trailing video & stereo audio "
                    "overlap in latent space (zero-loss `.npy` when chaining H3 clips, or automatic tail "
                    "encoding for any uploaded MP4/AVI) and stitches the continuation seamlessly."
                )
            else:
                hint = (
                    "**T2VA (Text → Video + Audio):** Generates video and stereo audio from your prompt alone "
                    "(uses any `T2VA / FL2VA` checkpoint — no separate T2VA weight file is needed)."
                )
            return (
                gr.update(value=target_diff),
                hint,
                gr.update(visible=(mode == "fl2va")),
                gr.update(visible=(mode == "fl2va")),
                gr.update(visible=(mode == "ref2va")),
                gr.update(visible=(mode == "extend")),
                gr.update(visible=(mode == "extend")),
                _status_text(target_diff, enc_k, vae_k, up_k, ad_k),
            )

        video_mode.change(
            _on_mode_change,
            inputs=[video_mode, diffusion, encoder, vae, hires_upscaler, adapter],
            outputs=[diffusion, mode_hint, init_img, end_img, ref_img, extend_src, overlap_frames, ready_md],
            queue=False,
        )

        def _send_to_extend(last_vid, cur_diff, enc_k, vae_k, up_k, ad_k):
            if not last_vid or not Path(str(last_vid)).is_file():
                return (
                    gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
                    gr.update(), gr.update(), gr.update(), gr.update(),
                    "No generated video yet — generate a clip first or upload one in Extend mode.",
                )
            diff_u, hint, first_u, last_u, ref_u, _, ov_u, ready_t = _on_mode_change(
                "extend", cur_diff, enc_k, vae_k, up_k, ad_k
            )
            return (
                gr.update(value="extend"),
                diff_u,
                hint,
                first_u,
                last_u,
                ref_u,
                gr.update(value=str(last_vid), visible=True),
                ov_u,
                ready_t,
                f"⏩ Loaded `{Path(str(last_vid)).name}` into Extend mode — update the prompt for what happens next and click Generate.",
            )

        send_extend_btn.click(
            _send_to_extend,
            inputs=[last_video_state, diffusion, encoder, vae, hires_upscaler, adapter],
            outputs=[
                video_mode, diffusion, mode_hint, init_img, end_img, ref_img,
                extend_src, overlap_frames, ready_md, status,
            ],
            queue=False,
        )

        for dd in (diffusion, encoder, vae, hires_upscaler, adapter):
            dd.change(
                _refresh_ready,
                inputs=[diffusion, encoder, vae, hires_upscaler, adapter],
                outputs=[ready_md],
                queue=False,
            )

        def _reuse(last_s):
            if last_s is None:
                return gr.update(), "No previous seed available yet."
            return gr.update(value=int(last_s)), f"🔒 Locked seed: `{int(last_s)}`"

        reuse_seed.click(
            _reuse, inputs=[last_seed_state], outputs=[seed, status], queue=False
        )

        def install_h3_video(diff_k, enc_k, vae_k, up_k, ad_k):
            for state, _, text in _stream_runner(
                lambda report: catalog.download_pack(
                    diff_k, enc_k, vae_k, hires_upscaler_key=up_k, adapter_key=ad_k, log=report
                )
            ):
                yield state, text, _status_text(diff_k, enc_k, vae_k, up_k, ad_k)

        install_btn.click(
            install_h3_video,
            inputs=[diffusion, encoder, vae, hires_upscaler, adapter],
            outputs=[status, log, ready_md],
            **widgets.GPU_QUEUE,
        )

        def do_h3_video(
            prompt_txt,
            mode_val,
            diff_k,
            enc_k,
            vae_k,
            ad_k,
            res_str,
            frame_count,
            steps_v,
            chunk_v,
            seed_v,
            temp_tile,
            int8_gemm,
            attn_val,
            first_im,
            last_im,
            ref_im,
            ext_vid,
            ov_frames,
            hires_on,
            hires_up_k,
            hires_str,
            hires_st,
        ):
            w_s, h_s = (res_str or "864x480").split("x")
            hw_s, hh_s = (hires_str or "1216x672").split("x")

            def _job(report):
                with tempfile.TemporaryDirectory(prefix="h3v-", dir=settings.TMP_DIR) as tmp:
                    tmp_dir = Path(tmp)
                    init_p = end_p = ext_p = None
                    refs_p: list[Path] = []
                    if mode_val == "fl2va":
                        if isinstance(first_im, Image.Image):
                            init_p = tmp_dir / "first.png"
                            first_im.convert("RGB").save(init_p)
                        if isinstance(last_im, Image.Image):
                            end_p = tmp_dir / "last.png"
                            last_im.convert("RGB").save(end_p)
                    elif mode_val == "ref2va":
                        if isinstance(ref_im, Image.Image):
                            rp = tmp_dir / "ref1.png"
                            ref_im.convert("RGB").save(rp)
                            refs_p.append(rp)
                    elif mode_val == "extend":
                        raw_vid = ext_vid.get("video") if isinstance(ext_vid, dict) else ext_vid
                        if not raw_vid:
                            raise ValueError("Choose or upload a source video to extend first.")
                        ext_p = Path(str(raw_vid))
                    return engine.generate_video(
                        prompt=prompt_txt,
                        diffusion_key=diff_k,
                        encoder_key=enc_k,
                        vae_key=vae_k,
                        adapter_key=ad_k,
                        width=int(w_s),
                        height=int(h_s),
                        video_frames=int(frame_count),
                        steps=int(steps_v),
                        seed=int(seed_v) if seed_v is not None else -1,
                        init_image=init_p,
                        end_image=end_p,
                        ref_images=refs_p or None,
                        extend_video=ext_p,
                        overlap_frames=int(ov_frames or 22),
                        attn_chunk_budget=float(chunk_v) or None,
                        temporal_tiling=bool(temp_tile),
                        hires_enable=bool(hires_on),
                        hires_width=int(hw_s),
                        hires_height=int(hh_s),
                        hires_steps=int(hires_st),
                        hires_upscaler=hires_up_k,
                        int8_gguf_gemm=bool(int8_gemm),
                        attn_mode=str(attn_val or "auto"),
                        log=report,
                    )

            for state, payload, text in _stream_runner(_job):
                if payload is not None:
                    out_path, used_seed = payload
                    yield (
                        f"✅ Video ready: `{out_path.name}` · **Seed:** `{used_seed}`",
                        str(out_path),
                        str(out_path),
                        text,
                        used_seed,
                        str(out_path),
                    )
                else:
                    yield state, gr.update(), gr.update(), text, gr.update(), gr.update()

        evt = run_btn.click(
            do_h3_video,
            inputs=[
                prompt,
                video_mode,
                diffusion,
                encoder,
                vae,
                adapter,
                res_preset,
                frames,
                steps,
                attn_budget,
                seed,
                temporal_tiling,
                int8_gguf_gemm,
                attn_mode,
                init_img,
                end_img,
                ref_img,
                extend_src,
                overlap_frames,
                hires_enable,
                hires_upscaler,
                hires_target,
                hires_steps,
            ],
            outputs=[status, video_out, download, log, last_seed_state, last_video_state],
            **widgets.GPU_QUEUE,
        )
        widgets.stop_into_status(stop_btn, sdcpp.cancel_active, status, [evt])
