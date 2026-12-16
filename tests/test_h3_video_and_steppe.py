"""Unit tests for MiniMax H3 Image new weights, MiniMax H3 Video, and Steppe-Wan2.1."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from atelier import h3_video, model_catalog, registry, settings
from atelier.engine import generate, h3_video as h3v_engine, sdcpp


class H3ImageNewWeightsTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temporary)
        for name in ("MODELS_DIR", "BIN_DIR", "OUTPUT_DIR", "TMP_DIR", "USERDATA_DIR", "CUSTOM_DIR", "LORA_DIR"):
            path = self.root / name
            path.mkdir()
            self.enterContext(patch.object(settings, name, path))
        self.enterContext(patch.object(settings, "PREFS_FILE", settings.USERDATA_DIR / "prefs.json"))
        settings.save_prefs({"system_mode": "manual", "auto_optimize": False})
        self.manifest = settings.BIN_DIR / "engine-manifest.json"
        self.manifest.write_text('{"tag":"master-1117-0d71f96"}', encoding="utf-8")
        self.enterContext(patch.object(settings, "find_sd_cli", return_value=self.root / "sd-cli"))
        self.enterContext(patch.object(sdcpp, "binary_help", return_value="--sigmas minimax-h3-image --rng"))

    def test_clean_two_tier_h3_image_weights_resolve_and_guard_old_engine(self):
        model_default = registry.get_base_model("minimax-h3-image", {})
        diff_comp = next(c for c in model_default.components if c.role == "diffusion")
        enc_comp = next(c for c in model_default.components if c.role == "text_encoder")
        vae_comp = next(c for c in model_default.components if c.role == "vae")
        self.assertEqual(len(diff_comp.selectable), 2)
        self.assertEqual(diff_comp.alternatives, ())
        self.assertEqual(len(enc_comp.alternatives), 3)  # default INT8 + W4A8 + 32B Q4_K_M
        self.assertEqual(vae_comp.alternatives, ())

        for selected in (
            "diffusion_models/minimax_h3_image_pruned_w4a8.safetensors",
            "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
        ):
            prefs = {"model_files": {"minimax-h3-image": {"diffusion": selected}}}
            comp = next(c for c in registry.get_base_model("minimax-h3-image", prefs).components if c.role == "diffusion")
            self.assertEqual((comp.repo, comp.requested()), ("Comfy-Org/MiniMax-H3-Image", selected))

        prefs_w4a8_enc = {"model_files": {"minimax-h3-image": {"text_encoder": "text_encoders/p-h3-image_text_encoder_w4a8.safetensors"}}}
        enc_sel = next(c for c in registry.get_base_model("minimax-h3-image", prefs_w4a8_enc).components if c.role == "text_encoder")
        self.assertEqual((enc_sel.repo, enc_sel.requested()), ("PrunaAI/P-H3-Image-Comfy", "text_encoders/p-h3-image_text_encoder_w4a8.safetensors"))

        for comp in model_default.components:
            p = settings.model_repo_dir(comp.repo) / comp.requested()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"ok")

        # Older engine (< 1110) must be rejected before launching sd-cli for default W4A8
        self.manifest.write_text('{"tag":"master-1098-b521db4"}', encoding="utf-8")
        with patch.object(sdcpp, "run") as run:
            with self.assertRaisesRegex(sdcpp.EngineError, "build 1110"):
                generate.generate(
                    model_id="minimax-h3-image",
                    prompt="test",
                    negative="",
                    steps=6,
                    cfg_scale=1.0,
                    width=2048,
                    height=2048,
                    seed=42,
                    batch_count=1,
                    prefs_override={"auto_optimize": False},
                    save_prompt=False,
                )
        run.assert_not_called()


class MiniMaxH3VideoTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temporary)
        for name in ("MODELS_DIR", "BIN_DIR", "OUTPUT_DIR", "TMP_DIR", "USERDATA_DIR"):
            path = self.root / name
            path.mkdir()
            self.enterContext(patch.object(settings, name, path))
        self.enterContext(patch.object(settings, "PREFS_FILE", settings.USERDATA_DIR / "prefs.json"))
        settings.save_prefs({"system_mode": "auto"})
        self.manifest = settings.BIN_DIR / "engine-manifest.json"
        self.manifest.write_text('{"tag":"master-1117-0d71f96"}', encoding="utf-8")
        self.enterContext(patch.object(settings, "find_sd_cli", return_value=self.root / "sd-cli"))
        self.help_flags = (
            "--mode --audio-vae --video-frames --fps --sigmas --end-img --init-img "
            "--temporal-tiling --model-args --auto-fit on|off --max-vram --diffusion-fa "
            "--vae-tiling --hires --hires-upscaler --hires-width --hires-height --hires-steps "
            "--hires-denoising-strength --hires-sigmas --rng"
        )
        self.enterContext(patch.object(sdcpp, "binary_help", return_value=self.help_flags))

    def test_grid_alignment_and_catalog_registration(self):
        self.assertEqual(h3v_engine.align_dimension(850), 864)
        self.assertEqual(h3v_engine.align_dimension(480), 480)
        self.assertEqual(h3v_engine.align_frames(1), 5)
        self.assertEqual(h3v_engine.align_frames(5), 5)
        self.assertEqual(h3v_engine.align_frames(50), 56)
        self.assertEqual(h3v_engine.align_frames(56), 56)
        self.assertIsNotNone(model_catalog.get("video:minimax-h3"))

    def test_generate_video_builds_hyperflow_cmd_with_11gb_memory_guards(self):
        for entry in (
            h3_video.DIFFUSION_VARIANTS["hyperflow-fl2va-q4"],
            h3_video.ENCODER_VARIANTS["p-h3-int8"],
            h3_video.VIDEO_VAE_VARIANTS["sol-int8"],
            h3_video.AUDIO_VAE,
        ):
            p = h3_video.entry_path(entry)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"weights")

        self.assertTrue(h3_video.ready("hyperflow-fl2va-q4", "p-h3-int8", "sol-int8"))

        def fake_run(cmd, **kwargs):
            out = Path(cmd[cmd.index("-o") + 1])
            self.assertEqual(out.suffix, ".avi")
            out.write_bytes(b"fake-avi")

        def fake_encode(avi: Path, log=None, *, keep_audio=False):
            self.assertTrue(keep_audio)
            mp4 = avi.with_suffix(".mp4")
            mp4.write_bytes(b"encoded-mp4")
            avi.unlink()
            return mp4

        with patch.object(sdcpp, "run", side_effect=fake_run) as run, \
             patch.object(h3v_engine.video, "encode_mp4", side_effect=fake_encode) as encode:
            out_path, used_seed = h3v_engine.generate_video(
                prompt="A rally car drifting in snow",
                diffusion_key="hyperflow-fl2va-q4",
                encoder_key="p-h3-int8",
                vae_key="sol-int8",
                width=864,
                height=480,
                video_frames=56,
                steps=6,
                seed=777,
                attn_chunk_budget=0.5,
                temporal_tiling=True,
                hires_enable=True,
                hires_width=1216,
                hires_height=672,
                hires_steps=4,
            )
        self.assertTrue(out_path.is_file())
        self.assertEqual(out_path.suffix, ".mp4")
        encode.assert_called_once()
        self.assertEqual(used_seed, 777)
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--mode") + 1], "vid_gen")
        self.assertEqual(cmd[cmd.index("--sigmas") + 1], "hyperflow-h3-flash-6")
        self.assertEqual(cmd[cmd.index("--video-frames") + 1], "56")
        self.assertEqual(cmd[cmd.index("--model-args") + 1], "minimax_h3_attn_chunk_budget=0.5")
        self.assertIn("--temporal-tiling", cmd)
        self.assertIn("--vae-tiling", cmd)
        self.assertIn("--diffusion-fa", cmd)
        self.assertIn("--hires", cmd)
        self.assertEqual(cmd[cmd.index("--hires-width") + 1], "1216")
        self.assertEqual(cmd[cmd.index("--hires-height") + 1], "672")
        self.assertTrue(out_path.with_suffix(".txt").is_file())

    def test_learned_3d_upscaler_lightvae_linear_type_i8_and_modern_flash_attn(self):
        self.assertEqual(list(h3_video.DIFFUSION_VARIANTS), ["hyperflow-fl2va-q4", "hyperflow-ref2va-q4", "h3-fl2va-q4"])
        self.assertEqual(list(h3_video.ENCODER_VARIANTS), ["p-h3-int8", "qwen3vl-32b-q4"])
        self.assertEqual(list(h3_video.VIDEO_VAE_VARIANTS), ["sol-int8", "lightvae-int8"])
        self.assertEqual(list(h3_video.ADAPTER_VARIANTS), ["none", "pi-h3-1.5-4step"])

        up_entry = h3_video.HIRES_UPSCALER_VARIANTS["h3-3d-fp16"]
        assert up_entry is not None
        for entry in (
            h3_video.DIFFUSION_VARIANTS["hyperflow-ref2va-q4"],
            h3_video.ENCODER_VARIANTS["p-h3-int8"],
            h3_video.VIDEO_VAE_VARIANTS["lightvae-int8"],
            h3_video.AUDIO_VAE,
            up_entry,
        ):
            p = h3_video.entry_path(entry)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"weights")

        self.manifest.write_text('{"tag":"master-1187-5fdf590"}', encoding="utf-8")
        flags = self.help_flags + " --hires-upscalers-dir --linear-type --flash-attn"
        ref_img = self.root / "ref.png"
        Image.new("RGB", (64, 64), (100, 120, 140)).save(ref_img)

        def fake_run(cmd, **kwargs):
            out = Path(cmd[cmd.index("-o") + 1])
            self.assertEqual(out.suffix, ".avi")
            out.write_bytes(b"fake-avi")

        def fake_encode(avi: Path, log=None, *, keep_audio=False):
            mp4 = avi.with_suffix(".mp4")
            mp4.write_bytes(b"encoded-mp4")
            avi.unlink()
            return mp4

        with patch.object(sdcpp, "binary_help", return_value=flags):
            with patch.object(sdcpp, "run", side_effect=fake_run) as run, \
                 patch.object(h3v_engine.video, "encode_mp4", side_effect=fake_encode):
                out_path, _ = h3v_engine.generate_video(
                    prompt="Reference cat dancing",
                    diffusion_key="hyperflow-ref2va-q4",
                    encoder_key="p-h3-int8",
                    vae_key="lightvae-int8",
                    ref_images=[ref_img],
                    steps=6,
                    seed=123,
                    hires_enable=True,
                    hires_upscaler="h3-3d-fp16",
                    hires_width=1216,
                    hires_height=672,
                    int8_gguf_gemm=True,
                )
        self.assertTrue(out_path.is_file())
        self.assertEqual(out_path.suffix, ".mp4")
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--hires-upscaler") + 1], h3_video.entry_path(up_entry).stem)
        self.assertEqual(cmd[cmd.index("--hires-upscalers-dir") + 1], str(h3_video.entry_path(up_entry).parent))
        self.assertEqual(cmd[cmd.index("--linear-type") + 1], "dit=i8")
        # Modern sd.cpp emits --flash-attn on instead of deprecated --diffusion-fa
        self.assertEqual(cmd[cmd.index("--flash-attn") + 1], "on")
        self.assertNotIn("--diffusion-fa", cmd)

    def test_pi_h3_1_5_adapter_runs_via_dgl_with_first_last_frame_and_build_guard(self):
        from scripts import maintenance

        self.assertIn(settings.model_repo_dir("Lakonik/pi-H3").name, maintenance._expected_model_dirs())
        adapter_entry = h3_video.ADAPTER_VARIANTS["pi-h3-1.5-4step"]
        assert adapter_entry is not None
        for entry in (
            h3_video.DIFFUSION_VARIANTS["h3-fl2va-q4"],
            h3_video.ENCODER_VARIANTS["p-h3-int8"],
            h3_video.VIDEO_VAE_VARIANTS["sol-int8"],
            h3_video.AUDIO_VAE,
            adapter_entry,
        ):
            p = h3_video.entry_path(entry)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"weights")

        # Rejects HyperFlow Flash with pi-H3 1.5
        with self.assertRaisesRegex(ValueError, "Base FL2VA"):
            h3v_engine.generate_video(
                prompt="test",
                diffusion_key="hyperflow-fl2va-q4",
                adapter_key="pi-h3-1.5-4step",
            )

        # Rejects old engine (< 1158)
        self.manifest.write_text('{"tag":"master-1154-3d0df00"}', encoding="utf-8")
        with self.assertRaisesRegex(sdcpp.EngineError, "1158"):
            h3v_engine.generate_video(
                prompt="test",
                diffusion_key="h3-fl2va-q4",
                encoder_key="p-h3-int8",
                vae_key="sol-int8",
                adapter_key="pi-h3-1.5-4step",
            )

        # Succeeds on build 1187 with DGL script + First/Last frame
        self.manifest.write_text('{"tag":"master-1187-5fdf590"}', encoding="utf-8")
        flags = self.help_flags + " --script --dgl-arg --linear-type --flash-attn"
        first_img = self.root / "first.png"
        last_img = self.root / "last.png"
        Image.new("RGB", (64, 64), (10, 20, 30)).save(first_img)
        Image.new("RGB", (64, 64), (200, 210, 220)).save(last_img)

        captured_script = {}

        def fake_dgl_run(cmd, **kwargs):
            script_path = Path(cmd[cmd.index("--script") + 1])
            text = script_path.read_text(encoding="utf-8")
            captured_script["text"] = text
            for line in text.splitlines():
                if line.strip().startswith("output_path = "):
                    out_p = Path(json.loads(line.split("=", 1)[1].strip()))
                    self.assertEqual(out_p.suffix, ".avi")
                    out_p.write_bytes(b"fake-pih3-avi")
                    break

        def fake_encode(avi: Path, log=None, *, keep_audio=False):
            self.assertTrue(keep_audio)
            mp4 = avi.with_suffix(".mp4")
            mp4.write_bytes(b"encoded-pih3-mp4")
            avi.unlink()
            return mp4

        with patch.object(sdcpp, "binary_help", return_value=flags):
            with patch.object(sdcpp, "run", side_effect=fake_dgl_run) as run, \
                 patch.object(h3v_engine.video, "encode_mp4", side_effect=fake_encode) as encode:
                out_path, used_seed = h3v_engine.generate_video(
                    prompt="A red fox running in snow",
                    diffusion_key="h3-fl2va-q4",
                    encoder_key="p-h3-int8",
                    vae_key="sol-int8",
                    adapter_key="pi-h3-1.5-4step",
                    init_image=first_img,
                    end_image=last_img,
                    seed=99,
                    int8_gguf_gemm=True,
                )
        self.assertTrue(out_path.is_file())
        self.assertEqual(out_path.suffix, ".mp4")
        encode.assert_called_once()
        self.assertEqual(used_seed, 99)
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[cmd.index("-M") + 1], "dgl")
        self.assertIn("--auto-fit", cmd)
        script = captured_script["text"]
        self.assertIn("weights_override = ", script)
        self.assertIn("apply_lora(base_model, load_lora(adapter_path), weight = 1.0)", script)
        self.assertIn('flash_attn_mode = "on"', script)
        self.assertIn('linear_type = "i8"', script)
        self.assertIn("keyframe_indices = [0, frames - 1]", script)
        self.assertIn("0.7142857143", script)
        self.assertIn("trim_audio = true", script)
        self.assertIn("Adapter: pi-h3-1.5-4step", out_path.with_suffix(".txt").read_text(encoding="utf-8"))

    def test_t2va_mode_selector_checkpoint_pairing_sol_and_spark_attn(self):
        import gradio as gr
        from atelier import hardware
        from atelier.ui import h3_video_tab

        self.assertIn("T2VA / FL2VA", h3_video.DIFFUSION_VARIANTS["hyperflow-fl2va-q4"].label)
        self.assertEqual([v for _, v in h3_video.VIDEO_MODES], ["t2va", "fl2va", "ref2va", "extend"])
        self.assertEqual(h3_video.preferred_diffusion_for_mode("ref2va", "hyperflow-fl2va-q4"), "hyperflow-ref2va-q4")
        self.assertEqual(h3_video.preferred_diffusion_for_mode("fl2va", "hyperflow-ref2va-q4"), "hyperflow-fl2va-q4")
        self.assertEqual(h3_video.preferred_diffusion_for_mode("t2va", "hyperflow-fl2va-q4"), "hyperflow-fl2va-q4")
        self.assertEqual(h3_video.preferred_diffusion_for_mode("extend", "hyperflow-fl2va-q4"), "hyperflow-fl2va-q4")
        self.assertEqual(h3v_engine.align_overlap(56, 22), 22)
        self.assertEqual(h3v_engine.align_overlap(56, 5), 5)
        self.assertEqual(h3v_engine.align_overlap(22, 22), 5)

        with gr.Blocks() as demo:
            h3_video_tab.build_h3_video_tab()
        self.addCleanup(demo.close)
        by_id = {getattr(b, "elem_id", None): b for b in demo.blocks.values()}
        self.assertEqual(by_id["h3v-mode"].value, "t2va")
        self.assertIn("h3v-attn-mode", by_id)
        self.assertIn("h3v-extend-video", by_id)
        self.assertIn("h3v-send-extend", by_id)
        on_mode = next(f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == "_on_mode_change")
        diff_upd, hint, first_upd, last_upd, ref_upd, ext_upd, ov_upd, _ = on_mode(
            "t2va", "hyperflow-fl2va-q4", "p-h3-int8", "sol-int8", "latent-bicubic", "none"
        )
        self.assertIn("T2VA", hint)
        self.assertFalse(first_upd["visible"])
        self.assertFalse(last_upd["visible"])
        self.assertFalse(ref_upd["visible"])
        self.assertFalse(ext_upd["visible"])
        self.assertFalse(ov_upd["visible"])
        diff_ref, _, first_r, last_r, ref_r, ext_r, ov_r, _ = on_mode(
            "ref2va", "hyperflow-fl2va-q4", "p-h3-int8", "sol-int8", "latent-bicubic", "none"
        )
        self.assertEqual(diff_ref["value"], "hyperflow-ref2va-q4")
        self.assertFalse(first_r["visible"])
        self.assertTrue(ref_r["visible"])
        self.assertFalse(ext_r["visible"])
        self.assertFalse(ov_r["visible"])

        _, ext_hint, _, _, _, ext_v, ov_v, _ = on_mode(
            "extend", "hyperflow-fl2va-q4", "p-h3-int8", "sol-int8", "latent-bicubic", "none"
        )
        self.assertIn("Extend", ext_hint)
        self.assertTrue(ext_v["visible"])
        self.assertTrue(ov_v["visible"])

        send_ext = next(f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == "_send_to_extend")
        dummy_clip = self.root / "clip.mp4"
        dummy_clip.write_bytes(b"mp4")
        res = send_ext(str(dummy_clip), "hyperflow-fl2va-q4", "p-h3-int8", "sol-int8", "latent-bicubic", "none")
        self.assertEqual(res[0]["value"], "extend")
        self.assertEqual(res[6]["value"], str(dummy_clip))
        self.assertTrue(res[6]["visible"])

        # Sol-Attn & Spark-Attn emit --attn-type diffusion=sol / diffusion=spark on Ampere+
        for entry in (
            h3_video.DIFFUSION_VARIANTS["hyperflow-fl2va-q4"],
            h3_video.ENCODER_VARIANTS["p-h3-int8"],
            h3_video.VIDEO_VAE_VARIANTS["sol-int8"],
            h3_video.AUDIO_VAE,
        ):
            p = h3_video.entry_path(entry)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"weights")

        ampere = hardware.Gpu(0, "RTX 3090", 24, "ampere", True, "8.6")
        turing = hardware.Gpu(0, "RTX 2080 Ti", 11, "turing", True, "7.5")

        def fake_run(cmd, **kwargs):
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"fake-avi")

        def fake_encode(avi: Path, log=None, *, keep_audio=False):
            mp4 = avi.with_suffix(".mp4")
            mp4.write_bytes(b"encoded-mp4")
            avi.unlink()
            return mp4

        with patch.object(hardware, "detect_gpus", return_value=(ampere,)), \
             patch.object(sdcpp, "binary_help", return_value=self.help_flags + " --attn-type auto|flash|sage|int8|sol|spark|off --flash-attn"), \
             patch.object(sdcpp, "run", side_effect=fake_run) as run, \
             patch.object(h3v_engine.video, "encode_mp4", side_effect=fake_encode):
            h3v_engine.generate_video(
                prompt="T2VA surfing kitten",
                diffusion_key="hyperflow-fl2va-q4",
                encoder_key="p-h3-int8",
                vae_key="sol-int8",
                sol_attn=True,
                seed=42,
            )
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--attn-type") + 1], "diffusion=sol")
            self.assertNotIn("--init-img", cmd)
            self.assertNotIn("-r", cmd)

            h3v_engine.generate_video(
                prompt="T2VA spark kitten",
                diffusion_key="hyperflow-fl2va-q4",
                encoder_key="p-h3-int8",
                vae_key="sol-int8",
                attn_mode="spark",
                seed=42,
            )
            cmd_spark = run.call_args.args[0]
            self.assertEqual(cmd_spark[cmd_spark.index("--attn-type") + 1], "diffusion=spark")

        # Spark-Attn is skipped gracefully on Turing (SM75) and older sd-cli without 'spark' in --help.
        turing_logs: list[str] = []
        with patch.object(hardware, "detect_gpus", return_value=(turing,)), \
             patch.object(sdcpp, "binary_help", return_value=self.help_flags + " --attn-type auto|flash|sage|int8|sol|spark|off --flash-attn"), \
             patch.object(sdcpp, "run", side_effect=fake_run) as run, \
             patch.object(h3v_engine.video, "encode_mp4", side_effect=fake_encode):
            h3v_engine.generate_video(
                prompt="T2VA turing spark fallback",
                diffusion_key="hyperflow-fl2va-q4",
                encoder_key="p-h3-int8",
                vae_key="sol-int8",
                attn_mode="spark",
                seed=42,
                log=turing_logs.append,
            )
        self.assertNotIn("--attn-type", run.call_args.args[0])
        self.assertTrue(any("Spark-Attn skipped" in line for line in turing_logs))

        # If FFmpeg is unavailable offline, generate_video keeps the saved AVI rather than failing.
        logs: list[str] = []
        with patch.object(hardware, "detect_gpus", return_value=(ampere,)), \
             patch.object(sdcpp, "binary_help", return_value=self.help_flags + " --attn-type --flash-attn"), \
             patch.object(sdcpp, "run", side_effect=fake_run), \
             patch.object(h3v_engine.video, "encode_mp4", side_effect=sdcpp.EngineError("offline")):
            fallback_path, _ = h3v_engine.generate_video(
                prompt="T2VA offline fallback",
                diffusion_key="hyperflow-fl2va-q4",
                encoder_key="p-h3-int8",
                vae_key="sol-int8",
                seed=43,
                log=logs.append,
            )
        self.assertEqual(fallback_path.suffix, ".avi")
        self.assertTrue(fallback_path.is_file())
        self.assertTrue(fallback_path.with_suffix(".txt").is_file())
        self.assertTrue(any("keeping saved AVI" in line for line in logs))

    def test_extend_video_external_tail_and_lossless_npy_chaining_with_real_ffmpeg(self):
        import subprocess
        from atelier import hardware
        from atelier.engine import video as vid_engine

        for entry in (
            h3_video.DIFFUSION_VARIANTS["hyperflow-fl2va-q4"],
            h3_video.ENCODER_VARIANTS["p-h3-int8"],
            h3_video.VIDEO_VAE_VARIANTS["sol-int8"],
            h3_video.AUDIO_VAE,
        ):
            p = h3_video.entry_path(entry)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"weights")

        ffmpeg = vid_engine._ffmpeg_exe()
        src_mp4 = self.root / "clip_a.mp4"
        subprocess.run(
            [
                ffmpeg, "-nostdin", "-v", "error", "-y",
                "-f", "lavfi", "-i", "testsrc2=size=320x320:rate=24:duration=1.5",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=1.5",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-ac", "2", str(src_mp4),
            ],
            check=True,
        )

        ampere = hardware.Gpu(0, "RTX 3060", 12, "ampere", True, "8.6")
        flags = self.help_flags + " --script --dgl-arg --attn-type auto|flash|sage|int8|sol|spark|off --flash-attn"
        scripts: list[str] = []

        def fake_extend_dgl(cmd, **kwargs):
            script_path = Path(cmd[cmd.index("--script") + 1])
            text = script_path.read_text(encoding="utf-8")
            scripts.append(text)
            out_b = save_lat = None
            for line in text.splitlines():
                s_line = line.strip()
                if s_line.startswith("output_b_path = "):
                    out_b = Path(json.loads(s_line.split("=", 1)[1].strip()))
                elif s_line.startswith("save_latent_path = "):
                    save_lat = Path(json.loads(s_line.split("=", 1)[1].strip()))
                elif s_line.startswith("tail_avi_path = "):
                    tail_p = Path(json.loads(s_line.split("=", 1)[1].strip()))
                    self.assertTrue(tail_p.is_file() and tail_p.stat().st_size > 0)
            assert out_b is not None and save_lat is not None
            subprocess.run(
                [
                    ffmpeg, "-nostdin", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=size=320x320:rate=24:duration=1.0",
                    "-f", "lavfi", "-i", "sine=frequency=660:sample_rate=44100:duration=1.0",
                    "-c:v", "mjpeg", "-c:a", "pcm_s16le", "-ac", "2", str(out_b),
                ],
                check=True,
            )
            save_lat.write_bytes(b"fake-npy-latent")

        with patch.object(hardware, "detect_gpus", return_value=(ampere,)), \
             patch.object(sdcpp, "binary_help", return_value=flags), \
             patch.object(sdcpp, "run", side_effect=fake_extend_dgl):
            # Pass 1: external MP4 (no .npy sidecar) -> extracts tail AVI and encodes via VAE + Audio VAE.
            ext1, seed1 = h3v_engine.generate_video(
                prompt="The wave reaches the golden beach",
                diffusion_key="hyperflow-fl2va-q4",
                encoder_key="p-h3-int8",
                vae_key="sol-int8",
                width=320,
                height=320,
                video_frames=56,
                steps=6,
                seed=101,
                extend_video=src_mp4,
                overlap_frames=22,
                attn_mode="spark",
            )
            self.assertEqual(seed1, 101)
            self.assertEqual(ext1.suffix, ".mp4")
            self.assertTrue(ext1.is_file())
            self.assertTrue(ext1.with_suffix(".npy").is_file())
            self.assertTrue(ext1.with_suffix(".latent.json").is_file())
            meta1 = vid_engine.probe_video(ext1)
            self.assertTrue(meta1["has_audio"])
            self.assertGreater(meta1["duration"], 2.2)
            self.assertIn("video::load(tail_avi_path", scripts[0])
            self.assertIn("audio_vae_encode(", scripts[0])
            self.assertIn('attn_type = "spark"', scripts[0])
            self.assertIn("denoise_mask = continuation.mask", scripts[0])
            self.assertIn("0.982655942", scripts[0])  # HyperFlow 6-step sigma schedule

            # Pass 2: chained extend at same shape -> reuses lossless .npy latent directly.
            ext2, _ = h3v_engine.generate_video(
                prompt="Sunset clouds glow over the water",
                diffusion_key="hyperflow-fl2va-q4",
                encoder_key="p-h3-int8",
                vae_key="sol-int8",
                width=320,
                height=320,
                video_frames=56,
                steps=6,
                seed=102,
                extend_video=ext1,
                overlap_frames=22,
            )
            self.assertTrue(ext2.is_file())
            self.assertIn("tensor::load(source_latent_path)", scripts[1])
            self.assertNotIn("video::load(tail_avi_path", scripts[1])

            # Pass 3: changed resolution -> skips mismatched .npy and falls back to tail AVI encode.
            ext3, _ = h3v_engine.generate_video(
                prompt="Wider angle shot",
                diffusion_key="hyperflow-fl2va-q4",
                encoder_key="p-h3-int8",
                vae_key="sol-int8",
                width=352,
                height=320,
                video_frames=56,
                steps=6,
                seed=103,
                extend_video=ext2,
                overlap_frames=22,
            )
            self.assertTrue(ext3.is_file())
            self.assertIn("video::load(tail_avi_path", scripts[2])
            self.assertNotIn("tensor::load(source_latent_path)", scripts[2])


if __name__ == "__main__":
    unittest.main()
