"""Unit tests for LTX-2.5 22B Video + Audio catalog, engine, and CLI wiring."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from atelier import ltx_video as catalog
from atelier import model_catalog, model_store, settings, transfers
from atelier.engine import ltx_video as engine
from atelier.engine import sdcpp, video


_FULL_CLI_OPTS = frozenset({
    "--mode", "--diffusion-model", "--vae", "--audio-vae", "--llm",
    "--cfg-scale", "--sampling-method", "--scheduler", "--sigmas",
    "--video-frames", "--fps", "--init-img", "--end-img",
    "--temporal-tiling", "--hires", "--hires-upscaler", "--hires-upscalers-dir",
    "--hires-steps", "--hires-sigmas", "--hires-scale", "--hires-denoising-strength",
    "--auto-fit", "--max-vram", "--max-ram", "--vae-tiling", "--vae-tile-size",
    "--diffusion-fa", "--flash-attn", "--offload-to-cpu", "--disable-prefetch",
    "--attn-type", "--sage-attn",
})


def _make_fake_files(root: Path, variant: str = "distilled-q3") -> dict[str, Path]:
    spec = catalog.get_spec(variant)
    files = {
        "diffusion_model": root / Path(spec.weight.filename).name,
        "text_encoder": root / Path(catalog.SHARED_WEIGHTS["text_encoder"].filename).name,
        "vae": root / Path(catalog.SHARED_WEIGHTS["vae"].filename).name,
        "audio_vae": root / Path(catalog.SHARED_WEIGHTS["audio_vae"].filename).name,
        "upscaler": root / Path(catalog.SHARED_WEIGHTS["upscaler"].filename).name,
    }
    for p in files.values():
        p.write_bytes(b"weights")
    return files


class LtxCatalogTests(unittest.TestCase):
    def test_variants_are_ungated_and_sha_pinned(self):
        self.assertIn("distilled-q3", catalog.DIFFUSION_SPECS)
        self.assertIn("distilled-q4", catalog.DIFFUSION_SPECS)
        self.assertIn("distilled-q2", catalog.DIFFUSION_SPECS)
        self.assertIn("dev-q3", catalog.DIFFUSION_SPECS)
        self.assertIn("dev-q4", catalog.DIFFUSION_SPECS)
        for key in catalog.DIFFUSION_SPECS:
            parts = catalog.parts(key, include_audio=True, include_upscaler=True)
            self.assertEqual(
                set(parts),
                {"diffusion_model", "text_encoder", "vae", "audio_vae", "upscaler"},
            )
            for w in parts.values():
                self.assertEqual(len(w.sha), 64)
                self.assertNotIn("Lightricks/", w.repo)

    def test_model_catalog_registers_ltx25_package(self):
        pkg = model_catalog.get(catalog.PACKAGE)
        self.assertIsNotNone(pkg)
        self.assertEqual(pkg.category, "Video & 3D")
        self.assertEqual(pkg.variants, catalog.VARIANTS)

    def test_verified_downloads_and_checks_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            def fake_download(*, repo_id, filename, revision, local_dir):
                target = Path(local_dir) / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"ok")
                return str(target)

            with patch.object(settings, "MODELS_DIR", tmp_path), \
                 patch.object(transfers, "hf_hub_download", side_effect=fake_download) as dl, \
                 patch.object(model_store, "known", side_effect=[False] * 20), \
                 patch.object(model_store, "digest", side_effect=lambda p, _c=None: next(
                     w.sha for w in catalog.parts("distilled-q3").values() if p.name == Path(w.filename).name
                 )), \
                 patch.object(model_store, "remember") as remember:
                files = catalog.verified("distilled-q3", download=True, log=lambda _: None)
            self.assertEqual(dl.call_count, 5)
            self.assertEqual(remember.call_count, 5)
            self.assertEqual(set(files), {"diffusion_model", "text_encoder", "vae", "audio_vae", "upscaler"})


class LtxEngineTests(unittest.TestCase):
    def test_align_frames_snaps_to_8k_plus_1(self):
        self.assertEqual(engine.align_frames(1), 9)
        self.assertEqual(engine.align_frames(49), 49)
        self.assertEqual(engine.align_frames(50), 49)
        self.assertEqual(engine.align_frames(120), 121)
        self.assertEqual(engine.align_frames(241), 241)

    def test_distilled_build_cmd_uses_official_sigmas_audio_and_x2_hires(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cli = root / "sd-cli"
            cli.write_bytes(b"bin")
            files = _make_fake_files(root, "distilled-q3")
            with patch.object(sdcpp, "supported_options", return_value=_FULL_CLI_OPTS), \
                 patch.object(sdcpp, "binary_help", return_value="--auto-fit on|off"), \
                 patch("atelier.hardware.detect_gpus", return_value=()), \
                 patch("atelier.hardware.free_vram_gb", return_value=11.0):
                req, meta = engine.build_request(
                    cli,
                    files,
                    "A red vintage convertible on a coastal cliff at sunset, waves crashing",
                    variant="distilled-q3",
                    resolution="640x384",
                    frames=121,
                    seed=42,
                    enable_audio=True,
                    hires_upscale=True,
                    prefs={},
                )
                cmd = sdcpp.build_vid_gen_cmd(cli, req, root / "out.avi")
        self.assertIn("--audio-vae", cmd)
        self.assertIn("--sigmas", cmd)
        self.assertEqual(cmd[cmd.index("--sigmas") + 1], engine.DISTILLED_SIGMAS)
        self.assertEqual(cmd[cmd.index("--cfg-scale") + 1], "1.0")
        self.assertIn("--hires", cmd)
        self.assertEqual(cmd[cmd.index("--hires-sigmas") + 1], engine.DISTILLED_HIRES_SIGMAS)
        self.assertEqual(cmd[cmd.index("--hires-upscaler") + 1], "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0")
        self.assertEqual(meta["output_width"], 1280)
        self.assertEqual(meta["output_height"], 768)

    def test_dev_build_cmd_uses_ltx2_scheduler_cfg3_negative_and_first_last_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cli = root / "sd-cli"
            cli.write_bytes(b"bin")
            files = _make_fake_files(root, "dev-q3")
            first = root / "first.png"
            last = root / "last.png"
            Image.new("RGB", (64, 64), "red").save(first)
            Image.new("RGB", (64, 64), "blue").save(last)
            with patch.object(sdcpp, "supported_options", return_value=_FULL_CLI_OPTS), \
                 patch.object(sdcpp, "binary_help", return_value="--auto-fit on|off"), \
                 patch("atelier.hardware.detect_gpus", return_value=()), \
                 patch("atelier.hardware.free_vram_gb", return_value=12.0):
                req, meta = engine.build_request(
                    cli,
                    files,
                    "A cat morphing into a glowing lantern",
                    variant="dev-q3",
                    negative="blurry, distorted",
                    resolution="768x448",
                    frames=97,
                    steps=24,
                    cfg_scale=3.5,
                    seed=7,
                    first_frame=first,
                    last_frame=last,
                    enable_audio=False,
                    hires_upscale=False,
                    prefs={},
                )
                cmd = sdcpp.build_vid_gen_cmd(cli, req, root / "out.avi")
        self.assertNotIn("--audio-vae", cmd)
        self.assertNotIn("--sigmas", cmd)
        self.assertEqual(cmd[cmd.index("--scheduler") + 1], "ltx2")
        self.assertEqual(cmd[cmd.index("--steps") + 1], "24")
        self.assertEqual(cmd[cmd.index("--cfg-scale") + 1], "3.5")
        self.assertEqual(cmd[cmd.index("-n") + 1], "blurry, distorted")
        self.assertIn("--init-img", cmd)
        self.assertIn("--end-img", cmd)
        self.assertNotIn("--hires", cmd)
        self.assertFalse(meta["audio"])

    def test_last_frame_without_first_frame_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cli = root / "sd-cli"
            cli.write_bytes(b"bin")
            files = _make_fake_files(root)
            last = root / "last.png"
            last.write_bytes(b"x")
            with self.assertRaises(ValueError):
                engine.build_request(cli, files, "hello", last_frame=last)

    def test_render_retries_on_vram_error_and_encodes_mp4_with_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cli = root / "sd-cli"
            cli.write_bytes(b"bin")
            files = _make_fake_files(root)
            avi = root / "ltx-2.5-test.avi"
            mp4 = root / "ltx-2.5-test.mp4"
            calls: list[list[str]] = []

            def fake_run(cmd, log=None, gpu_index=None):
                calls.append(cmd)
                if len(calls) == 1:
                    raise sdcpp.VramError("CUDA out of memory")
                avi.write_bytes(b"RIFF....AVI ")

            def fake_encode(path, log=None, *, keep_audio=False):
                self.assertTrue(keep_audio)
                mp4.write_bytes(b"mp4")
                return mp4

            with patch.object(settings, "find_sd_cli", return_value=cli), \
                 patch.object(settings, "TMP_DIR", root), \
                 patch.object(settings, "OUTPUT_DIR", root), \
                 patch.object(catalog, "verified", return_value=files), \
                 patch.object(sdcpp, "unique_output", return_value=avi), \
                 patch.object(sdcpp, "supported_options", return_value=_FULL_CLI_OPTS), \
                 patch.object(sdcpp, "binary_help", return_value="--auto-fit on|off"), \
                 patch.object(sdcpp, "run", side_effect=fake_run), \
                 patch.object(video, "encode_mp4", side_effect=fake_encode), \
                 patch("atelier.hardware.detect_gpus", return_value=()), \
                 patch("atelier.hardware.free_vram_gb", return_value=11.0):
                out, seed = engine.render(
                    "Rain falling on a neon street with distant thunder",
                    variant="distilled-q3",
                    resolution="640x384",
                    frames=121,
                    seed=123,
                    enable_audio=True,
                    hires_upscale=True,
                    log=lambda _: None,
                )
            self.assertEqual(out, mp4)
            self.assertEqual(seed, 123)
            self.assertEqual(len(calls), 2)
            self.assertIn("--disable-prefetch", calls[1])
            self.assertIn("128x128", calls[1])
            sidecar = json.loads(avi.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(sidecar["model_id"], "ltx-2.5-22b")
            self.assertTrue(sidecar["audio"])
            self.assertTrue(sidecar["hires_upscale"])

    def test_convert_saved_avi_preserves_ltx_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            avi = root / "ltx-2.5-saved.avi"
            avi.write_bytes(b"avi")
            with patch.object(settings, "OUTPUT_DIR", root), \
                 patch.object(video, "encode_mp4", return_value=avi.with_suffix(".mp4")) as enc:
                video.convert_saved_avi("ltx-2.5-saved.avi")
            self.assertTrue(enc.call_args.kwargs["keep_audio"])


if __name__ == "__main__":
    unittest.main()
