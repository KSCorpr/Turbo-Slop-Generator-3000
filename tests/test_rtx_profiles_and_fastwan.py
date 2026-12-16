"""Unit tests for one-click RTX header profiles, batch seed ordering, and FastWan 2.2 5B."""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import gradio as gr
from PIL import Image

from atelier import fastwan, hardware, model_catalog, settings
from atelier.engine import fastwan as motion
from atelier.engine import sdcpp, video
from atelier.ui import fastwan_tab
from atelier.ui.profile_bar import header_html, profile_key
from atelier.ui.settings_tab import _save

GTX = hardware.Gpu(0, "NVIDIA GeForce GTX 1080 Ti", 11, "pascal", False)
RTX = hardware.Gpu(1, "NVIDIA GeForce RTX 3060", 12, "ampere", True)
OFFICE = hardware.Gpu(0, "NVIDIA GeForce RTX 2080 Ti", 11, "turing", True)
HELP = (
    "--auto-fit on|off --t5xxl --video-frames --sigmas --vae-tile-size --max-vram "
    "--fps --temporal-tiling --flash-attn --vae-tiling --offload-to-cpu --disable-prefetch"
)


class RtxProfilesAndFastWanTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in (
            "MODELS_DIR", "OUTPUT_DIR", "TMP_DIR", "USERDATA_DIR", "PREFS_FILE",
            "LORA_DIR", "CUSTOM_DIR", "BIN_DIR", "CACHE_DIR",
        ):
            self.enterContext(patch.object(settings, name, self.root / name))
        self.cards = self.enterContext(patch.object(hardware, "detect_gpus", return_value=(GTX, RTX)))
        self.enterContext(patch.object(hardware, "free_vram_gb", return_value=10.0))
        self.enterContext(patch.object(settings, "find_sd_cli", return_value=self.root / "sd-cli.exe"))
        self.enterContext(patch.object(sdcpp, "binary_help", return_value=HELP))
        settings.ensure_dirs()
        self.image = self.root / "photo.png"
        Image.new("RGB", (192, 128), "#91683b").save(self.image)

    def test_device_remap_header_and_portable_fallback(self):
        from atelier.ui.profile_bar import PROFILES

        self.assertEqual(PROFILES, (("Auto", "auto"), ("RTX 3060", "home"), ("2080 Ti", "office")))
        p = _save(**hardware.studio_profile("home"), theme="dark", download_limit_mbps=8)
        self.assertEqual((settings.generation_gpu_index(p), p["text_gpu_index"]), (1, 1))
        self.assertIn("RTX 3060", header_html(p))
        self.assertNotIn("GTX", header_html(p))
        self.cards.return_value = (replace(RTX, index=0),)
        p = settings.load_prefs()
        self.assertEqual((settings.generation_gpu_index(p), p["text_gpu_index"]), (0, 0))
        self.assertNotIn("GTX not detected", header_html(p))
        self.cards.return_value = (OFFICE,)
        self.assertEqual(profile_key(settings.load_prefs()), "auto")
        with self.assertRaises(ValueError):
            hardware.studio_profile("home")
        p = _save(**hardware.studio_profile("office"))
        self.assertEqual((p["auto_gpu_index"], p["text_gpu_index"]), (0, 0))
        self.assertEqual(profile_key(_save(system_mode="manual", gpu_index=0)), None)
        p = _save(**hardware.studio_profile("auto"))
        self.assertEqual((p["theme"], p["download_limit_mbps"]), ("dark", 8))
        self.assertIsNone(p["auto_gpu_index"])
        self.assertIsNone(p["text_gpu_index"])

    def test_physical_variants(self):
        self.assertEqual(hardware.studio_profile("home", (RTX,))["text_gpu_index"], 1)
        self.assertEqual(hardware.studio_profile("home", (RTX, replace(GTX, name="GTX 1080")))["text_gpu_index"], 1)
        for card in (replace(RTX, name="RTX 3060 Ti"), replace(RTX, vram_gb=8), GTX):
            with self.assertRaises(ValueError):
                hardware.studio_profile("home", (card,))

    def test_collect_outputs_preserves_numeric_batch_seed_order(self):
        base = settings.OUTPUT_DIR / "batch-test.png"
        # Case 1: first file unnumbered + numbered 1..10
        base.write_bytes(b"0")
        for i in range(1, 11):
            base.with_name(f"{base.stem}_{i}.png").write_bytes(str(i).encode())
        collected = sdcpp.collect_outputs(base, 11)
        self.assertEqual(
            [p.name for p in collected],
            ["batch-test.png"] + [f"batch-test_{i}.png" for i in range(1, 11)],
        )

        # Case 2: all numbered 0..10 (no base file)
        base.unlink()
        base.with_name(f"{base.stem}_0.png").write_bytes(b"0")
        collected2 = sdcpp.collect_outputs(base, 11)
        self.assertEqual(
            [p.name for p in collected2],
            [f"batch-test_{i}.png" for i in range(0, 11)],
        )

    def _tiny_pack(self, variant: str):
        for weight in fastwan.WEIGHTS.values():
            self.assertRegex(weight.revision, "^[0-9a-f]{40}$")
            self.assertRegex(weight.sha, "^[0-9a-f]{64}$")
        fixtures = {
            key: replace(w, sha=hashlib.sha256(w.filename.encode()).hexdigest())
            for key, w in fastwan.WEIGHTS.items()
        }
        self.enterContext(patch.dict(fastwan.WEIGHTS, fixtures))
        for weight in fastwan.parts(variant).values():
            path = weight.path()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(weight.filename.encode())
        fastwan.verified(variant, log=lambda _: None)

    def test_fastwan_shared_downloads_maintenance_and_fingerprint_changes(self):
        from scripts import maintenance

        expected_dirs = maintenance._expected_model_dirs()
        for weight in fastwan.WEIGHTS.values():
            self.assertIn(settings.model_repo_dir(weight.repo).name, expected_dirs)

        self._tiny_pack("q6")
        self.assertTrue(model_catalog.ready(fastwan.PACKAGE, "q6"))
        self.assertEqual(fastwan.preferred(settings.load_prefs()), "q6")
        new = fastwan.WEIGHTS["q8"]

        def fetch(**kwargs):
            self.assertEqual(kwargs["filename"], new.filename)
            self.assertEqual(kwargs["revision"], new.revision)
            new.path().write_bytes(new.filename.encode())

        with patch.object(fastwan.transfers, "hf_hub_download", side_effect=fetch) as downloader:
            model_catalog.install(fastwan.PACKAGE, "q8", log=lambda _: None)
            downloader.assert_called_once()
        self.assertEqual(fastwan.preferred(settings.load_prefs()), "q8")
        new.path().write_bytes(b"corrupt")
        self.assertFalse(fastwan.ready("q8"))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            fastwan.verified("q8", log=lambda _: None)

    def test_fastwan_native_video_command_retry_and_real_ffmpeg_outputs(self):
        self._tiny_pack("q8")
        ffmpeg = video._ffmpeg_exe()
        commands = []

        def run(cmd, *, log, gpu_index):
            self.assertEqual(gpu_index, 1)
            commands.append(cmd)
            with Image.open(cmd[cmd.index("--init-img") + 1]) as im:
                self.assertEqual(im.size, (384, 640))
            if len(commands) == 1:
                raise sdcpp.VramError("simulated GPU pressure")
            subprocess.run(
                [
                    ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=128x80:rate=16", "-frames:v", "33", "-c:v",
                    "mjpeg", "-threads", "1", cmd[cmd.index("-o") + 1],
                ],
                check=True,
            )

        with patch.object(sdcpp, "run", side_effect=run):
            mp4, sequence, seed = motion.render(
                "Waves", self.image, "portrait", "draft", 2, "push",
                44, export_png=True, log=lambda _: None,
            )
        self.assertEqual(seed, 44)
        self.assertEqual(len(commands), 2)
        for i, cmd in enumerate(commands):
            for flag, value in {
                "--mode": "vid_gen", "--steps": "3", "--sigmas": motion.SIGMAS,
                "--sampling-method": "lcm", "--fps": "16", "--video-frames": "33",
                "--flash-attn": "off,diffusion=on", "-s": "44", "-W": "384", "-H": "640",
                "--max-vram": ("7", "5.5")[i],
                "--vae-tile-size": ("256x256", "128x128")[i],
            }.items():
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
            self.assertIn("--t5xxl", cmd)
            self.assertNotIn("--llm", cmd)
            self.assertIn("--offload-to-cpu", cmd)
            self.assertIn("--vae-tiling", cmd)
            self.assertEqual("--disable-prefetch" in cmd, bool(i))
        self.assertIn(b"ftyp", mp4.read_bytes()[:16])
        self.assertFalse(mp4.with_suffix(".avi").exists())
        self.assertEqual(json.loads(mp4.with_suffix(".json").read_text())["seed"], 44)
        with zipfile.ZipFile(sequence) as archive:
            self.assertEqual(archive.namelist(), [f"frame-{n:05d}.png" for n in range(33)])
            with archive.open("frame-00032.png") as frame, Image.open(frame) as im:
                self.assertEqual(im.size, (128, 80))

    def test_fastwan_office_no_reference_no_retry_and_tab_mounts_flat(self):
        self.cards.return_value = (OFFICE,)
        self._tiny_pack("q6")
        with patch.object(hardware, "free_vram_gb", return_value=6.25), \
             patch.object(sdcpp, "run", side_effect=sdcpp.EngineError("cancelled")) as run:
            with self.assertRaisesRegex(sdcpp.EngineError, "cancelled"):
                motion.render("Waves", None, "wide", "finish", 5, "static", 99, log=lambda _: None)
        run.assert_called_once()
        cmd = run.call_args.args[0]
        self.assertEqual(run.call_args.kwargs["gpu_index"], 0)
        self.assertNotIn("--init-img", cmd)
        self.assertEqual(cmd[cmd.index("--video-frames") + 1], "81")
        self.assertEqual(cmd[cmd.index("--max-vram") + 1], "5")
        self.assertIn("q6_k", cmd[cmd.index("--diffusion-model") + 1])

        with gr.Blocks() as demo:
            fastwan_tab.build_fastwan_tab()
        self.addCleanup(demo.close)
        accordions = [b for b in demo.blocks.values() if isinstance(b, gr.Accordion)]
        self.assertEqual(accordions, [])
        elem_ids = {getattr(b, "elem_id", None) for b in demo.blocks.values()}
        self.assertTrue({"fastwan-prompt", "fastwan-run", "fastwan-install", "fastwan-output", "fastwan-spark-attn"}.issubset(elem_ids))

        # Spark-Attn emits --attn-type diffusion=spark on Ampere+ (RTX 3060) when supported.
        self.cards.return_value = (GTX, RTX)
        self._tiny_pack("q8")
        spark_help = HELP + " --attn-type auto|flash|sage|int8|sol|spark|off"
        with patch.object(sdcpp, "binary_help", return_value=spark_help), \
             patch.object(sdcpp, "run", side_effect=sdcpp.EngineError("stop")) as run:
            with self.assertRaisesRegex(sdcpp.EngineError, "stop"):
                motion.render("Waves", None, "wide", "finish", 5, "static", 7, spark_attn=True, log=lambda _: None)
        cmd_spark = run.call_args.args[0]
        self.assertIn("--attn-type", cmd_spark)
        self.assertEqual(cmd_spark[cmd_spark.index("--attn-type") + 1], "diffusion=spark")


if __name__ == "__main__":
    unittest.main()
