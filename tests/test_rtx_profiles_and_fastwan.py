"""Unit tests for one-click RTX header profiles and batch seed ordering."""
from __future__ import annotations

from dataclasses import replace
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from atelier import hardware, settings
from atelier.engine import sdcpp
from atelier.ui.profile_bar import header_html, profile_key
from atelier.ui.settings_tab import _save

GTX = hardware.Gpu(0, "NVIDIA GeForce GTX 1080 Ti", 11, "pascal", False)
RTX = hardware.Gpu(1, "NVIDIA GeForce RTX 3060", 12, "ampere", True)
OFFICE = hardware.Gpu(0, "NVIDIA GeForce RTX 2080 Ti", 11, "turing", True)
HELP = (
    "--auto-fit on|off --t5xxl --video-frames --sigmas --vae-tile-size --max-vram "
    "--fps --temporal-tiling --flash-attn --vae-tiling --offload-to-cpu --disable-prefetch"
)


class RtxProfilesTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
