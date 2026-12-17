"""Verify Toolkit upgrades: Depth Anything 3 (DA3-SMALL) and BiRefNet installers & probes."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from atelier import model_catalog, model_updates, settings
from atelier.engine import tools
from scripts import setup_tools


class ToolkitUpgradesTests(unittest.TestCase):
    def test_depth_anything_3_and_birefnet_replaced_legacy_models(self):
        self.assertEqual(setup_tools.DEPTH_REPO, "depth-anything/DA3-SMALL")
        self.assertEqual(setup_tools.BG_REPO, "ZhengPeng7/BiRefNet")

        depth_pkg = model_catalog.get("tool:depth")
        bg_pkg = model_catalog.get("tool:bg")
        self.assertIn("Depth Anything 3", depth_pkg.name)
        self.assertIn("BiRefNet", bg_pkg.name)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(settings, "ROOT", root), \
                 patch.object(settings, "MODELS_DIR", root / "models"), \
                 patch.object(settings, "LORA_DIR", root / "loras"), \
                 patch.object(tools, "TOOLS_DIR", root / "tools_repo"), \
                 patch.object(tools, "DEPTH_MODEL_DIR", root / "tools_repo" / "depth" / "model"), \
                 patch.object(tools, "BG_MODEL_DIR", root / "tools_repo" / "bg" / "model"):
                roots = {r: p for p, r, _ in model_updates._roots()}
                self.assertIn("depth-anything/DA3-SMALL", roots)
                self.assertIn("ZhengPeng7/BiRefNet", roots)
                self.assertNotIn("briaai/RMBG-1.4", roots)
                self.assertNotIn("depth-anything/Depth-Anything-V2-Small-hf", roots)

                self.assertFalse(tools.depth_is_installed())
                tools.DEPTH_MODEL_DIR.mkdir(parents=True)
                (tools.DEPTH_MODEL_DIR / "model.safetensors").write_bytes(b"da3")
                # Without source runtime directory, depth_is_installed remains False.
                self.assertFalse(tools.depth_is_installed())
                da3_init = tools.TOOLS_DIR / "depth" / "source" / "src" / "depth_anything_3" / "__init__.py"
                da3_init.parent.mkdir(parents=True)
                da3_init.write_text("", encoding="utf-8")
                self.assertTrue(tools.depth_is_installed())

    def test_install_bg_pins_torch_constraints_before_timm_kornia(self):
        cmds: list[list[str]] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(settings, "ROOT", root), \
                 patch.object(setup_tools, "ensure_torch_cuda"), \
                 patch.object(setup_tools, "pin_numpy"), \
                 patch.object(setup_tools, "sh", side_effect=lambda cmd: cmds.append([str(c) for c in cmd])), \
                 patch("atelier.transfers.model_snapshot_download") as snap:
                setup_tools.install_bg()
                setup_tools.install_bg("standard")
        self.assertTrue(cmds)
        self.assertIn("-c", cmds[0])
        for pkg in ("timm", "kornia", "einops"):
            self.assertIn(pkg, cmds[0])
        self.assertEqual(snap.call_count, 2)
        self.assertEqual(snap.call_args_list[0].kwargs["repo_id"], "ZhengPeng7/BiRefNet_HR-matting")
        self.assertEqual(snap.call_args_list[1].kwargs["repo_id"], "ZhengPeng7/BiRefNet")

    def test_8k_birefnet_inference_sizing_fallback_and_bg_remove_with_mask(self):
        from PIL import Image
        from scripts.tools import run_rembg

        # 8192x5460 (3:2) sizing across variants & explicit HR resolutions.
        self.assertEqual(run_rembg.resolve_inference_size(8192, 5460, "hr-matting", "auto"), (2048, 2048))
        self.assertEqual(run_rembg.resolve_inference_size(8192, 5460, "dynamic-matting", "auto"), (2560, 1696))
        self.assertEqual(run_rembg.resolve_inference_size(8192, 5460, "hr-matting", "2560"), (2560, 1696))
        self.assertEqual(run_rembg.resolve_inference_size(8192, 5460, "hr-matting", "3072"), (3072, 2048))
        self.assertEqual(run_rembg.resolve_inference_size(8192, 5460, "standard", "auto"), (1024, 1024))

        # OOM step-down preserves aspect ratio and ends at 1024x1024.
        chain = run_rembg._oom_fallback_sizes((3072, 2048), 8192, 5460)
        self.assertEqual(chain[0], (3072, 2048))
        self.assertEqual(chain[-1], (1024, 1024))
        for w, h in chain:
            self.assertEqual(w % 32, 0)
            self.assertEqual(h % 32, 0)

        # End-to-end tools.bg_remove_with_mask passes HR flags and moves both PNGs without re-encoding.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "photo_8k.png"
            Image.new("RGB", (64, 48), (120, 40, 200)).save(src)
            hr_dir = root / "tools_repo" / "bg" / "model_hr_matting"
            hr_dir.mkdir(parents=True)
            (hr_dir / "model.safetensors").write_bytes(b"stub")
            captured: list[list[str]] = []

            def fake_run(cmd, log, err_msg, gpu_index=None, **kwargs):
                captured.append(cmd)
                out_dir = Path(cmd[cmd.index("--output-dir") + 1])
                Image.new("RGBA", (64, 48), (120, 40, 200, 255)).save(out_dir / "photo_8k_nobg.png")
                Image.new("L", (64, 48), 255).save(out_dir / "photo_8k_mask.png")

            with patch.object(settings, "ROOT", root), \
                 patch.object(settings, "TMP_DIR", root / "tmp"), \
                 patch.object(settings, "OUTPUT_DIR", root / "outputs"), \
                 patch.object(tools, "TOOLS_DIR", root / "tools_repo"), \
                 patch.object(tools, "BG_MODEL_DIR", root / "tools_repo" / "bg" / "model"), \
                 patch.object(tools, "_run_tool", side_effect=fake_run):
                self.assertTrue(tools.bg_is_installed("hr-matting"))
                self.assertFalse(tools.bg_is_installed("standard"))
                self.assertEqual(tools.bg_preferred_variant(), "hr-matting")
                cutout, mask = tools.bg_remove_with_mask(
                    src, variant="hr-matting", resolution="3072",
                    edge_refine=True, decontaminate=True, save_mask=True,
                )
            self.assertTrue(cutout.is_file())
            self.assertIsNotNone(mask)
            self.assertTrue(mask.is_file())
            self.assertIn("--variant", captured[0])
            self.assertIn("hr-matting", captured[0])
            self.assertIn("3072", captured[0])
            self.assertIn("--edge-refine", captured[0])
            self.assertIn("--decontaminate", captured[0])
            self.assertIn("--save-mask", captured[0])

    def test_guided_refine_and_decontaminate_math_on_cpu(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in this test env")
        from scripts.tools import run_rembg

        # Synthetic split: red subject on left (x < 32), bright green background on right (x >= 32)
        # with a slightly blurry alpha boundary and green bleed on the border pixel.
        h, w = 64, 64
        rgb = torch.zeros((1, 3, h, w), dtype=torch.float32)
        rgb[:, 0, :, :32] = 0.9   # red foreground
        rgb[:, 1, :, 32:] = 0.9   # green background
        rgb[:, 0, :, 31] = 0.45   # mixed border pixel
        rgb[:, 1, :, 31] = 0.45

        alpha = torch.zeros((1, 1, h, w), dtype=torch.float32)
        alpha[:, :, :, :31] = 1.0
        alpha[:, :, :, 31] = 0.5

        refined = run_rembg.refine_alpha_guided(rgb, alpha, device="cpu")
        self.assertEqual(refined.shape, alpha.shape)
        # Solid foreground interior & solid background exterior stay completely pure.
        self.assertGreater(float(refined[0, 0, 32, 8]), 0.999)
        self.assertLess(float(refined[0, 0, 32, 56]), 0.001)

        decont = run_rembg.decontaminate_foreground(rgb, alpha, device="cpu")
        self.assertEqual(decont.shape, rgb.shape)
        # Opaque interior pixel stays bit-exact; semi-transparent edge strips green bleed.
        self.assertAlmostEqual(float(decont[0, 0, 32, 8]), 0.9, places=5)
        self.assertLess(float(decont[0, 1, 32, 31]), 0.45)
        self.assertGreater(float(decont[0, 0, 32, 31]), 0.45)


if __name__ == "__main__":
    unittest.main()
