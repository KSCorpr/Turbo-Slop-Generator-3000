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
        self.assertTrue(cmds)
        self.assertIn("-c", cmds[0])
        for pkg in ("timm", "kornia", "einops"):
            self.assertIn(pkg, cmds[0])
        snap.assert_called_once()
        self.assertEqual(snap.call_args.kwargs["repo_id"], "ZhengPeng7/BiRefNet")


if __name__ == "__main__":
    unittest.main()
