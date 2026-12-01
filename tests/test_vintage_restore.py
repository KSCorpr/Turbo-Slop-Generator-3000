"""Verify Tools & 3D → Vintage restore (Fibo 2.0 Edit Turbo), border crop, 1 MP cap, and removed Images tabs."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gradio as gr
import numpy as np
from PIL import Image

from atelier import registry, settings
from atelier.engine import comfy_backend, sdcpp, vintage_restore
from atelier.ui import vintage_restore_tab


class VintageRestoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("MODELS_DIR", "BIN_DIR", "OUTPUT_DIR", "TMP_DIR", "USERDATA_DIR", "LORA_DIR"):
            d = self.root / name
            d.mkdir(parents=True, exist_ok=True)
            patcher = patch.object(settings, name, d)
            patcher.start()
            self.addCleanup(patcher.stop)
        p_file = patch.object(settings, "PREFS_FILE", settings.USERDATA_DIR / "preferences.json")
        p_file.start()
        self.addCleanup(p_file.stop)
        settings.save_prefs({"system_mode": "manual", "auto_optimize": False, "generation_backend": "sdcpp"})
        (settings.BIN_DIR / "engine-manifest.json").write_text('{"tag":"master-985-2e2ba3f"}', encoding="utf-8")

    def test_fibo_is_removed_from_images_and_present_as_vintage_restore_in_tools(self):
        import app

        demo = app.build_app()
        self.addCleanup(demo.close)

        create_tab = next(b for b in demo.blocks.values() if isinstance(b, gr.Tab) and b.id == "create")
        model_nav = next(c for c in create_tab.children if isinstance(c, gr.Tabs) and c.elem_id == "model-nav")
        image_tab_ids = [t.id for t in model_nav.children if isinstance(t, gr.Tab)]
        self.assertNotIn("fibo2-dev", image_tab_ids)
        self.assertNotIn("fibo2-edit-turbo", image_tab_ids)

        tools_tab = next(b for b in demo.blocks.values() if isinstance(b, gr.Tab) and b.id == "tools")
        tool_nav = next(c for c in tools_tab.children if isinstance(c, gr.Tabs) and c.elem_id == "tool-nav")
        tool_tab_ids = [t.id for t in tool_nav.children if isinstance(t, gr.Tab)]
        self.assertIn("vintage-restore", tool_tab_ids)
        self.assertIn("pbr", tool_tab_ids)
        for retired_id in ("outpaint", "image-splats", "splat-capture", "vosr", "vsr2", "steppe"):
            self.assertNotIn(retired_id, tool_tab_ids)

        vr_tab = next(t for t in tool_nav.children if isinstance(t, gr.Tab) and t.id == "vintage-restore")
        self.assertIn("Vintage restore", vr_tab.label)
        acc = [
            b for b in demo.blocks.values()
            if isinstance(b, gr.Accordion) and b.parent is vr_tab
        ]
        self.assertEqual(acc, [])

    def test_detect_scanner_borders_and_1mp_optimal_x16_resize(self):
        # Create a 2400x1800 vintage photo framed by 120px white margins on top/left/right.
        arr = np.full((1800, 2400, 3), 248, dtype=np.uint8)
        arr[120:1680, 120:2280] = (90, 75, 60)
        # Add detail variance inside the photograph so borders are distinct.
        rng = np.random.default_rng(7)
        arr[120:1680, 120:2280] = rng.integers(30, 200, size=(1560, 2160, 3), dtype=np.uint8)
        img = Image.fromarray(arr)

        prepared, info = vintage_restore.prepare_image(
            img, auto_crop_borders=True, resize_mode="optimal_1mp"
        )
        self.assertTrue(info["cropped"])
        self.assertLess(info["cropped_size"][0], 2400)
        self.assertLess(info["cropped_size"][1], 1800)
        tw, th = info["target_size"]
        self.assertEqual(prepared.size, (tw, th))
        self.assertEqual((tw % 16, th % 16), (0, 0))
        self.assertLessEqual(tw * th, 1_300_000)

    def test_hitchcock_preset_passes_cfg_13_negative_and_ref_to_sdcpp(self):
        model = registry.get_base_model("fibo2-edit-turbo", {})
        for comp in model.components:
            p = settings.model_repo_dir(comp.repo) / comp.requested()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"weights")

        photo = Image.new("RGB", (900, 700), (110, 110, 110))
        with patch.object(settings, "find_sd_cli", return_value=self.root / "sd-cli"), \
             patch.object(sdcpp, "supported_options", return_value=frozenset({"--llm_vision"})), \
             patch.object(sdcpp, "unique_output", return_value=self.root / "outputs" / "restored.png"), \
             patch.object(sdcpp, "run") as run, \
             patch.object(sdcpp, "collect_outputs", return_value=[self.root / "outputs" / "restored.png"]):
            outputs, seed_used, info = vintage_restore.restore(
                photo,
                preset_key="hitchcock_technicolor",
                seed=4242,
                auto_crop_borders=False,
                resize_mode="optimal_1mp",
            )
        self.assertEqual(seed_used, 4242)
        self.assertEqual(len(outputs), 1)
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--steps") + 1], "8")
        self.assertEqual(cmd[cmd.index("--cfg-scale") + 1], "1.3")
        self.assertEqual(cmd[cmd.index("--sampling-method") + 1], "euler")
        self.assertIn("-n", cmd)
        self.assertIn("hallucinated details", cmd[cmd.index("-n") + 1])
        self.assertIn("Technicolor 4K", cmd[cmd.index("-p") + 1])
        self.assertIn("-r", cmd)
        self.assertEqual(info["target_size"], (896, 704))

    def test_vintage_preset_change_updates_all_ui_controls(self):
        with gr.Blocks() as demo:
            vintage_restore_tab.build_vintage_restore_tab()
        self.addCleanup(demo.close)
        on_preset = next(f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == "on_preset_change")
        res = on_preset("natural_people")
        self.assertEqual(res[2]["value"], 4)
        self.assertEqual(res[3]["value"], 1.0)
        self.assertEqual(res[4]["value"], "lcm")
        self.assertEqual(res[5]["value"], "sgm_uniform")
        self.assertTrue(res[6]["value"])

        # Extending black borders must keep auto-crop disabled by default.
        ext = on_preset("extend_borders")
        self.assertFalse(ext[6]["value"])

    def test_comfyui_backend_receives_fibo2_negative_prompt_for_technicolor(self):
        model = registry.get_base_model("fibo2-edit-turbo", {})
        for comp in model.components:
            p = settings.model_repo_dir(comp.repo) / comp.requested()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"weights")
        settings.save_prefs({"generation_backend": "comfyui", "comfyui_url": "http://127.0.0.1:8188"})

        photo = Image.new("RGB", (800, 600), (100, 100, 100))
        with patch.object(comfy_backend, "generate", return_value=[self.root / "outputs" / "c.png"]) as comfy_gen:
            out, _, _ = vintage_restore.restore(
                photo, preset_key="hitchcock_technicolor", seed=11, auto_crop_borders=False
            )
        self.assertEqual(len(out), 1)
        kw = comfy_gen.call_args.kwargs
        self.assertEqual(kw["model"].id, "fibo2-edit-turbo")
        self.assertEqual(kw["cfg_scale"], 1.3)
        self.assertIn("hallucinated details", kw["negative"])
        self.assertEqual(len(kw["ref_images"]), 1)


if __name__ == "__main__":
    unittest.main()
