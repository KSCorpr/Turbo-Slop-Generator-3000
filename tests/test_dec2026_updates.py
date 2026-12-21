"""Tests for Dec 2026 updates: sd.cpp --max-ram and H3 Image LoRAs (Fidelity + pDMD 2-step)."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

from atelier import (
    h3_image_fidelity,
    h3_image_pdmd,
    model_catalog,
    registry,
    sampling,
    settings,
)
from atelier.engine import generate, h3_video as h3_video_engine, sdcpp
from atelier.ui import settings_tab


class MaxRamWiringTests(unittest.TestCase):
    def test_max_ram_arg_and_command_builders(self):
        self.assertEqual(sdcpp.max_ram_arg(""), "")
        self.assertEqual(sdcpp.max_ram_arg("0"), "")
        self.assertEqual(sdcpp.max_ram_arg("off"), "")
        self.assertEqual(sdcpp.max_ram_arg("unlimited"), "")
        self.assertEqual(sdcpp.max_ram_arg(" 32 "), "32")

        fake_cli = Path("/tmp/sd-cli")
        known_with_ram = frozenset({
            "--max-vram", "--max-ram", "--flash-attn", "--auto-fit",
            "--script", "--audio-vae", "--fps",
        })
        with patch.object(sdcpp, "supported_options", return_value=known_with_ram), \
             patch.object(sdcpp, "binary_help", return_value="--auto-fit on|off --max-ram <GiB>"):
            req = sdcpp.GenRequest(max_vram="-1", max_ram="48")
            mem = sdcpp.memory_args(fake_cli, req)
            self.assertIn("--max-ram", mem)
            self.assertEqual(mem[mem.index("--max-ram") + 1], "48")

            dgl_cmd = sdcpp.build_dgl_cmd(fake_cli, Path("/tmp/run.dgl"), max_vram="-1.2", max_ram="32")
            self.assertIn("--max-ram", dgl_cmd)
            self.assertEqual(dgl_cmd[dgl_cmd.index("--max-ram") + 1], "32")

        # Older sd-cli without --max-ram omits the flag gracefully
        with patch.object(sdcpp, "supported_options", return_value=frozenset({"--max-vram", "--script"})), \
             patch.object(sdcpp, "binary_help", return_value=""):
            mem_old = sdcpp.memory_args(fake_cli, sdcpp.GenRequest(max_ram="48"))
            self.assertNotIn("--max-ram", mem_old)
            dgl_old = sdcpp.build_dgl_cmd(fake_cli, Path("/tmp/run.dgl"), max_ram="32")
            self.assertNotIn("--max-ram", dgl_old)

    def test_settings_default_and_ui_expose_max_ram(self):
        self.assertIn("max_ram", settings.DEFAULT_PREFS)
        self.assertEqual(settings.DEFAULT_PREFS["max_ram"], "")
        with gr.Blocks() as demo:
            settings_tab.build_settings_tab()
        by_id = {getattr(b, "elem_id", None): b for b in demo.blocks.values()}
        self.assertIn("settings-max-ram", by_id)

    def test_h3_video_plan_memory_reads_max_ram_pref(self):
        fake_cli = Path("/tmp/sd-cli")
        with patch.object(sdcpp, "supported_options", return_value=frozenset({"--max-vram", "--max-ram", "--stream-layers"})):
            plan = h3_video_engine.memory_plan(fake_cli, {"max_ram": "48", "gpu_index": None})
        self.assertEqual(plan["max_ram"], "48")


class H3ImageLorasTests(unittest.TestCase):
    def test_catalog_and_presets_register_fidelity_and_pdmd_2step(self):
        fid_pkg = model_catalog.get("h3-image:fidelity")
        pdmd_pkg = model_catalog.get("h3-image:pdmd-2step")
        self.assertIsNotNone(fid_pkg)
        self.assertIsNotNone(pdmd_pkg)
        self.assertEqual(fid_pkg.category, "Image generation")
        self.assertEqual(pdmd_pkg.category, "Image generation")

        m = registry.get_base_model("minimax-h3-image", {})
        self.assertIsNotNone(m)
        fid_preset = next(p for p in m.presets if p.get("h3_image_fidelity"))
        pdmd_preset = next(p for p in m.presets if p.get("h3_image_pdmd"))
        self.assertEqual((fid_preset["sampler"], fid_preset["steps"]), ("lcm", 6))
        self.assertEqual((pdmd_preset["sampler"], pdmd_preset["scheduler"], pdmd_preset["steps"], pdmd_preset["flow_shift"]),
                         ("euler", "simple", 2, 12.0))
        self.assertIn("Reference Fidelity", sampling.preset_description(fid_preset))
        self.assertIn("pDMD", sampling.preset_description(pdmd_preset))

    def test_generate_applies_h3_image_fidelity_and_pdmd_loras_at_runtime(self):
        m = registry.get_base_model("minimax-h3-image", {})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lora_dir = root / "loras"
            fake_cli = root / "sd-cli"
            fake_cli.write_text("stub", encoding="utf-8")

            # Create dummy base component files
            comp_paths = {}
            for c in m.components:
                p = root / "models" / c.role / "weight.safetensors"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"stub")
                comp_paths[c.role] = p

            with patch.object(settings, "LORA_DIR", lora_dir), \
                 patch.object(settings, "find_sd_cli", return_value=fake_cli), \
                 patch.object(generate, "_check_engine_build", return_value=None), \
                 patch.object(generate, "_check_tokenizer_engine", return_value=None), \
                 patch.object(generate, "resolve_model_files", return_value={
                     "model_path": None,
                     "diffusion": comp_paths["diffusion"],
                     "vae": comp_paths["vae"],
                     "enc": comp_paths["text_encoder"],
                     "tokenizer": None,
                     "llm_vision": None,
                     "t5xxl": None,
                     "clip_l": None,
                     "uncond": None,
                 }), \
                 patch.object(sdcpp, "supported_options", return_value=frozenset({
                     "--lora-apply-mode", "--sigmas", "--max-vram", "--max-ram",
                     "--flash-attn", "--model-args", "--offload-to-cpu", "--vae-tiling",
                 })), \
                 patch.object(sdcpp, "binary_help", return_value="--auto-fit on|off --sigmas minimax-h3-image --max-ram <GiB>"), \
                 patch.object(sdcpp, "unique_output", return_value=root / "out.png"), \
                 patch.object(sdcpp, "run") as run_mock, \
                 patch.object(sdcpp, "collect_outputs", return_value=[]):
                # 1) Reference Fidelity LoRA
                with patch.object(h3_image_fidelity, "ready", return_value=True):
                    generate.generate(
                        "minimax-h3-image", "keep jacket, move to beach", "",
                        6, 1.0, 2048, 2048, 42, 1,
                        sampler="lcm", schedule="auto",
                        h3_image_fidelity=True,
                        prefs_override={"system_mode": "manual", "auto_optimize": False, "max_ram": "48"},
                        save_prompt=False,
                    )
                cmd_fid = run_mock.call_args.args[0]
                self.assertEqual(cmd_fid[cmd_fid.index("--lora-apply-mode") + 1], "at_runtime")
                self.assertIn("--sigmas", cmd_fid)
                self.assertEqual(cmd_fid[cmd_fid.index("--sigmas") + 1], "minimax-h3-image")
                self.assertIn(f"<lora:{h3_image_fidelity.LORA_NAME}:1>", cmd_fid[cmd_fid.index("-p") + 1])
                self.assertEqual(cmd_fid[cmd_fid.index("--max-ram") + 1], "48")

                # 2) pDMD 2-step LoRA
                with patch.object(h3_image_pdmd, "ready", return_value=True):
                    generate.generate(
                        "minimax-h3-image", "cinematic mountain lake", "",
                        2, 1.0, 2048, 2048, 42, 1,
                        sampler="euler", schedule="simple", flow_shift=0.0,
                        h3_image_pdmd=True,
                        prefs_override={"system_mode": "manual", "auto_optimize": False},
                        save_prompt=False,
                    )
                cmd_pdmd = run_mock.call_args.args[0]
                self.assertEqual(cmd_pdmd[cmd_pdmd.index("--lora-apply-mode") + 1], "at_runtime")
                self.assertNotIn("--sigmas", cmd_pdmd)
                self.assertEqual(cmd_pdmd[cmd_pdmd.index("--scheduler") + 1], "simple")
                self.assertEqual(cmd_pdmd[cmd_pdmd.index("--flow-shift") + 1], "12.0")
                self.assertIn(f"<lora:{h3_image_pdmd.LORA_NAME}:1>", cmd_pdmd[cmd_pdmd.index("-p") + 1])


if __name__ == "__main__":
    unittest.main()
