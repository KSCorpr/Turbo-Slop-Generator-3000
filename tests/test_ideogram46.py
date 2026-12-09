"""Verify Ideogram 4.6 Dev catalog entry, build 1217 guard, txt2img/editing commands, and StrataRing ComfyUI wiring."""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from atelier import addons, registry, sampling, settings
from atelier.engine import comfy_backend, generate, sdcpp


class Ideogram46AndStrataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        for key in ("MODELS_DIR", "USERDATA_DIR", "TMP_DIR", "BIN_DIR", "CUSTOM_DIR", "LORA_DIR", "OUTPUT_DIR"):
            path = self.root / key
            path.mkdir()
            self.stack.enter_context(patch.object(settings, key, path))
        self.stack.enter_context(patch.object(settings, "PREFS_FILE", settings.USERDATA_DIR / "prefs.json"))
        settings.save_prefs({"system_mode": "manual", "auto_optimize": False})
        self.cli = settings.BIN_DIR / "sd-cli"
        self.cli.touch()
        self.manifest = settings.BIN_DIR / "engine-manifest.json"
        self.manifest.write_text('{"tag":"master-1217-e3a0da8"}', encoding="utf-8")

    def _populate_weights(self, model: registry.BaseModel) -> None:
        for comp in model.components:
            path = settings.model_repo_dir(comp.repo) / comp.requested().replace("*", "fixture")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture")

    def test_ideogram_46_catalog_shared_components_and_sampling(self):
        model = registry.get_base_model("ideogram-4.6-dev", {})
        self.assertIsNotNone(model)
        self.assertEqual(model.family, "ideogram4_6")
        self.assertEqual(model.defaults["min_engine_build"], 1217)
        self.assertEqual(model.defaults["steps"], 12)
        self.assertEqual(model.defaults["cfg_scale"], 1.0)
        self.assertEqual(model.defaults["edit"], "full")
        by_role = {c.role: c for c in model.components}
        self.assertEqual(by_role["diffusion"].repo, "leejet/Ideogram-4.6-dev-GGUF")
        self.assertEqual(by_role["diffusion"].requested(), "ideogram_4.6-Q4_K_M.gguf")
        self.assertIn("ideogram_4.6-Q8_0.gguf", by_role["diffusion"].selectable)
        self.assertEqual(by_role["text_encoder"].repo, "Qwen/Qwen3-VL-8B-Instruct-GGUF")
        self.assertEqual(by_role["vae"].repo, "Comfy-Org/flux2-klein-9B")
        self.assertEqual(sampling.level("sampler", "euler", "ideogram4_6"), sampling.BEST)
        self.assertEqual(sampling.level("schedule", "logit_normal", "ideogram4_6"), sampling.BEST)
        self.assertIn("1217+", sampling.rationale("ideogram4_6"))

    def test_ideogram_46_build_guard_and_reference_editing_command(self):
        model = registry.get_base_model("ideogram-4.6-dev", {})
        self._populate_weights(model)
        ref1 = self.root / "ref1.png"
        ref2 = self.root / "ref2.png"
        Image.new("RGB", (64, 64), (10, 20, 30)).save(ref1)
        Image.new("RGB", (64, 64), (40, 50, 60)).save(ref2)
        out = settings.OUTPUT_DIR / "ideogram.png"
        Image.new("RGB", (64, 64)).save(out)

        # Older engine (< 1217) must fail cleanly before running sd-cli.
        self.manifest.write_text('{"tag":"master-1213-4e1f8e1"}', encoding="utf-8")
        with patch.object(settings, "find_sd_cli", return_value=self.cli), \
             patch.object(sdcpp, "supported_options", return_value={"--ref-image", "--offload-to-cpu"}):
            with self.assertRaisesRegex(sdcpp.EngineError, "1217"):
                generate.generate("ideogram-4.6-dev", "A poster", "", 12, 1.0, 1024, 1024, 42, 1,
                                  prefs_override={"auto_optimize": False}, save_prompt=False)

        # Build 1217+ runs cleanly with multi-reference editing flags.
        self.manifest.write_text('{"tag":"master-1217-e3a0da8"}', encoding="utf-8")
        with patch.object(settings, "find_sd_cli", return_value=self.cli), \
             patch.object(generate, "_resolved_flags", return_value=({"offload_to_cpu": True}, 0)), \
             patch.object(sdcpp, "supported_options", return_value={"--ref-image", "--offload-to-cpu"}), \
             patch.object(sdcpp, "run") as run_mock, \
             patch.object(sdcpp, "collect_outputs", return_value=[out]):
            generate.generate(
                "ideogram-4.6-dev",
                "Change the hat to deep green",
                "",
                12,
                1.0,
                1024,
                1024,
                42,
                1,
                ref_image=[ref1, ref2],
                prefs_override={"auto_optimize": False},
                save_prompt=False,
            )
        cmd = run_mock.call_args.args[0]
        self.assertIn("--diffusion-model", cmd)
        self.assertIn("--llm", cmd)
        self.assertIn("--vae", cmd)
        self.assertEqual(cmd.count("-r"), 2)
        self.assertEqual(cmd[cmd.index("--steps") + 1], "12")
        self.assertEqual(float(cmd[cmd.index("--cfg-scale") + 1]), 1.0)

    def test_comfyui_strata_ring_splices_for_safetensors_and_skips_gguf(self):
        self.assertTrue(len(addons.COMFYUI_STRATARING_COMMIT) == 40)
        krea = registry.get_base_model("krea2-realism", {})
        graph_sft = comfy_backend.build_workflow(
            model=krea,
            diffusion_name="Krea2Realism_V1_INT8_ConvRot.safetensors",
            diffusion_is_gguf=False,
            encoder_name="Qwen3VL-4B-Instruct-Q4_K_M.gguf",
            encoder_is_gguf=True,
            vae_name="wan_2.1_vae.safetensors",
            loras=[],
            prompt="portrait",
            negative="",
            width=1024,
            height=1024,
            steps=6,
            cfg_scale=1.0,
            sampler="euler",
            schedule="simple",
            seed=42,
            batch_count=1,
            uploaded_refs=[],
            uploaded_init=None,
            strength=0.75,
            use_strata_ring=True,
        )
        strata_nodes = [(nid, node) for nid, node in graph_sft.items() if node["class_type"] == "StrataRingOffload"]
        self.assertEqual(len(strata_nodes), 1)
        strata_id, strata_node = strata_nodes[0]
        self.assertEqual(strata_node["inputs"]["vram_cache_mode"], "auto_hybrid")
        sampler_node = next(n for n in graph_sft.values() if n["class_type"] == "KSampler")
        self.assertEqual(sampler_node["inputs"]["model"], [strata_id, 0])

        # GGUF models must skip StrataRingOffload automatically.
        graph_gguf = comfy_backend.build_workflow(
            model=krea,
            diffusion_name="model-Q4_K_M.gguf",
            diffusion_is_gguf=True,
            encoder_name="Qwen3VL-4B-Instruct-Q4_K_M.gguf",
            encoder_is_gguf=True,
            vae_name="wan_2.1_vae.safetensors",
            loras=[],
            prompt="portrait",
            negative="",
            width=1024,
            height=1024,
            steps=6,
            cfg_scale=1.0,
            sampler="euler",
            schedule="simple",
            seed=42,
            batch_count=1,
            uploaded_refs=[],
            uploaded_init=None,
            strength=0.75,
            use_strata_ring=True,
        )
        self.assertFalse(any(n["class_type"] == "StrataRingOffload" for n in graph_gguf.values()))


if __name__ == "__main__":
    unittest.main()
