"""Reproduce the two Windows GPU topologies without a driver or model downloads."""
import json
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from atelier import benchmark, diagnostics, hardware, registry, sage_attention, settings, system_profile
from atelier.engine import generate, h3_video, sdcpp, tools

GTX = hardware.Gpu(0, "GTX 1080 Ti", 11, "pascal", False, "6.1", uuid="GPU-pascal")
HOME = hardware.Gpu(1, "RTX 3060", 12, "ampere", True, "8.6", uuid="GPU-ampere")
OFFICE = hardware.Gpu(0, "RTX 2080 Ti", 11, "turing", True, "7.5", uuid="GPU-turing")
HELP = ("--auto-fit on|off --backend --params-backend --model-args --max-vram "
        "--disable-prefetch --attn-type --flash-attn --sage-attn --vae-tiling "
        "--offload-to-cpu --hires --hires-width --hires-height")


class RTXTests(unittest.TestCase):
    def mock(self, obj, name, **kwargs):
        p = patch.object(obj, name, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cli = self.root / "sd-cli"
        self.cli.touch()
        self.cards = self.mock(hardware, "detect_gpus", return_value=(GTX, HOME))
        self.mock(hardware, "detect_ram_gb", return_value=64)
        self.free = self.mock(hardware, "free_vram_gb", return_value=10.5)
        self.prefs = {**settings.DEFAULT_PREFS, "system_mode": "auto", "gpu_index": 0}
        self.mock(settings, "load_prefs", return_value=self.prefs)
        self.mock(settings, "find_sd_cli", return_value=self.cli)
        self.mock(sdcpp, "binary_help", return_value=HELP)
        self.mock(sage_attention, "_is_non_cuda_manifest", return_value=False)

    def test_device_order_and_real_child_process(self):
        for main, spare in ((HOME, GTX), (replace(HOME, index=0), replace(GTX, index=1))):
            self.cards.return_value = (spare, main)
            self.assertEqual(settings.generation_gpu_index(self.prefs), main.index)
            self.assertEqual(tools._gen_gpu_index(), main.index)
            self.assertEqual(settings.child_env(main.index)["CUDA_VISIBLE_DEVICES"], main.uuid)
            split_order = ",".join(g.uuid for g in sorted((main, spare), key=lambda g: g.index))
            self.assertEqual(sdcpp.child_env_for(main.index, True)["CUDA_VISIBLE_DEVICES"], split_order)
            with patch.dict(os.environ, CUDA_DEVICE_ORDER="FASTEST_FIRST", CUDA_VISIBLE_DEVICES="0"):
                sdcpp.run([sys.executable, "-c",
                           "import os; assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-ampere'; "
                           "assert os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID'"], gpu_index=main.index)
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0")
            self.assertNotIn(main.uuid, json.dumps(diagnostics.system_report()))

    def test_portable_preferences_and_manual_override(self):
        self.prefs.update(auto_gpu_index=0, text_gpu_index=1)
        self.assertEqual(tools._gen_gpu_index(), GTX.index)
        self.cards.return_value = (OFFICE,)
        self.prefs.update(auto_gpu_index=1)
        self.assertEqual(tools._gen_gpu_index(), 0)
        self.assertEqual(tools._text_gpu_index(), 0)
        self.cards.return_value = (replace(OFFICE, uuid=""),)
        self.assertEqual(sdcpp.child_env_for(0, False)["CUDA_VISIBLE_DEVICES"], "0")

    def test_video_memory_plan_and_attention_on_each_card(self):
        for cards, main in (((GTX, HOME), HOME), ((OFFICE,), OFFICE)):
            self.cards.return_value = cards
            plan = h3_video.memory_plan(self.cli, self.prefs)
            self.assertEqual((plan["gpu_index"], plan["chunk_gib"]), (main.index, .5))
            self.assertTrue(sage_attention.int8_availability(self.cli, main.index)[0])
            self.assertEqual(sage_attention.sol_available(self.cli, main), main == HOME)
            self.assertEqual(h3_video.memory_plan(self.cli, self.prefs, frames=97)["chunk_gib"], .25)
            hd = h3_video.memory_plan(self.cli, self.prefs, width=1216, height=672)
            self.assertEqual((hd["chunk_gib"], hd["max_vram"]), (.25, "-1.5"))
        self.free.return_value = 7.8
        self.assertEqual(h3_video.memory_plan(self.cli, self.prefs)["chunk_gib"], .25)
        self.prefs.update(system_mode="manual", max_vram="8")
        p = h3_video.memory_plan(self.cli, self.prefs, attn_chunk_budget=1)
        self.assertEqual((p["chunk_gib"], p["max_vram"]), (1, "8"))

    def test_video_retry_for_cli_and_dgl(self):
        plan = h3_video.memory_plan(self.cli, self.prefs)
        for dgl in (True, False):
            with patch.object(sdcpp, "run", side_effect=[sdcpp.VramError(), None]) as run:
                h3_video._run_video(self.cli, plan, lambda p: [p["max_vram"], *p["model_args"]],
                                    None, dgl=dgl)
                self.assertEqual(run.call_count, 2)
                for call in run.call_args_list:
                    self.assertFalse(call.kwargs["all_gpus"])
                    self.assertEqual(call.kwargs["gpu_index"], HOME.index)
                self.assertEqual(run.call_args.args[0],
                                 ["-3", "minimax_h3_attn_chunk_budget=0.125", "--disable-prefetch"])
        with patch.object(sdcpp, "run", side_effect=sdcpp.EngineError("cancel")) as run:
            with self.assertRaises(sdcpp.EngineError):
                h3_video._run_video(self.cli, plan, lambda p: [], None)
            run.assert_called_once()

    def test_benchmark_pascal_opt_in_and_stale_settings(self):
        self.prefs.update(quant="Q3_K_S", enc_quant="Q8_0", encoder_gpu_index=0)
        modes = benchmark._measurement_modes(self.prefs, False)
        self.assertEqual([m.key for m in modes], ["automatic", "single-staged", "single-autofit"])
        self.assertEqual(modes[1].prefs_patch["gpu_index"], HOME.index)
        self.assertIsNone(modes[1].prefs_patch["enc_quant"])
        self.assertEqual(len(benchmark._measurement_modes(self.prefs, True)), 5)
        self.assertEqual(self.prefs["quant"], "Q3_K_S")

    def test_feedback_and_measurement_noise(self):
        cases = [dict(ok=True, seconds=x, spread_seconds=y)
                 for x, y in ((4, .2), (3, .1), (270, 200))]
        cases.extend([dict(ok=True, seconds=1, eligible=False), dict(ok=False)])
        self.assertIs(benchmark._winner(cases), cases[1])
        cases[0]["seconds"] = 3.1
        self.assertIs(benchmark._winner(cases), cases[0])
        self.assertIsNone(benchmark._winner(cases[-2:]))

    def test_manual_home_and_office_presets_are_also_measured(self):
        for key, cards in (("home", (GTX, HOME)), ("office", (OFFICE,))):
            self.cards.return_value = cards
            prefs = dict(hardware.preset_prefs(key), system_mode="manual")
            modes = benchmark._measurement_modes(prefs, False)
            self.assertEqual(modes[0].key, "single-hybrid")
            self.assertEqual(modes[0].prefs_patch["params_backend"], prefs["params_backend"])
            self.assertEqual(len(modes), 3)

    def test_benchmark_keeps_auto_and_verifies_output(self):
        with patch.object(benchmark, "_run_case", return_value=None) as run, \
             patch.object(benchmark, "_write_report", side_effect=lambda _, data: data):
            run.side_effect = lambda *a: dict(ok=True, seconds=1)
            report = benchmark.run_hardware_benchmark("krea2-turbo", size=1536)
            self.assertEqual(report["recommended_mode"], "automatic")
            self.assertTrue(all(c.args[1]["_benchmark_size"] == 1536 for c in run.call_args_list))
            path = self.root / "report.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            with patch.object(settings, "save_prefs") as save:
                benchmark.apply_recommendation(path)
            self.assertEqual(save.call_args.args[0]["system_mode"], "auto")
            self.assertNotIn("_benchmark", save.call_args.args[0])
            self.cards.return_value = (OFFICE,)
            with self.assertRaisesRegex(RuntimeError, "GPU selection"):
                benchmark.apply_recommendation(path)
        with patch.object(registry, "model_is_ready", return_value=True), \
             patch.object(benchmark, "_one_run", return_value=(1, [], {})):
            self.assertFalse(benchmark._run_case("krea2-turbo", self.prefs, "trial")["ok"])


class ImagePlanningTests(unittest.TestCase):
    def setUp(self):
        self.prefs = {**settings.DEFAULT_PREFS, "system_mode": "auto", "gpu_index": 0}
        self.model = registry.BaseModel("krea2-turbo", "Krea", "krea2", [], "", [], {"steps": 4}, 6, [])
        self.sizes = {"image": 5, "vae": .25, "enc": 1.5, "t5": 3, "adapter": 2.75}
        self.files = dict(diffusion=Path("image"), vae=Path("vae"), enc=Path("enc"), t5xxl=None,
                          tokenizer=None, model_path=None, llm_vision=None, clip_l=None, uncond=None)
        for p in (patch.object(settings, "load_prefs", return_value=self.prefs),
                  patch.object(hardware, "detect_gpus", return_value=(GTX, HOME)),
                  patch.object(hardware, "free_vram_gb", return_value=10),
                  patch.object(hardware, "detect_ram_gb", return_value=64),
                  patch.object(sdcpp, "binary_help", return_value=HELP),
                  patch.object(settings, "find_sd_cli", return_value=Path("sd-cli")),
                  patch.object(registry, "get_base_model", return_value=self.model),
                  patch.object(generate, "resolve_model_files", return_value=self.files),
                  patch.object(sdcpp, "collect_outputs", return_value=[]),
                  patch.object(sdcpp, "_require"),
                  patch.object(system_profile, "_size_gib", side_effect=lambda p: self.sizes.get(str(p)))):
            p.start()
            self.addCleanup(p.stop)

    def plan(self, **kw):
        return system_profile.plan_for_model(self.model, self.files, self.prefs, Path("sd-cli"), **kw)

    def render(self, **kw):
        return generate.generate(self.model.id, "test", "", 4, 1, 1024, 1024, 123, 1,
                                 save_prompt=False, **kw)

    def test_small_encoders_and_memory_bias(self):
        self.assertIn("te=cuda0", self.plan().params_backend)
        self.prefs["hardware_bias"] = "memory"
        self.assertIn("te=cpu", self.plan().params_backend)
        self.prefs["hardware_bias"] = "balanced"
        self.files.update(t5xxl=Path("t5"), clip_l=Path("enc"))
        self.assertEqual(self.plan().encoder_gib, 4.5)
        self.assertIn("te=cpu", self.plan().params_backend)

    def test_multiple_references_and_repeated_lora_weights(self):
        self.files.update(adapters=[Path("adapter")] * 2)
        self.assertEqual(self.plan().image_gib, 8)
        self.assertFalse(self.plan().auto_fit)
        self.assertTrue(self.plan(reference_count=2).auto_fit)

    def test_command_includes_hd_peak_and_lora_cost(self):
        with patch.object(generate, "_lora_file", return_value=Path("adapter")), \
             patch.object(sdcpp, "run") as run:
            self.render(hires=sdcpp.HiresParams(target_width=2048, target_height=2048),
                        loras=[("adapter", .7)])
        cmd = run.call_args.args[0]
        self.assertIn("--auto-fit", cmd)
        self.assertNotIn("--params-backend", cmd)
        self.assertEqual(run.call_args.kwargs["gpu_index"], 1)
        self.assertFalse(run.call_args.kwargs["all_gpus"])

    def test_single_gpu_autofit_with_int8_and_retry(self):
        self.sizes["image"] = 12
        self.prefs.update(int8_attention=True, encoder_gpu_index=0)
        with patch.object(sage_attention, "_is_non_cuda_manifest", return_value=False), \
             patch.object(sdcpp, "run", side_effect=[sdcpp.VramError(), None]) as run:
            self.render()
        for call, budget in zip(run.call_args_list, ("-1", "-3"), strict=True):
            cmd = call.args[0]
            self.assertIn("diffusion=int8", cmd)
            self.assertEqual(cmd[cmd.index("--max-vram") + 1], budget)
            self.assertFalse(call.kwargs["all_gpus"])
            self.assertEqual(call.kwargs["gpu_index"], 1)

    def test_resident_oom_moves_image_weights_to_ram_and_preserves_cap(self):
        with patch.object(sdcpp, "run", side_effect=[sdcpp.VramError(), None]) as run:
            self.render(max_vram="6")
        cmd = run.call_args.args[0]
        self.assertIn("--offload-to-cpu", cmd)
        self.assertNotIn("--params-backend", cmd)
        self.assertEqual(cmd[cmd.index("--max-vram") + 1], "6")
        self.assertEqual(sdcpp.retry_vram_arg("-4"), "-4")

    def test_benchmark_never_times_a_fallback_or_retries_unrelated_errors(self):
        for error, overrides in ((sdcpp.VramError(), benchmark._benchmark_prefs(
                self.prefs, {"system_mode": "auto"})), (sdcpp.EngineError(), None)):
            with patch.object(sdcpp, "run", side_effect=error) as run:
                with self.assertRaises(type(error)):
                    self.render(prefs_override=overrides)
                run.assert_called_once()
