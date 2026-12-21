"""Verify the optional ComfyUI generation backend, Settings toggle, and API workflows."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gradio as gr
import yaml
from PIL import Image

from atelier import addons, inventory, model_catalog, registry, settings
from atelier.engine import comfy_backend, generate, sdcpp
from atelier.ui import settings_tab


def _png_bytes(width: int, height: int, color=(80, 120, 160)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, *, json_data=None, content: bytes = b"", status_code: int = 200):
        self._json = json_data
        self.content = content
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self.text = json.dumps(json_data) if json_data is not None else ""

    def json(self):
        return self._json

    def raise_for_status(self):
        if not self.ok:
            raise RuntimeError(f"HTTP {self.status_code}")


class ComfyBackendTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temp)
        for name in ("MODELS_DIR", "BIN_DIR", "OUTPUT_DIR", "TMP_DIR", "USERDATA_DIR", "CUSTOM_DIR", "LORA_DIR"):
            path = self.root / name
            path.mkdir()
            self.enterContext(patch.object(settings, name, path))
        self.tools_repo = self.root / "tools_repo"
        self.tools_repo.mkdir()
        self.enterContext(patch.object(addons, "root", side_effect=lambda n: self.tools_repo / n))
        self.enterContext(patch.object(settings, "PREFS_FILE", settings.USERDATA_DIR / "prefs.json"))
        settings.save_prefs({"generation_backend": "sdcpp", "comfyui_url": comfy_backend.DEFAULT_URL})
        self.addCleanup(comfy_backend.stop_managed)

    def _install_model(self, model_id: str) -> tuple[registry.BaseModel, dict[str, Path]]:
        model = registry.get_base_model(model_id, {})
        files: dict[str, Path] = {}
        for comp in model.components:
            path = settings.model_repo_dir(comp.repo) / comp.requested()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"weights")
            files[comp.role] = path
        return model, files

    def _fake_managed_install(self) -> Path:
        root = addons.root("comfyui-backend")
        py = addons.python("comfyui-backend")
        py.parent.mkdir(parents=True, exist_ok=True)
        py.write_text("", encoding="utf-8")
        (root / "source" / "custom_nodes" / "ComfyUI-GGUF").mkdir(parents=True, exist_ok=True)
        (root / "source" / "main.py").write_text("# comfyui\n", encoding="utf-8")
        (root / "installed.json").write_text(json.dumps({"commit": addons.COMFYUI_BACKEND_COMMIT}), encoding="utf-8")
        return root

    def test_settings_tab_exposes_backend_toggle_install_buttons_and_auto_stop(self):
        self._install_model("minimax-h3-image")
        with gr.Blocks() as demo:
            settings_tab.build_settings_tab()
        self.addCleanup(demo.close)

        by_id = {getattr(b, "elem_id", None): b for b in demo.blocks.values()}
        self.assertEqual(by_id["generation-backend"].value, "sdcpp")
        self.assertEqual(by_id["comfyui-url"].value, "http://127.0.0.1:8188")
        for eid in ("comfyui-install", "comfyui-start", "comfyui-stop", "comfyui-test", "comfyui-log"):
            self.assertIn(eid, by_id)

        on_change = next(f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == "on_backend_change")
        grp_upd, note, status_upd = on_change("comfyui", "127.0.0.1:8188/")
        self.assertTrue(grp_upd["visible"])
        self.assertIn("extra-model-paths-config", note)
        self.assertIn("ComfyUI", status_upd["value"])

        prefs = settings.load_prefs()
        self.assertEqual(prefs["generation_backend"], "comfyui")
        self.assertEqual(prefs["comfyui_url"], "http://127.0.0.1:8188")

        yaml_path = comfy_backend.extra_model_paths_file()
        self.assertTrue(yaml_path.is_file())
        parsed = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        section = parsed["turbo_slop_generator"]
        self.assertIn("Comfy-Org__MiniMax-H3-Image", section["diffusion_models"])
        self.assertIn(str(settings.LORA_DIR.resolve()), section["loras"])

        with patch.object(comfy_backend, "stop_managed", return_value="stopped") as stop_mock:
            grp_off, _, status_off = on_change("sdcpp", "http://127.0.0.1:8188")
        self.assertFalse(grp_off["visible"])
        self.assertIn("sd.cpp", status_off["value"])
        stop_mock.assert_called_once()

    def test_resolve_comfy_weight_matches_suffix_windows_slashes_and_basename(self):
        extra = comfy_backend.extra_model_paths_file()
        local = settings.MODELS_DIR / "Comfy-Org__MiniMax-H3-Image" / "diffusion_models" / "minimax_h3_image_pruned_w4a8.safetensors"
        avail = [
            "other\\minimax_h3_image_pruned_w4a8.safetensors",
            "Comfy-Org__MiniMax-H3-Image\\diffusion_models\\minimax_h3_image_pruned_w4a8.safetensors",
        ]
        self.assertEqual(
            comfy_backend.resolve_comfy_weight(local, avail, kind="diffusion model", extra_paths=extra),
            avail[1],
        )
        self.assertEqual(
            comfy_backend.resolve_comfy_weight(local, ["minimax_h3_image_pruned_w4a8.safetensors"],
                                               kind="diffusion model", extra_paths=extra),
            "minimax_h3_image_pruned_w4a8.safetensors",
        )
        with self.assertRaisesRegex(sdcpp.EngineError, "extra-model-paths-config"):
            comfy_backend.resolve_comfy_weight(local, ["unrelated.safetensors"],
                                               kind="diffusion model", extra_paths=extra)

    def test_build_workflow_covers_all_model_families_and_gguf_loaders(self):
        # 1) MiniMax H3 Image with reference + batch + LCM
        h3 = registry.get_base_model("minimax-h3-image", {})
        wf = comfy_backend.build_workflow(
            model=h3, diffusion_name="minimax_h3_image_pruned_w4a8.safetensors", diffusion_is_gguf=False,
            encoder_name="p-h3-image_text_encoder_int8_convrot.safetensors", encoder_is_gguf=False,
            vae_name="minimax_h3_image_vae_fp16.safetensors", loras=[],
            prompt="Portrait of <Picture 1>", negative="", width=2048, height=2048,
            steps=6, cfg_scale=1.0, sampler="lcm", schedule="auto", seed=42, batch_count=2,
            uploaded_refs=["ref1.png"], uploaded_init=None, strength=0.6, vae_tiling=True,
        )
        classes = {n["class_type"]: n["inputs"] for n in wf.values()}
        self.assertIn("UNETLoader", classes)
        self.assertEqual(classes["CLIPLoader"]["type"], "minimax")
        self.assertIn("MiniMaxH3ImageConditioning", classes)
        self.assertIn("images.image_1", classes["MiniMaxH3ImageConditioning"])
        self.assertIn("RepeatLatentBatch", classes)
        self.assertEqual(classes["KSampler"]["sampler_name"], "lcm")
        self.assertIn("VAEDecodeTiled", classes)

        # 2) MOSS-Image SFT with LoRA + euler_a -> euler_ancestral
        moss = registry.get_base_model("moss-image-sft", {})
        wf_jm = comfy_backend.build_workflow(
            model=moss, diffusion_name="moss_image_sft_int8_convrot.safetensors", diffusion_is_gguf=False,
            encoder_name="Qwen3.5-9B-Q4_K_M.gguf", encoder_is_gguf=True,
            vae_name="flux2-vae.safetensors", loras=[("style.safetensors", 0.8)],
            prompt="Cinematic shot", negative="", width=1024, height=1024,
            steps=8, cfg_scale=1.0, sampler="euler_a", schedule="simple", seed=7, batch_count=1,
            uploaded_refs=[], uploaded_init=None, strength=0.6, vae_tiling=False,
        )
        classes_jm = {n["class_type"]: n["inputs"] for n in wf_jm.values()}
        self.assertEqual(classes_jm["CLIPLoaderGGUF"]["type"], "moss_image")
        self.assertIn("LoraLoaderModelOnly", classes_jm)
        self.assertIn("EmptyFlux2LatentImage", classes_jm)
        self.assertEqual(classes_jm["KSampler"]["sampler_name"], "euler_ancestral")
        self.assertIn("VAEDecode", classes_jm)

        # 3) Flux.2 Klein GGUF + ReferenceLatent
        flux = registry.get_base_model("flux2-klein-9b", {})
        wf_fl = comfy_backend.build_workflow(
            model=flux, diffusion_name="flux-2-klein-9b-Q4_K_M.gguf", diffusion_is_gguf=True,
            encoder_name="Qwen3-8B-Q4_K_M.gguf", encoder_is_gguf=True,
            vae_name="flux2-vae.safetensors", loras=[],
            prompt="Edit photo", negative="", width=1024, height=1024,
            steps=4, cfg_scale=1.0, sampler="euler", schedule="auto", seed=1, batch_count=1,
            uploaded_refs=["ref.png"], uploaded_init=None, strength=0.6,
        )
        classes_fl = {n["class_type"]: n["inputs"] for n in wf_fl.values()}
        self.assertIn("UnetLoaderGGUF", classes_fl)
        self.assertIn("ReferenceLatent", classes_fl)

        # 4) Fibo 2.0 Edit Turbo + Qwen 2.1 Turbo
        fibo = registry.get_base_model("fibo2-edit-turbo", {})
        wf_fb = comfy_backend.build_workflow(
            model=fibo, diffusion_name="fibo2_edit_turbo_int8_convrot.safetensors", diffusion_is_gguf=False,
            encoder_name="Qwen3VL-4B-Instruct-Q4_K_M.gguf", encoder_is_gguf=True,
            vae_name="flux2-vae.safetensors", loras=[],
            prompt="Replace background", negative="", width=1024, height=1024,
            steps=4, cfg_scale=1.0, sampler="euler", schedule="auto", seed=2, batch_count=1,
            uploaded_refs=["ref1.png"], uploaded_init=None, strength=0.6,
        )
        self.assertIn("TextEncodeFibo2", {n["class_type"] for n in wf_fb.values()})

        qwen = registry.get_base_model("qwen-image-2.1-turbo", {})
        wf_qw = comfy_backend.build_workflow(
            model=qwen, diffusion_name="qwen_image_2.1_turbo_int8_convrot.safetensors", diffusion_is_gguf=False,
            encoder_name="Qwen3VL-8B-Instruct-Q4_K_M.gguf", encoder_is_gguf=True,
            vae_name="texture_fix_vae_for_qwen_image_2.1_bf16.safetensors", loras=[],
            prompt="Edit text", negative="", width=1024, height=1024,
            steps=8, cfg_scale=1.0, sampler="euler", schedule="auto", seed=3, batch_count=1,
            uploaded_refs=["ref1.png"], uploaded_init=None, strength=0.6,
        )
        self.assertIn("TextEncodeQwenImage21", {n["class_type"] for n in wf_qw.values()})

    def test_generate_routes_to_comfyui_without_sd_cli_and_preserves_h3_resize_and_sidecars(self):
        model, files = self._install_model("minimax-h3-image")
        ref = self.root / "input_ref.png"
        ref.write_bytes(_png_bytes(512, 512))
        settings.save_prefs({"generation_backend": "comfyui", "comfyui_url": "http://127.0.0.1:8188"})

        queued_workflows = []
        interrupted = []

        def fake_get(url, **kwargs):
            if url.endswith("/system_stats"):
                return _FakeResponse(json_data={
                    "system": {"comfyui_version": "0.3.99"},
                    "devices": [{"name": "RTX 3060", "vram_total": 12 * 1024**3}],
                })
            if url.endswith("/object_info/UNETLoader"):
                return _FakeResponse(json_data={
                    "UNETLoader": {"input": {"required": {"unet_name": [[files["diffusion"].name]]}}}
                })
            if url.endswith("/object_info/CLIPLoader"):
                return _FakeResponse(json_data={
                    "CLIPLoader": {"input": {"required": {"clip_name": [[files["text_encoder"].name]]}}}
                })
            if url.endswith("/object_info/VAELoader"):
                return _FakeResponse(json_data={
                    "VAELoader": {"input": {"required": {"vae_name": [[files["vae"].name]]}}}
                })
            if url.endswith("/object_info/MiniMaxH3ImageConditioning"):
                return _FakeResponse(json_data={"MiniMaxH3ImageConditioning": {"input": {"required": {}}}})
            if url.endswith("/object_info/StrataRingOffload"):
                return _FakeResponse(json_data={})
            if url.endswith("/history/prompt-123"):
                return _FakeResponse(json_data={
                    "prompt-123": {
                        "status": {"status_str": "success"},
                        "outputs": {"9": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}},
                    }
                })
            if url.endswith("/view"):
                # Return a 4 MP 2048x2048 image; generate() must downscale to requested 1024x1024.
                return _FakeResponse(content=_png_bytes(2048, 2048))
            raise AssertionError(f"Unexpected GET {url}")

        def fake_post(url, **kwargs):
            if url.endswith("/upload/image"):
                return _FakeResponse(json_data={"name": "uploaded_ref.png", "subfolder": ""})
            if url.endswith("/prompt"):
                queued_workflows.append(kwargs["json"]["prompt"])
                return _FakeResponse(json_data={"prompt_id": "prompt-123"})
            if url.endswith("/interrupt"):
                interrupted.append(url)
                return _FakeResponse(json_data={})
            raise AssertionError(f"Unexpected POST {url}")

        logs = []
        with patch.object(settings, "find_sd_cli", return_value=None), \
             patch.object(comfy_backend.requests, "get", side_effect=fake_get), \
             patch.object(comfy_backend.requests, "post", side_effect=fake_post):
            paths = generate.generate(
                model_id="minimax-h3-image",
                prompt="Portrait of <Picture 1>",
                negative="",
                steps=6,
                cfg_scale=1.0,
                width=1024,
                height=1024,
                seed=99,
                batch_count=1,
                ref_image=[ref],
                save_prompt=True,
                log=logs.append,
            )
            cancel_msg = generate.cancel()

        self.assertEqual(len(paths), 1)
        self.assertTrue(paths[0].is_file())
        with Image.open(paths[0]) as im:
            self.assertEqual(im.size, (1024, 1024))
        self.assertTrue(paths[0].with_suffix(".txt").is_file())
        meta = json.loads(paths[0].with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual((meta["width"], meta["height"]), (1024, 1024))
        self.assertEqual((meta["canvas_width"], meta["canvas_height"]), (2048, 2048))
        self.assertEqual(len(queued_workflows), 1)
        self.assertTrue(any("ComfyUI" in line for line in logs), logs)
        self.assertEqual(len(interrupted), 1)
        self.assertIn("ComfyUI", cancel_msg)

    def test_install_comfyui_backend_creates_isolated_runtime_and_catalog_ready(self):
        import scripts.setup_media as setup_media

        self.assertFalse(comfy_backend.is_managed_installed())
        self.assertFalse(model_catalog.ready("addon:comfyui-backend"))
        self.assertIsNotNone(model_catalog.get("addon:comfyui-backend"))
        self.assertIn("engine_comfyui_backend", {it.key for it in inventory.items()})

        py_path = addons.python("comfyui-backend")
        pip_calls = []
        run_calls = []

        def fake_env(name):
            self.assertEqual(name, "comfyui-backend")
            py_path.parent.mkdir(parents=True, exist_ok=True)
            py_path.write_text("", encoding="utf-8")
            return py_path

        def fake_install_source(repo, commit, dest):
            dest = Path(dest)
            dest.mkdir(parents=True, exist_ok=True)
            if repo == "Comfy-Org/ComfyUI":
                (dest / "main.py").write_text("# main\n", encoding="utf-8")
            (dest / "requirements.txt").write_text("gguf\n", encoding="utf-8")

        with patch.object(setup_media, "environment", side_effect=fake_env), \
             patch.object(setup_media, "_install_source", side_effect=fake_install_source), \
             patch.object(setup_media.transfers, "hf_hub_download") as download, \
             patch.object(setup_media, "pip", side_effect=lambda py, *a: pip_calls.append((py, a))), \
             patch.object(setup_media, "run", side_effect=lambda *a: run_calls.append(a)), \
             patch.object(setup_media.platform, "system", return_value="Windows"):
            setup_media.main(["comfyui-backend"])

        download.assert_called_once_with(
            repo_id=addons.KREA2_PIXELHEAD_REPO, filename=addons.KREA2_PIXELHEAD_FILE,
            revision=addons.KREA2_PIXELHEAD_REVISION,
            local_dir=str(settings.model_repo_dir(addons.KREA2_PIXELHEAD_REPO) / "pixel_heads"),
        )
        self.assertTrue(comfy_backend.is_managed_installed())
        self.assertTrue(model_catalog.ready("addon:comfyui-backend"))
        self.assertTrue(any("torch==2.7.1+cu128" in args for _, args in pip_calls), pip_calls)
        self.assertTrue(any("torchaudio==2.7.1+cu128" in args for _, args in pip_calls), pip_calls)
        self.assertTrue(any("-r" in args for _, args in pip_calls), pip_calls)
        self.assertEqual(len(run_calls), 1)

    def test_managed_server_start_autostart_and_stop(self):
        import requests as req_lib

        self._fake_managed_install()
        self.assertTrue(comfy_backend.is_managed_installed())

        # When installed and stopped, check_connection reports installed-but-stopped.
        with patch.object(comfy_backend.requests, "get", side_effect=req_lib.ConnectionError("refused")):
            ok, msg = comfy_backend.check_connection("http://127.0.0.1:8188")
        self.assertFalse(ok)
        self.assertIn("installed", msg)
        self.assertIn("auto-starts", msg)

        launched = []
        running = {"up": False}

        class FakeProc:
            def __init__(self):
                self.returncode = None

            def poll(self):
                return self.returncode

        def fake_popen(cmd, **kwargs):
            launched.append((cmd, kwargs))
            proc = FakeProc()
            running["up"] = True
            return proc

        def fake_get(url, **kwargs):
            if url.endswith("/system_stats") and running["up"]:
                return _FakeResponse(json_data={"system": {"comfyui_version": "0.3.99"}, "devices": []})
            raise req_lib.ConnectionError("not up yet")

        logs = []
        with patch.object(comfy_backend.subprocess, "Popen", side_effect=fake_popen), \
             patch.object(comfy_backend.requests, "get", side_effect=fake_get), \
             patch.object(comfy_backend, "close_worker") as close_mock:
            base = comfy_backend.ensure_running("http://127.0.0.1:8188", log=logs.append)
            self.assertEqual(base, "http://127.0.0.1:8188")
            self.assertEqual(len(launched), 1)
            cmd = launched[0][0]
            self.assertIn("--extra-model-paths-config", cmd)
            self.assertIn("--disable-auto-launch", cmd)
            self.assertIn("8188", cmd)
            self.assertTrue(any("Starting managed ComfyUI" in line for line in logs), logs)

            stop_msg = comfy_backend.stop_managed()
            self.assertIn("stopped", stop_msg)
            close_mock.assert_called_once()

    def test_managed_memory_flags_for_windows_and_low_vram(self):
        fake_gpu = SimpleNamespace(index=0, name="RTX 2080 Ti", vram_gb=11.0, is_apple=False)
        fake_prof = SimpleNamespace(gpu=fake_gpu, ram_gb=32.0)
        with patch.object(comfy_backend.hardware, "auto_profile", return_value=fake_prof):
            flags = comfy_backend._managed_memory_flags(0)
        self.assertIn("--disable-pinned-memory", flags)
        self.assertIn("--reserve-vram", flags)
        self.assertIn("1.0", flags)

    def test_polling_retries_transient_connection_reset_and_reports_managed_crash_log(self):
        import requests as req_lib

        model, files = self._install_model("minimax-h3-image")
        settings.save_prefs({"generation_backend": "comfyui", "comfyui_url": "http://127.0.0.1:8188"})

        # 1) Transient WinError 10054 on /history polling retries and succeeds.
        history_calls = {"n": 0}

        def fake_get_retry(url, **kwargs):
            if url.endswith("/system_stats"):
                return _FakeResponse(json_data={"system": {"comfyui_version": "0.3.99"}, "devices": []})
            if url.endswith("/object_info/UNETLoader"):
                return _FakeResponse(json_data={"UNETLoader": {"input": {"required": {"unet_name": [[files["diffusion"].name]]}}}})
            if url.endswith("/object_info/CLIPLoader"):
                return _FakeResponse(json_data={"CLIPLoader": {"input": {"required": {"clip_name": [[files["text_encoder"].name]]}}}})
            if url.endswith("/object_info/VAELoader"):
                return _FakeResponse(json_data={"VAELoader": {"input": {"required": {"vae_name": [[files["vae"].name]]}}}})
            if url.endswith("/object_info/MiniMaxH3ImageConditioning"):
                return _FakeResponse(json_data={"MiniMaxH3ImageConditioning": {"input": {"required": {}}}})
            if url.endswith("/object_info/StrataRingOffload"):
                return _FakeResponse(json_data={})
            if url.endswith("/history/prompt-retry"):
                history_calls["n"] += 1
                if history_calls["n"] <= 2:
                    raise req_lib.ConnectionError("ConnectionResetError(10054)")
                return _FakeResponse(json_data={
                    "prompt-retry": {
                        "status": {"status_str": "success"},
                        "outputs": {"9": {"images": [{"filename": "ok.png", "subfolder": "", "type": "output"}]}},
                    }
                })
            if url.endswith("/view"):
                return _FakeResponse(content=_png_bytes(512, 512))
            raise AssertionError(f"Unexpected GET {url}")

        def fake_post(url, **kwargs):
            if url.endswith("/prompt"):
                return _FakeResponse(json_data={"prompt_id": "prompt-retry"})
            raise AssertionError(f"Unexpected POST {url}")

        logs = []
        with patch.object(comfy_backend.requests, "get", side_effect=fake_get_retry), \
             patch.object(comfy_backend.requests, "post", side_effect=fake_post), \
             patch.object(comfy_backend.time, "sleep", return_value=None):
            out = comfy_backend.generate(
                model=model, diffusion=files["diffusion"], vae=files["vae"],
                text_encoder=files["text_encoder"], loras=[], prompt="test", negative="",
                width=2048, height=2048, steps=6, cfg_scale=1.0, sampler="lcm", schedule="simple",
                seed=1, batch_count=1, ref_images=[], init_image=None, strength=0.6,
                log=logs.append,
            )
        self.assertEqual(len(out), 1)
        self.assertGreaterEqual(history_calls["n"], 3)
        self.assertTrue(any("temporary connection hiccup" in line for line in logs), logs)

        # 2) If managed server actually crashes, surface exit code + comfyui_server.log tail immediately.
        class DeadProc:
            returncode = -1073741819

            def poll(self):
                return self.returncode

        comfy_backend._server_log_path().write_text(
            "Fatal Python error: Segmentation fault\nCurrent thread: comfy_aimdo\n", encoding="utf-8"
        )

        def fake_get_crash(url, **kwargs):
            if url.endswith("/history/prompt-retry"):
                raise req_lib.ConnectionError("ConnectionResetError(10054)")
            return fake_get_retry(url, **kwargs)

        with patch.object(comfy_backend, "_MANAGED_PROC", DeadProc()), \
             patch.object(comfy_backend.requests, "get", side_effect=fake_get_crash), \
             patch.object(comfy_backend.requests, "post", side_effect=fake_post), \
             patch.object(comfy_backend.time, "sleep", return_value=None):
            with self.assertRaises(sdcpp.EngineError) as ctx:
                comfy_backend.generate(
                    model=model, diffusion=files["diffusion"], vae=files["vae"],
                    text_encoder=files["text_encoder"], loras=[], prompt="test", negative="",
                    width=2048, height=2048, steps=6, cfg_scale=1.0, sampler="lcm", schedule="simple",
                    seed=1, batch_count=1, ref_images=[], init_image=None, strength=0.6,
                )
        self.assertIn("0xC0000005", str(ctx.exception))
        self.assertIn("Segmentation fault", str(ctx.exception))

    def test_krea2_pixelhead_workflow_replaces_vae_decode(self):
        model, files = self._install_model("krea2-turbo")
        settings.save_prefs({
            "generation_backend": "comfyui",
            "comfyui_url": "http://127.0.0.1:8188",
            "comfyui_krea_pixel_head": True,
        })
        head_file = settings.model_repo_dir(addons.KREA2_PIXELHEAD_REPO) / "pixel_heads" / addons.KREA2_PIXELHEAD_FILE
        head_file.parent.mkdir(parents=True, exist_ok=True)
        head_file.write_bytes(b"pixelhead")

        posted: list[dict] = []

        def fake_get(url, **kwargs):
            if url.endswith("/system_stats"):
                return _FakeResponse(json_data={"system": {"comfyui_version": "0.3.99"}, "devices": []})
            if url.endswith("/object_info/UnetLoaderGGUF"):
                return _FakeResponse(json_data={"UnetLoaderGGUF": {"input": {"required": {"unet_name": [[files["diffusion"].name]]}}}})
            if url.endswith("/object_info/UNETLoader"):
                return _FakeResponse(json_data={"UNETLoader": {"input": {"required": {"unet_name": [[files["diffusion"].name]]}}}})
            if url.endswith("/object_info/CLIPLoaderGGUF"):
                return _FakeResponse(json_data={"CLIPLoaderGGUF": {"input": {"required": {"clip_name": [[files["text_encoder"].name]]}}}})
            if url.endswith("/object_info/CLIPLoader"):
                return _FakeResponse(json_data={"CLIPLoader": {"input": {"required": {"clip_name": [[files["text_encoder"].name]]}}}})
            if url.endswith("/object_info/VAELoader"):
                return _FakeResponse(json_data={"VAELoader": {"input": {"required": {"vae_name": [[files["vae"].name]]}}}})
            if url.endswith("/object_info/Krea2PixelHeadLoader"):
                return _FakeResponse(json_data={"Krea2PixelHeadLoader": {"input": {"required": {"head_name": [[addons.KREA2_PIXELHEAD_FILE]]}}}})
            if url.endswith("/object_info/Krea2PixelHeadTap"):
                return _FakeResponse(json_data={"Krea2PixelHeadTap": {"input": {"required": {}}}})
            if url.endswith("/object_info/Krea2PixelDecode"):
                return _FakeResponse(json_data={"Krea2PixelDecode": {"input": {"required": {}}}})
            if url.endswith("/history/prompt-ph"):
                return _FakeResponse(json_data={
                    "prompt-ph": {
                        "status": {"status_str": "success"},
                        "outputs": {"99": {"images": [{"filename": "ph.png", "subfolder": "", "type": "output"}]}},
                    }
                })
            if url.endswith("/view"):
                return _FakeResponse(content=_png_bytes(512, 512))
            raise AssertionError(f"Unexpected GET {url}")

        def fake_post(url, json=None, **kwargs):
            if url.endswith("/prompt"):
                posted.append(json["prompt"])
                return _FakeResponse(json_data={"prompt_id": "prompt-ph"})
            raise AssertionError(f"Unexpected POST {url}")

        with patch.object(comfy_backend.requests, "get", side_effect=fake_get), \
             patch.object(comfy_backend.requests, "post", side_effect=fake_post):
            out = comfy_backend.generate(
                model=model, diffusion=files["diffusion"], vae=files["vae"],
                text_encoder=files["text_encoder"], loras=[], prompt="cat", negative="",
                width=1024, height=1024, steps=8, cfg_scale=1.0, sampler="euler", schedule="simple",
                seed=7, batch_count=1, ref_images=[], init_image=None, strength=0.6,
            )
        self.assertEqual(len(out), 1)
        graph = posted[0]
        types = {node["class_type"] for node in graph.values()}
        self.assertIn("Krea2PixelHeadLoader", types)
        self.assertIn("Krea2PixelHeadTap", types)
        self.assertIn("Krea2PixelDecode", types)
        self.assertNotIn("VAEDecode", types)
        self.assertNotIn("VAEDecodeTiled", types)
        yml = yaml.safe_load(comfy_backend.extra_model_paths_file().read_text(encoding="utf-8"))
        self.assertIn("pixel_heads", yml["turbo_slop_generator"])

    def test_comfyui_strata_ring_splices_for_safetensors_and_skips_gguf(self):
        self.assertEqual(len(addons.COMFYUI_STRATARING_COMMIT), 40)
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
        self.assertFalse(any(node["class_type"] == "StrataRingOffload" for node in graph_gguf.values()))


if __name__ == "__main__":
    unittest.main()
