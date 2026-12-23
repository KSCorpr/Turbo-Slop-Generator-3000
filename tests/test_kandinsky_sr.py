"""Verify Kandinsky ImageSR 2.0 catalog registration, installer, engine runner, and UI."""
from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gradio as gr
from PIL import Image

from tests.weight_fixtures import sparse_truncate
from atelier import addons, inventory, kandinsky_sr as artifacts, model_catalog, settings
from atelier.engine import kandinsky_sr
from atelier.engine.local_jobs import LocalJob
from atelier.ui import kandinsky_sr_tab
from scripts import setup_media
from scripts.tools import run_kandinsky_sr


class KandinskySRTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(settings, "ROOT", self.root))
        self.stack.enter_context(patch.object(settings, "MODELS_DIR", self.root / "models"))
        self.stack.enter_context(patch.object(settings, "TMP_DIR", self.root / "tmp"))
        self.stack.enter_context(patch.object(settings, "OUTPUT_DIR", self.root / "outputs"))
        (self.root / "outputs").mkdir()
        self.source = self.root / "photo.png"
        Image.new("RGBA", (128, 96), (40, 120, 200, 180)).save(self.source)

    def _populate_installed(self):
        root = addons.root("kandinsky-sr")
        py = addons.python("kandinsky-sr")
        py.parent.mkdir(parents=True, exist_ok=True)
        py.write_bytes(b"py")
        pipeline = root / "source" / "src" / "kandinsky_image_sr" / "pipeline.py"
        pipeline.parent.mkdir(parents=True, exist_ok=True)
        pipeline.write_text("# stub\n", encoding="utf-8")
        for filename, size in artifacts.FILES.items():
            dest = artifacts.model_dir() / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as fh:
                sparse_truncate(fh, size)
        (root / "installed.json").write_text(
            json.dumps({"commit": artifacts.SOURCE_COMMIT, "revision": artifacts.MODEL_REVISION}),
            encoding="utf-8",
        )

    def _populate_gguf_installed(self):
        for filename, size in artifacts.GGUF_FILES.items():
            dest = artifacts.gguf_dir() / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as fh:
                sparse_truncate(fh, size)

    def test_catalog_registration_install_command_and_inventory(self):
        from scripts import maintenance

        self.assertEqual(
            [key for _, key in model_catalog.choices("Toolkit", "Kandinsky")],
            ["addon:kandinsky-sr"],
        )
        self.assertFalse(model_catalog.ready("addon:kandinsky-sr"))
        self.assertIn(settings.model_repo_dir(artifacts.GGUF_REPO).name, maintenance._expected_model_dirs())

        # Default variant ("gguf") downloads official GGUF Q8_0 + FLUX VAE without a Torch venv.
        with patch.object(artifacts, "download_gguf", side_effect=lambda log=print: self._populate_gguf_installed()) as dl:
            model_catalog.install("addon:kandinsky-sr", log=lambda _: None)
        dl.assert_called_once()
        self.assertTrue(model_catalog.ready("addon:kandinsky-sr"))
        self.assertTrue(model_catalog.ready("addon:kandinsky-sr", "gguf"))
        self.assertFalse(model_catalog.ready("addon:kandinsky-sr", "diffusers"))

        # Legacy variant ("diffusers") still routes through setup_media.py kandinsky-sr.
        with patch.object(model_catalog.JOB, "run", side_effect=lambda *_, **__: self._populate_installed()) as run:
            model_catalog.install("addon:kandinsky-sr", variant="diffusers", log=lambda _: None)
        self.assertEqual(run.call_args.args[0][-1], "kandinsky-sr")
        self.assertTrue(model_catalog.ready("addon:kandinsky-sr", "diffusers"))

        entries = {item.key: item for item in inventory.items()}
        self.assertEqual(entries["kandinsky_sr_models"].paths, [artifacts.model_dir()])
        self.assertEqual(entries["kandinsky_sr_gguf"].paths, [artifacts.gguf_dir()])
        self.assertNotIn(artifacts.model_dir(), entries["engine_kandinsky_sr"].paths)

    def test_setup_media_install_kandinsky_sr_probes_downloads_and_writes_marker(self):
        root = addons.root("kandinsky-sr")
        py = addons.python("kandinsky-sr")
        py.parent.mkdir(parents=True, exist_ok=True)
        py.write_bytes(b"py")

        def fake_source(repo, commit, target):
            self.assertEqual(repo, artifacts.SOURCE_REPO)
            self.assertEqual(commit, artifacts.SOURCE_COMMIT)
            pipe = target / "src" / "kandinsky_image_sr" / "pipeline.py"
            pipe.parent.mkdir(parents=True, exist_ok=True)
            pipe.write_text("# stub\n", encoding="utf-8")

        def fake_download(repo_id, filename, revision, local_dir):
            self.assertEqual(repo_id, artifacts.MODEL_REPO)
            self.assertEqual(revision, artifacts.MODEL_REVISION)
            dest = Path(local_dir) / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as fh:
                sparse_truncate(fh, artifacts.FILES[filename])
            return str(dest)

        with patch.object(setup_media, "environment", return_value=py), \
             patch.object(setup_media, "pip") as pip_mock, \
             patch.object(setup_media, "_install_source", side_effect=fake_source), \
             patch.object(setup_media, "run") as run_mock, \
             patch.object(artifacts.transfers, "hf_hub_download", side_effect=fake_download):
            setup_media.main(["kandinsky-sr"])

        self.assertTrue(artifacts.ready())
        self.assertTrue(model_catalog.ready("addon:kandinsky-sr"))
        self.assertGreaterEqual(pip_mock.call_count, 2)
        self.assertIn("--probe", [str(a) for a in run_mock.call_args.args])
        marker = json.loads((root / "installed.json").read_text(encoding="utf-8"))
        self.assertEqual(marker["commit"], artifacts.SOURCE_COMMIT)
        self.assertEqual(marker["revision"], artifacts.MODEL_REVISION)

    def test_engine_validation_and_offline_subprocess_execution(self):
        self._populate_installed()
        output = self.root / "outputs" / "kandinsky-sr2-test.png"

        def fake_run(cmd, log, env=None):
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            self.assertEqual(env["TRANSFORMERS_OFFLINE"], "1")
            cmd_str = [str(c) for c in cmd]
            self.assertEqual(cmd_str[cmd_str.index("--upscale") + 1], "4")
            self.assertEqual(cmd_str[cmd_str.index("--creativity") + 1], "6")
            self.assertEqual(cmd_str[cmd_str.index("--overlap") + 1], "0.3")
            self.assertEqual(cmd_str[cmd_str.index("--dtype") + 1], "fp16")
            self.assertEqual(cmd_str[cmd_str.index("--memory-mode") + 1], "sequential")
            out_path = Path(cmd_str[cmd_str.index("--output") + 1])
            Image.new("RGBA", (512, 384), (10, 20, 30, 255)).save(out_path)

        job = LocalJob()
        with patch.object(kandinsky_sr, "JOB", job), \
             patch.object(job, "run", side_effect=fake_run), \
             patch.object(kandinsky_sr.sdcpp, "unique_output", wraps=kandinsky_sr.sdcpp.unique_output) as uo:
            result = kandinsky_sr.upscale(
                self.source, 4, 6, overlap=0.3, dtype="fp16", memory_mode="sequential", log=lambda _: None
            )
        uo.assert_called_once_with("photo_kandinsky-sr2-x4", "png")
        self.assertTrue(result.is_file())
        self.assertTrue(result.name.startswith("photo_kandinsky-sr2-x4-"))

        # Validation guards
        for bad in (
            dict(scale=3),
            dict(creativity=9),
            dict(creativity=-1),
            dict(overlap=0.9),
            dict(dtype="int4"),
            dict(memory_mode="disk"),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                kandinsky_sr.upscale(self.source, **bad)
        # 4K -> 8K (67.1 MP) is allowed; 16K is rejected.
        self.assertEqual(kandinsky_sr.target_size((4096, 4096), 2), (8192, 8192))
        with self.assertRaises(ValueError):
            kandinsky_sr.target_size((4096, 4096), 4)

    def test_runner_memory_mode_auto_selection_for_11gb_16gb_24gb(self):
        class _FakeCuda:
            def __init__(self, gib):
                self._gib = gib

            def is_available(self):
                return True

            def get_device_properties(self, _idx):
                return type("P", (), {"total_memory": int(self._gib * 1024**3)})()

        for gib, expected in ((11.0, "sequential"), (12.0, "sequential"), (16.0, "model"), (24.0, "gpu")):
            fake_torch = type("T", (), {"cuda": _FakeCuda(gib)})()
            self.assertEqual(run_kandinsky_sr._resolve_memory_mode(fake_torch, "auto"), expected)

    def test_runner_dtype_uses_fp16_on_turing_and_bf16_on_ampere(self):
        def make_torch(cap):
            cuda = type("C", (), {
                "is_available": staticmethod(lambda: True),
                "is_bf16_supported": staticmethod(lambda: True),  # emulated True even on sm_75
                "get_device_capability": staticmethod(lambda _idx=0: cap),
            })()
            return type("T", (), {
                "cuda": cuda, "bfloat16": "bf16", "float16": "fp16", "float32": "fp32",
            })()

        self.assertEqual(run_kandinsky_sr._resolve_dtype(make_torch((7, 5)), "auto"), "fp16")
        self.assertEqual(run_kandinsky_sr._resolve_dtype(make_torch((8, 6)), "auto"), "bf16")
        self.assertEqual(run_kandinsky_sr._resolve_dtype(make_torch((7, 5)), "bf16"), "bf16")

    def test_runner_configure_memory_prefers_block_group_offload_and_fp32_vae_on_fp16(self):
        calls = []

        class _FakeTransformer:
            def enable_group_offload(self, **kwargs):
                calls.append(("group_offload", kwargs))

        class _FakeVae:
            def to(self, *args, **kwargs):
                calls.append(("vae_to", args, kwargs))
                return self

        class _FakePipe:
            def __init__(self):
                self.transformer = _FakeTransformer()
                self.vae = _FakeVae()

            def enable_sequential_cpu_offload(self):
                calls.append(("sequential",))

        fake_torch = type("T", (), {
            "float16": "fp16",
            "float32": "fp32",
            "bfloat16": "bf16",
            "device": staticmethod(lambda name: f"dev:{name}"),
        })()
        mode = run_kandinsky_sr._configure_memory(_FakePipe(), fake_torch, "sequential", "cuda", "fp16")
        self.assertEqual(mode, "block_stream")
        self.assertEqual(calls[0], ("vae_to", (), {"dtype": "fp32"}))
        self.assertEqual(calls[1][0], "group_offload")
        self.assertEqual(calls[1][1]["offload_type"], "block_level")
        self.assertEqual(calls[1][1]["num_blocks_per_group"], 1)
        self.assertTrue(calls[1][1]["use_stream"])
        self.assertEqual(calls[2], ("vae_to", ("dev:cuda",), {}))

    def test_ui_tab_size_and_creativity_helpers_and_controls(self):
        self.assertIn("128 × 96 → **512 × 384 px**", kandinsky_sr_tab.size_info(self.source, 4))
        self.assertIn("Import", kandinsky_sr_tab.size_info(None, 4))
        self.assertIn("0.15", kandinsky_sr_tab.creativity_info(2, 4))
        self.assertIn("0.244", kandinsky_sr_tab.creativity_info(4, 4))
        self.assertIn("0.38", kandinsky_sr_tab.creativity_info(4, 8))

        second = self.root / "second.jpg"
        Image.new("RGB", (64, 64), (200, 100, 50)).save(second)
        batch_summary = kandinsky_sr_tab.size_info([str(self.source), str(second)], 2)
        self.assertIn("**2 images queued**", batch_summary)
        self.assertIn("model loads once", batch_summary)

        preview_update, info_text = kandinsky_sr_tab.batch_source_preview([str(self.source), str(second)])
        self.assertTrue(preview_update["visible"])
        self.assertIn("2 images queued", info_text)

        with gr.Blocks() as demo:
            kandinsky_sr_tab.build_kandinsky_sr_tab()
        self.addCleanup(demo.close)
        labels = {getattr(b, "label", None) for b in demo.blocks.values()}
        self.assertIn("Upscale factor", labels)
        self.assertIn("Creativity (calibrated 0–8)", labels)
        self.assertIn("Memory mode", labels)
        by_id = {getattr(b, "elem_id", None): b for b in demo.blocks.values()}
        self.assertEqual(getattr(by_id["kandinsky-sr-source"], "file_count", None), "multiple")
        self.assertIn("kandinsky-sr-folder", by_id)
        self.assertIn("kandinsky-sr-gallery", by_id)
        self.assertIn("kandinsky-sr-download", by_id)

    def test_collect_batch_sources_supports_files_folder_and_deduplication(self):
        batch_dir = self.root / "batch_in"
        batch_dir.mkdir()
        img_a = batch_dir / "a_first.png"
        img_b = batch_dir / "b_second.jpg"
        (batch_dir / "notes.txt").write_text("ignore me", encoding="utf-8")
        Image.new("RGB", (32, 32), (1, 2, 3)).save(img_a)
        Image.new("RGB", (48, 32), (4, 5, 6)).save(img_b)

        found = kandinsky_sr.collect_batch_sources([str(img_a)], folder=f'"{batch_dir}"')
        self.assertEqual([p.name for p in found], ["a_first.png", "b_second.jpg"])

        with self.assertRaises(ValueError):
            kandinsky_sr.collect_batch_sources(None, folder=str(self.root / "does_not_exist"))

        empty_dir = self.root / "empty_dir"
        empty_dir.mkdir()
        with self.assertRaises(ValueError):
            kandinsky_sr.collect_batch_sources(None, folder=str(empty_dir))

    def test_upscale_batch_runs_single_offline_manifest_and_exports_zip(self):
        import zipfile

        self._populate_installed()
        batch_dir = self.root / "batch_photos"
        batch_dir.mkdir()
        img1 = batch_dir / "alpha.png"
        img2 = batch_dir / "beta.jpg"
        Image.new("RGBA", (64, 48), (10, 20, 30, 180)).save(img1)
        Image.new("RGB", (80, 40), (40, 50, 60)).save(img2)

        invocations = []

        def fake_run(cmd, log, env=None):
            invocations.append(cmd)
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            self.assertEqual(env["TRANSFORMERS_OFFLINE"], "1")
            cmd_str = [str(c) for c in cmd]
            self.assertIn("--batch-manifest", cmd_str)
            self.assertNotIn("--input", cmd_str)
            manifest_path = Path(cmd_str[cmd_str.index("--batch-manifest") + 1])
            entries = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual([e["name"] for e in entries], ["alpha.png", "beta.jpg"])
            scale = int(cmd_str[cmd_str.index("--upscale") + 1])
            for entry in entries:
                with Image.open(entry["input"]) as src_im:
                    w, h = src_im.size
                Image.new("RGBA", (w * scale, h * scale), (90, 80, 70, 255)).save(entry["output"])

        job = LocalJob()
        with patch.object(kandinsky_sr, "JOB", job), \
             patch.object(job, "run", side_effect=fake_run):
            outputs, archive_path = kandinsky_sr.upscale_batch(
                None, 2, 4, folder=str(batch_dir), log=lambda _: None
            )

        # Entire batch executes in ONE subprocess invocation (model loaded once).
        self.assertEqual(len(invocations), 1)
        self.assertEqual(len(outputs), 2)
        self.assertTrue(outputs[0].name.startswith("alpha_kandinsky-sr2-x2-"))
        self.assertTrue(outputs[1].name.startswith("beta_kandinsky-sr2-x2-"))
        self.assertEqual(archive_path.suffix, ".zip")
        self.assertTrue(archive_path.is_file())
        with zipfile.ZipFile(archive_path, "r") as zf:
            self.assertEqual(sorted(zf.namelist()), sorted(p.name for p in outputs))

        # Single-file batch delegates directly to upscale() without creating a ZIP.
        with patch.object(kandinsky_sr, "upscale", return_value=outputs[0]) as single_mock:
            single_outputs, single_dl = kandinsky_sr.upscale_batch([str(img1)], 2, 4, log=lambda _: None)
        single_mock.assert_called_once()
        self.assertEqual(single_outputs, [outputs[0]])
        self.assertEqual(single_dl, outputs[0])

    def test_runner_batch_manifest_and_upscale_one_restores_hook_and_preserves_alpha(self):
        manifest_file = self.root / "manifest.json"
        out1 = self.root / "out1.png"
        out2 = self.root / "out2.png"
        img2 = self.root / "second.png"
        Image.new("RGB", (64, 48), (12, 34, 56)).save(img2)
        manifest_file.write_text(
            json.dumps([
                {"input": str(self.source), "output": str(out1), "name": "photo.png"},
                {"input": str(img2), "output": str(out2), "name": "second.png"},
            ]),
            encoding="utf-8",
        )
        parser = run_kandinsky_sr.argparse.ArgumentParser()
        args = run_kandinsky_sr.argparse.Namespace(
            batch_manifest=str(manifest_file), input=None, output=None, upscale=2, creativity=4, overlap=0.25
        )
        jobs = run_kandinsky_sr._load_jobs(args, parser)
        self.assertEqual(len(jobs), 2)
        self.assertEqual([j["name"] for j in jobs], ["photo.png", "second.png"])

        class _FakePipe:
            config = type("Cfg", (), {"tile_size": 1024})()

            def __init__(self):
                self.infer_calls = 0

            def _infer_tiles(self, pixels, timestep, dev):
                self.infer_calls += 1
                return pixels

            def __call__(self, rgb, upscale_factor, creativity, overlap, tile_batch_size):
                w, h = rgb.size
                # Call _infer_tiles through self so we verify wrapping + restoration.
                self._infer_tiles(type("P", (), {"shape": (1,)})(), 0.15, "cpu")
                up = rgb.resize((w * upscale_factor, h * upscale_factor))
                return type("Res", (), {"images": [up]})()

        pipe = _FakePipe()
        orig_infer = pipe._infer_tiles
        tile_pos = lambda side, tile, stride: [0]  # noqa: E731
        for idx, job in enumerate(jobs, 1):
            run_kandinsky_sr._upscale_one(
                pipe, orig_infer, tile_pos, job["input"], job["output"], args, label=f"[{idx}/2] "
            )
            # Hook must be restored after every image so it never nests across batch items.
            self.assertEqual(pipe._infer_tiles, orig_infer)

        self.assertEqual(pipe.infer_calls, 2)
        with Image.open(out1) as im1:
            self.assertEqual(im1.mode, "RGBA")
            self.assertEqual(im1.size, (256, 192))
        with Image.open(out2) as im2:
            self.assertEqual(im2.mode, "RGB")
            self.assertEqual(im2.size, (128, 96))

    def test_strata_ring_modes_fallback_and_module_syntax(self):
        import py_compile

        # Engine accepts strata and strata_pure memory modes cleanly.
        for mode in ("strata", "strata_pure"):
            kandinsky_sr.validate_controls(4, 4, 0.25, "auto", mode)

        # Standalone StrataRing streamer compiles cleanly.
        strata_path = Path(run_kandinsky_sr.__file__).resolve().parent / "_strata_ring.py"
        self.assertTrue(strata_path.is_file())
        py_compile.compile(str(strata_path), doraise=True)

        class _FakeTransformer:
            def __init__(self):
                self.group_calls = 0

            def enable_group_offload(self, **kwargs):
                self.group_calls += 1

        class _FakeVae:
            def to(self, *args, **kwargs):
                return self

        class _FakePipe:
            def __init__(self):
                self.transformer = _FakeTransformer()
                self.vae = _FakeVae()

            def enable_sequential_cpu_offload(self):
                pass

        fake_torch = type("T", (), {
            "float16": "fp16",
            "float32": "fp32",
            "bfloat16": "bf16",
            "device": staticmethod(lambda name: f"dev:{name}"),
        })()

        # When StrataRing attaches, _configure_memory returns its descriptor without Diffusers group offload.
        pipe_attached = _FakePipe()
        with patch.object(run_kandinsky_sr, "_try_attach_strata_ring", return_value="strata_hybrid(24/50)") as attach:
            mode = run_kandinsky_sr._configure_memory(pipe_attached, fake_torch, "strata", "cuda", "bf16")
        attach.assert_called_once()
        self.assertEqual(mode, "strata_hybrid(24/50)")
        self.assertEqual(pipe_attached.transformer.group_calls, 0)

        # When StrataRing raises (e.g. insufficient pinned RAM), it falls back cleanly to Diffusers block_stream.
        pipe_fallback = _FakePipe()
        with patch.object(run_kandinsky_sr, "_try_attach_strata_ring", side_effect=RuntimeError("no pinned RAM")):
            mode = run_kandinsky_sr._configure_memory(pipe_fallback, fake_torch, "strata_pure", "cuda", "bf16")
        self.assertEqual(mode, "block_stream")
        self.assertEqual(pipe_fallback.transformer.group_calls, 1)

    def test_native_sdcpp_gguf_q8_x1_batch_alpha_and_vram_retry(self):
        import re
        import zipfile
        from atelier import hardware
        from atelier.engine import sdcpp

        x1_info = kandinsky_sr_tab.size_info(self.source, 1)
        self.assertIn("128 × 96 → **128 × 96 px** (×1 enhance", x1_info)
        self.assertIn("**1 tile**", x1_info)
        self.assertIn("0.05", kandinsky_sr_tab.creativity_info(1, 4))

        # Download GGUF Q8_0 + FLUX VAE, and verify exact byte checks + VAE reuse.
        def fake_hf_dl(repo_id, filename, revision, local_dir):
            self.assertEqual(repo_id, artifacts.GGUF_REPO)
            self.assertEqual(revision, artifacts.GGUF_REVISION)
            dest = Path(local_dir) / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as fh:
                sparse_truncate(fh, artifacts.GGUF_FILES[filename])
            return str(dest)

        with patch.object(artifacts.transfers, "hf_hub_download", side_effect=fake_hf_dl) as dl:
            res = artifacts.download_gguf(log=lambda _: None)
        self.assertEqual(dl.call_count, 2)
        self.assertTrue(artifacts.gguf_ready())
        self.assertEqual(res["dit"], artifacts.gguf_dit_path())

        ampere = hardware.Gpu(0, "RTX 3060", 12, "ampere", True, "8.6")
        sd_cli = self.root / "sd-cli"
        help_txt = "--script --auto-fit on|off --max-vram --max-ram --disable-prefetch --attn-type"
        scripts: list[str] = []
        calls: list[list[str]] = []
        fail_once = [True]

        def fake_sdcpp_run(cmd, log=None, gpu_index=None, all_gpus=False):
            self.assertFalse(all_gpus)
            calls.append(cmd)
            script_p = Path(cmd[cmd.index("--script") + 1])
            text = script_p.read_text(encoding="utf-8")
            scripts.append(text)
            if fail_once[0]:
                fail_once[0] = False
                raise sdcpp.VramError("simulated VRAM spike")
            factor_m = re.search(r"factor = (\d+)", text)
            assert factor_m is not None
            factor = int(factor_m.group(1))
            for src_raw, dst_raw in re.findall(r'\{input = ("[^"]+"), output = ("[^"]+")\}', text):
                src_p = Path(json.loads(src_raw))
                dst_p = Path(json.loads(dst_raw))
                with Image.open(src_p) as im:
                    self.assertEqual(im.mode, "RGB")
                    w, h = im.size
                Image.new("RGB", (w * factor, h * factor), (80, 140, 200)).save(dst_p)

        with patch.object(hardware, "detect_gpus", return_value=(ampere,)), \
             patch.object(settings, "find_sd_cli", return_value=sd_cli), \
             patch.object(sdcpp, "binary_help", return_value=help_txt), \
             patch.object(sdcpp, "run", side_effect=fake_sdcpp_run):
            # Single x1 native enhance with RGBA alpha preservation + automatic VRAM OOM retry.
            out_x1 = kandinsky_sr.upscale(self.source, 1, 4, overlap=0.25, backend="auto", log=lambda _: None)
            self.assertEqual(len(calls), 2)
            self.assertIn("--disable-prefetch", calls[1])
            self.assertIn("enlarged = tile", scripts[0])
            self.assertIn("timestep = 0.05", scripts[0])
            self.assertIn("side = 1024", scripts[0])
            self.assertIn("stride = 768", scripts[0])
            with Image.open(out_x1) as im_x1:
                self.assertEqual(im_x1.size, (128, 96))
                self.assertEqual(im_x1.mode, "RGBA")
                self.assertEqual(im_x1.getpixel((10, 10))[3], 180)

            # Single-load multi-image batch at x4 -> ONE sd-cli DGL call for 2 images + ZIP archive.
            img2 = self.root / "second.jpg"
            Image.new("RGB", (64, 48), (10, 20, 30)).save(img2)
            calls.clear()
            scripts.clear()
            outputs, archive = kandinsky_sr.upscale_batch(
                [str(self.source), str(img2)], 4, 6, overlap=0.25, backend="sdcpp", log=lambda _: None
            )
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(outputs), 2)
            self.assertIn("timestep = 0.312", scripts[0])
            self.assertIn('mode = "bicubic"', scripts[0])
            self.assertIn("map(jobs, process = upscale_image", scripts[0])
            self.assertEqual(archive.suffix, ".zip")
            with zipfile.ZipFile(archive, "r") as zf:
                self.assertEqual(sorted(zf.namelist()), sorted(p.name for p in outputs))
            with Image.open(outputs[0]) as im0, Image.open(outputs[1]) as im1:
                self.assertEqual((im0.size, im0.mode), ((512, 384), "RGBA"))
                self.assertEqual((im1.size, im1.mode), ((256, 192), "RGB"))

        # Legacy Diffusers rejects x1 with a clear message recommending native GGUF Q8_0.
        with self.assertRaisesRegex(ValueError, "GGUF Q8_0"):
            kandinsky_sr.resolve_backend("diffusers", 1, sd_cli)

    def test_tile_estimation_and_sdcpp_progress_log_filtering(self):
        # 2048x1344 at x4 (overlap 0.25 -> side 256, stride 192) -> 11x7 = 77 tiles.
        self.assertEqual(kandinsky_sr.estimate_tiles((2048, 1344), 4, 0.25), (11, 7, 77))
        self.assertEqual(kandinsky_sr.estimate_tiles((1024, 1024), 2, 0.25), (3, 3, 9))
        self.assertEqual(kandinsky_sr.estimate_tiles((1024, 1024), 1, 0.25), (1, 1, 1))

        info = kandinsky_sr_tab.size_info(self.source, 4)
        self.assertIn("1 tile", info)

        lines: list[str] = []
        ticks = iter([10.0, 13.5, 17.0])
        logger = kandinsky_sr.make_sdcpp_progress_logger(lines.append, total_images=1, clock=lambda: next(ticks))
        for raw in (
            "[V] weight residency prepared params backend buffers --- residency.cpp:397",
            "[I] fold upscale_tile: 77 items --- executor.cpp:177",
            "[V] fold upscale_tile: item 1/77 --- executor.cpp:179",
            "[V] vae compute buffer size: 1548.00 MB(VRAM) on CUDA0 --- execution_engine.cpp:853",
            "[V] free compute buffer: 1548.00 MB(VRAM) on CUDA0 --- compute_workspace.cpp:390",
            "[I] vae_encode completed in 605.20 ms --- executor.cpp:22",
            "[I] sampling started: method=euler, steps=1 --- sampling.cpp:59",
            "  |==================================================| 1/1 -   1.60s/it\x1b[K",
            "[I] sample completed in 1.60 s --- executor.cpp:22",
            "[I] vae_decode completed in 1.24 s --- executor.cpp:22",
            "[V] fold upscale_tile: item 2/77 --- executor.cpp:179",
            "[E] some real error --- main.cpp:10",
        ):
            logger(raw)

        self.assertEqual(len(lines), 3)
        self.assertIn("Tile 1/77 (0%)", lines[0])
        self.assertIn("Tile 2/77 (1%) · 3.5s/tile · ETA ~4m 26s", lines[1])
        self.assertEqual(lines[2], "[E] some real error --- main.cpp:10")

    def _populate_flash_installed(self, *, with_taef1: bool = True):
        root = addons.root("kandinsky-sr")
        py = addons.python("kandinsky-sr")
        py.parent.mkdir(parents=True, exist_ok=True)
        py.write_bytes(b"py")
        fast_py = root / "source" / "src" / "kandinsky_image_sr" / "fast.py"
        fast_py.parent.mkdir(parents=True, exist_ok=True)
        fast_py.write_text("# stub\n", encoding="utf-8")
        for filename, size in artifacts.FLASH_BASE_FILES.items():
            dest = artifacts.flash_model_dir() / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as fh:
                sparse_truncate(fh, size)
        gguf_dest = artifacts.flash_gguf_path()
        gguf_dest.parent.mkdir(parents=True, exist_ok=True)
        with open(gguf_dest, "wb") as fh:
            sparse_truncate(fh, artifacts.FLASH_GGUF_SIZE)
        if with_taef1:
            for filename, size in artifacts.TAEF1_FILES.items():
                dest = artifacts.taef1_dir() / filename
                dest.parent.mkdir(parents=True, exist_ok=True)
                with open(dest, "wb") as fh:
                    sparse_truncate(fh, size)
        (root / "installed.json").write_text(
            json.dumps({
                "commit": artifacts.SOURCE_COMMIT,
                "flash_revision": artifacts.FLASH_REVISION,
                "flash_gguf_revision": artifacts.FLASH_GGUF_REVISION,
            }),
            encoding="utf-8",
        )

    def test_flash_2b_catalog_install_subprocess_and_macro_tiling(self):
        from scripts import maintenance

        self.assertIn("flash-gguf", [v for _, v in artifacts.CATALOG_VARIANTS])
        expected_dirs = maintenance._expected_model_dirs()
        self.assertIn(settings.model_repo_dir(artifacts.FLASH_REPO).name, expected_dirs)
        self.assertIn(settings.model_repo_dir(artifacts.FLASH_GGUF_REPO).name, expected_dirs)
        self.assertIn(settings.model_repo_dir(artifacts.TAEF1_REPO).name, expected_dirs)

        # Catalog install routes flash-gguf to setup_media.py kandinsky-sr --variant flash-gguf.
        with patch.object(model_catalog.JOB, "run", side_effect=lambda *_, **__: self._populate_flash_installed()) as run:
            model_catalog.install("addon:kandinsky-sr", variant="flash-gguf", log=lambda _: None)
        cmd_tail = [str(a) for a in run.call_args.args[0][-3:]]
        self.assertEqual(cmd_tail, ["kandinsky-sr", "--variant", "flash-gguf"])
        self.assertTrue(model_catalog.ready("addon:kandinsky-sr", "flash-gguf"))
        self.assertTrue(model_catalog.ready("addon:kandinsky-sr"))

        entries = {item.key: item for item in inventory.items()}
        self.assertIn("kandinsky_sr_flash", entries)
        self.assertIn(artifacts.flash_gguf_dir(), entries["kandinsky_sr_flash"].paths)

        # Auto backend selects flash when only Flash 2B is installed (even for x1 enhance!).
        self.assertEqual(kandinsky_sr.resolve_backend("auto", 1, None), "flash")
        self.assertEqual(kandinsky_sr.resolve_backend("flash", 4, None), "flash")

        # Offline subprocess invocation passes --flash, --flash-model-dir, --flash-weights, --taef1, --taef1-dir.
        def fake_flash_run(cmd, log, env=None):
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            self.assertEqual(env["TRANSFORMERS_OFFLINE"], "1")
            cmd_str = [str(c) for c in cmd]
            self.assertIn("--flash", cmd_str)
            self.assertIn("--taef1", cmd_str)
            self.assertEqual(cmd_str[cmd_str.index("--flash-weights") + 1], str(artifacts.flash_gguf_path()))
            self.assertEqual(cmd_str[cmd_str.index("--taef1-dir") + 1], str(artifacts.taef1_dir()))
            self.assertEqual(cmd_str[cmd_str.index("--upscale") + 1], "1")
            out_path = Path(cmd_str[cmd_str.index("--output") + 1])
            Image.new("RGBA", (128, 96), (30, 60, 90, 180)).save(out_path)

        job = LocalJob()
        with patch.object(kandinsky_sr, "JOB", job), \
             patch.object(job, "run", side_effect=fake_flash_run):
            out = kandinsky_sr.upscale(
                self.source, 1, 4, backend="flash", use_taef1=True, log=lambda _: None
            )
        self.assertTrue(out.is_file())
        self.assertIn("_kandinsky-sr2-flash-x1-", out.name)

        # Macro-tiling positions & blend mask cover 8192 px cleanly with flush end alignment and 1.0 outer borders.
        pos = run_kandinsky_sr._flash_macro_positions(2048, 1024, 32)
        self.assertEqual(pos[0], 0)
        self.assertEqual(pos[-1], 1024)
        self.assertEqual(len(pos), 3)
        mask = run_kandinsky_sr._flash_blend_mask(64, 64, fade_top=0, fade_bottom=16, fade_left=0, fade_right=16)
        self.assertEqual(mask.shape, (64, 64, 1))
        self.assertAlmostEqual(float(mask[0, 0, 0]), 1.0, places=5)
        self.assertGreater(float(mask[63, 63, 0]), 0.0)
        self.assertLess(float(mask[63, 63, 0]), 0.1)

    def test_native_sdcpp_batch_chunks_large_tile_counts_below_dgl_expression_limit(self):
        import re
        import zipfile
        from atelier import hardware
        from atelier.engine import sdcpp

        self._populate_gguf_installed()
        # 10 images of 2048x1344 at x4 (77 tiles each = 770 tiles total) -> chunks of 4 + 4 + 2 (<= 350 tiles each).
        specs = [(self.root / f"img_{i:02d}.png", (2048, 1344), (8192, 5376)) for i in range(10)]
        chunks = kandinsky_sr.chunk_sdcpp_specs(specs, scale=4, overlap=0.25)
        self.assertEqual([len(c) for c in chunks], [4, 4, 2])
        for c in chunks:
            self.assertLessEqual(
                sum(kandinsky_sr.estimate_tiles(s[1], 4, 0.25)[2] for s in c),
                kandinsky_sr.SDCPP_DGL_MAX_TILES_PER_RUN,
            )

        # Progress logger with image_offset keeps global Image X/10 numbering across chunks.
        prog_lines: list[str] = []
        ticks = iter([1.0, 2.5])
        logger = kandinsky_sr.make_sdcpp_progress_logger(
            prog_lines.append, total_images=10, image_offset=4, clock=lambda: next(ticks)
        )
        logger("[V] map upscale_image: item 1/4 --- executor.cpp:179")
        logger("[V] fold upscale_tile: item 1/77 --- executor.cpp:179")
        logger("[V] fold upscale_tile: item 2/77 --- executor.cpp:179")
        self.assertEqual(prog_lines[0], "Image 5/10…")
        self.assertTrue(prog_lines[1].startswith("Image 5/10 · Tile 1/77"))
        self.assertTrue(prog_lines[2].startswith("Image 5/10 · Tile 2/77"))

        # End-to-end chunked execution saves images progressively after each chunk and zips all outputs.
        batch_imgs = []
        for i in range(5):
            p = self.root / f"tile_img_{i}.png"
            Image.new("RGB", (64, 64), (10 + i * 20, 40, 80)).save(p)
            batch_imgs.append(str(p))

        ampere = hardware.Gpu(0, "RTX 3060", 12, "ampere", True, "8.6")
        sd_cli = self.root / "sd-cli"
        help_txt = "--script --auto-fit on|off --max-vram --max-ram --disable-prefetch --attn-type"
        chunk_job_counts: list[int] = []
        saved_before_chunk: list[int] = []
        logs: list[str] = []

        def fake_sdcpp_run(cmd, log=None, gpu_index=None, all_gpus=False):
            saved_before_chunk.append(len(list(settings.OUTPUT_DIR.glob("*.png"))))
            script_p = Path(cmd[cmd.index("--script") + 1])
            text = script_p.read_text(encoding="utf-8")
            pairs = re.findall(r'\{input = ("[^"]+"), output = ("[^"]+")\}', text)
            chunk_job_counts.append(len(pairs))
            for src_raw, dst_raw in pairs:
                src_p = Path(json.loads(src_raw))
                dst_p = Path(json.loads(dst_raw))
                with Image.open(src_p) as im:
                    w, h = im.size
                Image.new("RGB", (w * 2, h * 2), (90, 120, 150)).save(dst_p)

        with patch.object(kandinsky_sr, "SDCPP_DGL_MAX_TILES_PER_RUN", 2), \
             patch.object(hardware, "detect_gpus", return_value=(ampere,)), \
             patch.object(settings, "find_sd_cli", return_value=sd_cli), \
             patch.object(sdcpp, "binary_help", return_value=help_txt), \
             patch.object(sdcpp, "run", side_effect=fake_sdcpp_run):
            outputs, archive = kandinsky_sr.upscale_batch(
                batch_imgs, 2, 4, overlap=0.25, backend="sdcpp", log=logs.append
            )

        self.assertEqual(chunk_job_counts, [2, 2, 1])
        # Progressive persistence: chunk 1's 2 PNGs are already on disk before chunk 2 runs, etc.
        self.assertEqual(saved_before_chunk, [0, 2, 4])
        self.assertEqual(len(outputs), 5)
        self.assertTrue(any("split into 3 chunks" in line for line in logs))
        with zipfile.ZipFile(archive, "r") as zf:
            self.assertEqual(len(zf.namelist()), 5)

    def test_flash_2b_native_sdcpp_catalog_dgl_build_guard_and_batch(self):
        import re
        import zipfile
        from atelier import hardware, model_updates, transfers
        from atelier.engine import sdcpp
        from scripts import maintenance

        self.assertIn("flash-sdcpp", [v for _, v in artifacts.CATALOG_VARIANTS])
        expected_dirs = maintenance._expected_model_dirs()
        self.assertIn(settings.model_repo_dir(artifacts.FLASH_CONVROT_REPO).name, expected_dirs)
        entries = {item.key: item for item in inventory.items()}
        self.assertIn("kandinsky_sr_flash_native", entries)
        self.assertEqual(entries["kandinsky_sr_flash_native"].paths, [artifacts.flash_native_dir()])

        # Download via catalog installs INT8 ConvRot + shared FLUX VAE; a second run reuses existing VAE.
        downloaded: list[tuple[str, str]] = []

        def _fake_download(repo_id, filename, revision=None, local_dir=None, **_):
            downloaded.append((repo_id, filename))
            dest = Path(local_dir) / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            size = (
                artifacts.FLASH_CONVROT_SIZE
                if repo_id == artifacts.FLASH_CONVROT_REPO
                else artifacts.GGUF_FILES[filename]
            )
            with open(dest, "wb") as fh:
                sparse_truncate(fh, size)
            return str(dest)

        with patch.object(transfers, "hf_hub_download", side_effect=_fake_download):
            model_catalog.install("addon:kandinsky-sr", variant="flash-sdcpp", log=lambda _: None)

        self.assertEqual(
            downloaded,
            [
                (artifacts.FLASH_CONVROT_REPO, artifacts.FLASH_CONVROT_FILE),
                (artifacts.GGUF_REPO, artifacts.GGUF_VAE_FILE),
            ],
        )
        self.assertTrue(artifacts.flash_native_ready())
        self.assertTrue(model_catalog.ready("addon:kandinsky-sr", "flash-sdcpp"))
        self.assertTrue(model_catalog.ready("addon:kandinsky-sr"))
        discovered = {Path(item["path"]) for item in model_updates.discover()}
        self.assertIn(artifacts.flash_native_dit_path().resolve(), discovered)

        # Build guard rejects sd.cpp < 1281 and allows 1281+.
        sd_cli = self.root / "sd-cli"
        help_txt = "--script --auto-fit on|off --max-vram --max-ram --disable-prefetch --segmented-compute"
        with patch.object(sdcpp, "binary_help", return_value=help_txt), \
             patch.object(sdcpp, "engine_build_number", return_value=1280):
            with self.assertRaisesRegex(sdcpp.EngineError, "1281"):
                kandinsky_sr.resolve_backend("flash-sdcpp", 1, sd_cli)
            with self.assertRaisesRegex(sdcpp.EngineError, "1281"):
                kandinsky_sr.resolve_backend("auto", 2, sd_cli)

        with patch.object(sdcpp, "binary_help", return_value=help_txt), \
             patch.object(sdcpp, "engine_build_number", return_value=1294):
            self.assertEqual(kandinsky_sr.resolve_backend("flash-sdcpp", 1, sd_cli), "flash-sdcpp")
            self.assertEqual(kandinsky_sr.resolve_backend("auto", 2, sd_cli), "flash-sdcpp")

        # DGL script matches PR #2678: 496-px pad_indices, tiled VAE, wavelet lowpass, scale=1 direct ref.
        dgl_x1 = kandinsky_sr.build_sdcpp_flash_dgl_script(
            dit_path=artifacts.flash_native_dit_path(),
            vae_path=artifacts.gguf_vae_path(),
            jobs=[(self.root / "a.png", self.root / "a_out.png")],
            scale=1,
            timestep=0.05,
            overlap=0.25,
        )
        self.assertIn("aligned + 496 - math::min(aligned, 496)", dgl_x1)
        self.assertIn("tiling(tile_size_w = 1024, tile_size_h = 1024, target_overlap = vae_overlap)", dgl_x1)
        self.assertIn("fold([1, 2, 4, 8, 16], delta, process = lowpass)", dgl_x1)
        self.assertIn("ref = input", dgl_x1)
        self.assertNotIn('mode = "bicubic"', dgl_x1)

        # End-to-end single x1 (preserving alpha) + chunked batch x2 with --segmented-compute.
        ampere = hardware.Gpu(0, "RTX 3060", 12, "ampere", True, "8.6")
        prefs = settings.load_prefs()
        prefs["segmented_compute"] = "on"
        settings.save_prefs(prefs)

        seen_cmds: list[list[str]] = []
        chunk_sizes: list[int] = []

        def _fake_run(cmd, log=None, gpu_index=None, all_gpus=False):
            seen_cmds.append(list(cmd))
            script_p = Path(cmd[cmd.index("--script") + 1])
            text = script_p.read_text(encoding="utf-8")
            pairs = re.findall(r'\{input = ("[^"]+"), output = ("[^"]+")\}', text)
            chunk_sizes.append(len(pairs))
            factor_m = re.search(r"factor = (\d+)", text)
            factor = int(factor_m.group(1))
            for src_raw, dst_raw in pairs:
                src_p = Path(json.loads(src_raw))
                dst_p = Path(json.loads(dst_raw))
                with Image.open(src_p) as im:
                    w, h = im.size
                Image.new("RGB", (w * factor, h * factor), (80, 120, 160)).save(dst_p)

        with patch.object(hardware, "detect_gpus", return_value=(ampere,)), \
             patch.object(settings, "find_sd_cli", return_value=sd_cli), \
             patch.object(sdcpp, "binary_help", return_value=help_txt), \
             patch.object(sdcpp, "engine_build_number", return_value=1294), \
             patch.object(sdcpp, "run", side_effect=_fake_run):
            out_x1 = kandinsky_sr.upscale(self.source, 1, 4, backend="flash-sdcpp", log=lambda _: None)
            self.assertTrue(out_x1.is_file())
            self.assertIn("_kandinsky-sr2-flash-x1-", out_x1.name)
            with Image.open(out_x1) as im:
                self.assertEqual((im.size, im.mode), ((128, 96), "RGBA"))
            self.assertIn("--segmented-compute", seen_cmds[0])
            self.assertEqual(seen_cmds[0][seen_cmds[0].index("--segmented-compute") + 1], "on")

            batch_imgs = []
            for i in range(3):
                p = self.root / f"flash_batch_{i}.png"
                Image.new("RGB", (64, 48), (20 * i, 50, 100)).save(p)
                batch_imgs.append(str(p))

            chunk_sizes.clear()
            with patch.object(kandinsky_sr, "FLASH_SDCPP_MAX_IMAGES_PER_RUN", 2):
                outputs, archive = kandinsky_sr.upscale_batch(
                    batch_imgs, 2, 4, backend="flash-sdcpp", log=lambda _: None
                )
            self.assertEqual(chunk_sizes, [2, 1])
            self.assertEqual(len(outputs), 3)
            with zipfile.ZipFile(archive, "r") as zf:
                self.assertEqual(len(zf.namelist()), 3)


if __name__ == "__main__":
    unittest.main()
