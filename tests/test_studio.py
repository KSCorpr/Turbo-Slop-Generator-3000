"""Release gates for history, startup work and the shared inference queue."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

from PIL import Image
import gradio as gr

from atelier import history, inventory, registry, settings
from atelier.ui import widgets


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "outputs"
        self.output.mkdir()
        for key, value in {"OUTPUT_DIR": self.output, "TMP_DIR": self.root / "tmp"}.items():
            mock = patch.object(settings, key, value)
            mock.start()
            self.addCleanup(mock.stop)

    def image(self, name="image.png", size=(20, 10)):
        path = self.output / name
        Image.new("RGBA", size, (100, 40, 20, 128)).save(path)
        return path

    def test_pagination_is_bounded_and_newest_first(self):
        for i in range(31):
            path = self.image(f"image-{i:02d}.png")
            os.utime(path, ns=(1000 + i, 1000 + i))
        entries, total, page = history.page()
        self.assertEqual((len(entries), total, page), (24, 31, 1))
        self.assertEqual(entries[0].name, "image-30.png")
        self.assertEqual(len(history.page(number=2)[0]), 7)
        self.assertEqual(history.page(number=200)[2], 2)
        self.assertEqual(history.page("IMAGE-30")[1], 1)
        self.assertEqual(history.page("absent")[1:], (0, 1))

    def test_new_and_deleted_files_invalidate_the_snapshot(self):
        # Windows can report an unchanged directory timestamp after a write.
        # Reproduce that deterministically without waiting for a cache TTL.
        stamp = self.output.stat()
        with patch("time.monotonic", return_value=100):
            self.assertEqual(history.page()[1], 0)
            path = self.image()
            os.utime(self.output, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            self.assertEqual(history.page()[1], 1)
            path.unlink()
            os.utime(self.output, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            self.assertEqual(history.page()[1], 0)

    def test_replaced_image_invalidates_its_thumbnail(self):
        path = self.image()
        with patch("time.monotonic", return_value=100):
            original = history.page()[0][0]
            old_thumb = history.thumbnail(original)
            self.image(size=(80, 40))
            os.utime(path, ns=(original.modified_ns, original.modified_ns))
            replacement = history.page()[0][0]
            new_thumb = history.thumbnail(replacement)
        self.assertNotEqual(old_thumb, new_thumb)
        with Image.open(new_thumb) as image:
            self.assertEqual(image.size, (80, 40))

    def test_thumbnail_keeps_alpha_and_does_not_modify_original(self):
        path = self.image("été & portrait.png", (1600, 800))
        before = hashlib.sha256(path.read_bytes()).digest()
        entry = history.page()[0][0]
        thumb = history.thumbnail(entry)
        with Image.open(thumb) as im:
            self.assertEqual(im.size, (448, 224))
            self.assertEqual(im.mode, "RGBA")
            self.assertEqual(im.getpixel((10, 10))[3], 128)
        self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), before)
        with patch.object(Image, "open", side_effect=AssertionError("cached thumbnail decoded again")):
            self.assertEqual(history.thumbnail(entry), thumb)

    def test_corrupt_image_is_skipped_without_breaking_the_page(self):
        (self.output / "broken.png").write_bytes(b"not an image")
        self.assertIsNone(history.thumbnail(history.page()[0][0]))

    def test_paths_cannot_escape_outputs(self):
        for name in ("../private.png", "/tmp/image.png", "sub/image.png", "", "image.txt"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                history.resolve(name)

    def test_symlink_cannot_expose_external_image_or_metadata(self):
        outside = self.root / "private.png"
        Image.new("RGB", (5, 5)).save(outside)
        try:
            (self.output / "link.png").symlink_to(outside)
        except OSError:
            self.skipTest("Creating symlinks needs a Windows privilege")
        self.assertEqual(history.page()[1], 0)
        with self.assertRaises(ValueError):
            history.resolve("link.png")
        path = self.image()
        secret = self.root / "secret.txt"
        secret.write_text("secret")
        path.with_suffix(".txt").symlink_to(secret)
        self.assertNotIn("text", history.details(path.name))

    def test_legacy_sidecars_recover_multiline_prompt_and_model(self):
        path = self.image()
        path.with_suffix(".txt").write_text(
            "First line\nSecond line\nNegative prompt: blur\nModel: Flux (flux2-klein-9b)\nSteps: 4", encoding="utf-8")
        data = history.details(path.name)
        self.assertEqual(data["prompt"], "First line\nSecond line")
        self.assertEqual(data["model_id"], "flux2-klein-9b")

    def test_json_metadata_takes_precedence_over_legacy_text(self):
        path = self.image()
        path.with_suffix(".txt").write_text("Old prompt", encoding="utf-8")
        path.with_suffix(".json").write_text(json.dumps({"prompt": "New prompt", "seed": 42}))
        self.assertEqual(history.details(path.name)["prompt"], "New prompt")
        path.with_suffix(".json").write_text("invalid")
        self.assertEqual(history.details(path.name)["prompt"], "Old prompt")

    def test_pruning_only_deletes_disposable_thumbnails(self):
        original = self.image()
        cache = settings.TMP_DIR / "history-thumbnails"
        cache.mkdir(parents=True)
        for i in range(6):
            (cache / f"{i}.png").write_bytes(b"cache")
        history.prune_thumbnails(keep=2)
        self.assertEqual(len(list(cache.glob("*.png"))), 2)
        self.assertTrue(original.is_file())


class PreferencesTests(unittest.TestCase):
    def test_cached_reads_are_isolated_and_notice_external_edits(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prefs.json"
            with patch.object(settings, "PREFS_FILE", path):
                path.write_text('{"flags":{"vae_tiling":false}}')
                first = settings.load_prefs()
                first["flags"]["vae_tiling"] = True
                self.assertFalse(settings.load_prefs()["flags"]["vae_tiling"])
                path.write_text('{"theme":"dark"}')
                self.assertEqual(settings.load_prefs()["theme"], "dark")

    def test_malformed_prefs_fall_back_without_writing_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prefs.json"
            with patch.object(settings, "PREFS_FILE", path), patch.object(settings, "ensure_dirs") as ensure:
                for raw in ("[]", "null", "1", "bad json"):
                    path.write_text(raw)
                    self.assertEqual(settings.load_prefs(), settings.DEFAULT_PREFS)
                ensure.assert_not_called()


class InventoryTests(unittest.TestCase):
    def test_scandir_counts_nested_files_without_following_cycles(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "nested").mkdir()
            (root / "one").write_bytes(b"123")
            (root / "nested" / "two").write_bytes(b"45")
            try:
                (root / "nested" / "loop").symlink_to(root, target_is_directory=True)
            except OSError:
                pass
            self.assertEqual(inventory.path_size(root), 5)
            self.assertEqual(inventory.path_size(root / "gone"), 0)


class WorkerCleanupTests(unittest.TestCase):
    def test_a_failing_log_consumer_does_not_leave_an_engine_process_running(self):
        from atelier.engine import sdcpp, tools
        real_popen = subprocess.Popen
        cmd = [sys.executable, "-u", "-c", "import time; print('ready'); time.sleep(30)"]
        for runner in (sdcpp, tools):
            with self.subTest(runner=runner.__name__):
                children = []

                def launch(*args, **kwargs):
                    proc = real_popen(*args, **kwargs)
                    children.append(proc)
                    return proc

                def log(line):
                    if line == "ready":
                        raise RuntimeError("output consumer failed")

                with patch.object(subprocess, "Popen", side_effect=launch):
                    with self.assertRaisesRegex(RuntimeError, "output consumer failed"):
                        if runner is sdcpp:
                            sdcpp.run(cmd, log=log)
                        else:
                            tools._run_tool(cmd, log=log, err_msg="test")
                self.assertEqual(len(children), 1)
                self.assertIsNotNone(children[0].poll())
                self.assertTrue(children[0].stdout.closed)
                self.assertNotIn(children[0], runner._ACTIVE)


class StudioWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app
        with patch("atelier.ui.manage_tab._choices_and_summary", side_effect=AssertionError("startup disk scan")), \
             patch("atelier.ui.manage_tab._move_choices", side_effect=AssertionError("startup move scan")), \
             patch("atelier.history.scan", side_effect=AssertionError("startup history scan")):
            cls.demo = app.build_app()

    def test_root_navigation_is_five_visible_workspaces(self):
        nav = next(b for b in self.demo.blocks.values() if b.elem_id == "studio-nav")
        self.assertEqual([b.id for b in nav.children],
                         ["create", "tools", "history", "models", "system"])

    def test_retired_models_and_toolkit_enlargement_tabs_are_absent(self):
        tabs = [b for b in self.demo.blocks.values() if isinstance(b, gr.Tab)]
        self.assertFalse(any("Ming" in tab.label or
                             ("H3" in tab.label and tab.id not in ("minimax-h3-image", "minimax-h3-video"))
                             for tab in tabs))
        toolkit = next(tab for tab in tabs if tab.id == "toolkit")
        children = next(block for block in toolkit.children if isinstance(block, gr.Tabs))
        self.assertEqual([tab.id for tab in children.children],
                         ["describe", "depth", "bg", "sam"])
        tools_tab = next(tab for tab in tabs if tab.id == "tools")
        tool_nav = next(block for block in tools_tab.children if isinstance(block, gr.Tabs))
        self.assertEqual(
            [tab.id for tab in tool_nav.children if isinstance(tab, gr.Tab)],
            ["toolkit", "pbr", "png-style", "minimax-h3-video", "ltx-2.5-video", "threed", "kandinsky-sr"],
        )
        model_nav = next(b for b in self.demo.blocks.values() if b.elem_id == "model-nav")
        self.assertEqual(
            [tab.id for tab in model_nav.children if isinstance(tab, gr.Tab)],
            ["flux2-klein-9b", "qwen-image-2.1-turbo", "minimax-h3-image", "moss-image-sft", "krea2"],
        )
        krea2_nav = next(b for b in self.demo.blocks.values() if b.elem_id == "krea2-nav")
        self.assertEqual(
            [tab.id for tab in krea2_nav.children if isinstance(tab, gr.Tab)],
            ["krea2-turbo", "krea2-realism"],
        )
        send_fn = next(fn for fn in self.demo.fns.values() if getattr(fn.fn, "__name__", "") == "send_prompt")
        res = send_fn.fn("portrait", "krea2-realism")
        self.assertEqual(res[0].selected, "create")
        self.assertEqual(res[1].selected, "krea2")
        self.assertEqual(res[2].selected, "krea2-realism")

    def test_removed_features_have_no_tabs_controls_callbacks_or_catalog_entries(self):
        from atelier import model_catalog
        tabs = {b.id for b in self.demo.blocks.values() if isinstance(b, gr.Tab)}
        self.assertTrue({"flux3-klein", "z-image-turbo", "multiview", "svg", "layers", "face",
                         "adetailer", "creative", "ltx25", "vintage-restore", "saul-bass-poster",
                         "unlimited-svg", "seedvr2", "fastwan-video",
                         "ideogram-4.6-dev", "moss-image-kromoss", "moss-image-juggernaut-turbo"}.isdisjoint(tabs))
        self.assertEqual({m.id for m in registry.load_base_models({})},
                         {"flux2-klein-9b", "qwen-image-2.1-turbo", "moss-image-sft",
                          "fibo2-dev", "fibo2-edit-turbo",
                          "krea2-turbo", "krea2-realism", "minimax-h3-image"})
        for package in ("image:flux3-klein", "image:z-image-turbo", "image:ideogram-4.6-dev",
                        "image:moss-image-kromoss", "image:moss-image-juggernaut-turbo", "kromoss:dmd2",
                        "tool:enhance", "tool:face",
                        "tool:upscale", "tool:adetailer", "tool:clip", "addon:qwen-layered",
                        "addon:svg", "addon:hivg", "addon:omnisvg", "taesd:taef1",
                        "splat:idol", "splat:idol-turbo", "video:ltx"):
            self.assertIsNone(model_catalog.get(package), package)
            self.assertFalse(model_catalog.ready(package), package)
            with self.assertRaises(ValueError):
                model_catalog.install(package)
        names = {getattr(f.fn, "__name__", "") for f in self.demo.fns.values()}
        self.assertTrue({"_enhance", "do_face", "do_adetailer", "do_creative", "do_layers",
                         "run_views", "run_svg", "recover_svg", "run_ltx", "_civitai_import"}.isdisjoint(names))
        for block in self.demo.blocks.values():
            label = getattr(block, "label", "") or ""
            self.assertNotIn("Prompt improver", label)
            self.assertNotIn("Enhance prompt", label)
            self.assertNotIn("Civitai", label)
            self.assertNotEqual(getattr(block, "value", None), "Send original to upscale")
            if isinstance(block, gr.Dropdown) and label == "📤 Send the selection to the Toolkit":
                self.assertEqual({v for _, v in block.choices}, {"depth", "bg", "sam"})

    def test_editing_controls_are_connected_to_generation(self):
        def generation_inputs(model_id):
            tab = next(b for b in self.demo.blocks.values() if isinstance(b, gr.Tab) and b.id == model_id)

            def belongs(block):
                while block is not None:
                    if block is tab:
                        return True
                    block = block.parent
                return False

            function = next(fn for fn in self.demo.fns.values()
                            if getattr(fn.fn, "__name__", "") == "do_generate"
                            and any(belongs(block) for block in fn.inputs))
            return function.inputs

        for model in ("qwen-image-2.1-turbo", "flux2-klein-9b"):
            with self.subTest(model=model):
                inputs = generation_inputs(model)
                reference_labels = {block.label for block in inputs if isinstance(block, gr.Image)}
                self.assertTrue({"Image to edit", "Reference 2 (optional)", "Reference 3 (optional)"}.issubset(reference_labels))
                self.assertTrue(any(isinstance(block, gr.Slider) and "Centred outpaint" in block.label for block in inputs))
        krea_inputs = generation_inputs("krea2-turbo")
        self.assertTrue(any(isinstance(block, gr.Checkbox) and "Edit mode" in block.label for block in krea_inputs))

    def test_every_inference_entry_uses_the_same_gpu_slot(self):
        names = {"do_generate", "run", "do_png_style", "do_h3_video",
                 "install_h3_video", "do_ltx_video", "install_ltx_video",
                 "run_upscale", "install_ksr", "install_ksr_flash_native", "install_ksr_flash",
                 "generate_pbr_stream", "_install_tatami", "_install_ai",
                 "install_comfyui", "start_comfyui",
                 "do_generate3d", "do_depth", "do_bg", "install_bg_variant",
                 "do_describe", "_do_bench", "_on_click",
                 "install_sam2", "handler", "deleter", "install_catalog_package", "consolidate_catalog_weights"}
        found = [fn for fn in self.demo.fns.values() if getattr(fn.fn, "__name__", "") in names]
        self.assertGreaterEqual(len(found), 24)
        for fn in found:
            self.assertEqual(fn.concurrency_id, widgets.GPU_QUEUE["concurrency_id"], fn.name)
            self.assertEqual(fn.concurrency_limit, 1, fn.name)

    def test_xanax_tab_removed_and_its_system_prompt_is_a_preset_for_all_image_models(self):
        from atelier import styles

        tab_labels = {getattr(b, "label", None) for b in self.demo.blocks.values() if isinstance(b, gr.Tab)}
        self.assertNotIn("Xanax", tab_labels)
        self.assertNotIn("💊 Xanax", tab_labels)

        preset_name = "💊 Xanax — Provincial France 1995-2005 (amateur snapshot)"
        self.assertIn(preset_name, styles.list_styles())
        self.assertIn("cheap low-end consumer point-and-shoot camera", styles.get_style(preset_name))
        self.assertIn("no post-processing", styles.get_style(preset_name))

        image_tab_models = [
            m for m in registry.load_base_models(settings.load_prefs())
            if not m.family.startswith("fibo2")
        ]
        preset_menus = [
            b for b in self.demo.blocks.values()
            if isinstance(b, gr.Dropdown) and b.label == "Saved presets"
        ]
        self.assertEqual(len(preset_menus), len(image_tab_models))
        for menu in preset_menus:
            values = [v for _, v in menu.choices] if menu.choices and isinstance(menu.choices[0], tuple) else list(menu.choices)
            self.assertIn(preset_name, values)

    def test_style_choices_are_lazy_but_available_on_open(self):
        image_tab_models = [
            m for m in registry.load_base_models(settings.load_prefs())
            if not m.family.startswith("fibo2")
        ]
        functions = [fn for fn in self.demo.fns.values() if getattr(fn.fn, "__name__", "") == "load_style_choices"]
        self.assertEqual(len(functions), len(image_tab_models))
        for fn in functions:
            self.assertEqual(fn.outputs[0].choices, [])
            self.assertEqual(fn.outputs[1].choices, [])
            photo, art, loaded = fn.fn(False)
            self.assertGreater(len(photo["choices"]) + len(art["choices"]), 500)
            self.assertTrue(loaded)
            self.assertNotIn("choices", fn.fn(True)[0])

    def test_unified_catalog_switches_image_weights_and_tool_controls_without_network(self):
        from atelier import model_store
        select = next(fn.fn for fn in self.demo.fns.values()
                      if getattr(fn.fn,"__name__","") == "select_package")
        with patch.object(model_store,"digest",side_effect=AssertionError("startup weight hash")), \
             patch("huggingface_hub.HfApi.model_info",side_effect=AssertionError("automatic network request")):
            flux=select("image:flux2-klein-9b")
            qwen=select("image:qwen-image-2.1-turbo")
            sam=select("addon:sam2")
        self.assertTrue(flux[0]["visible"])
        self.assertNotEqual(flux[4]["choices"],qwen[4]["choices"])
        self.assertFalse(sam[0]["visible"])
        self.assertTrue(sam[1]["visible"])
        self.assertFalse(sam[3]["visible"])
        self.assertIn("SAM 2.1",sam[6])
        self.assertFalse(sam[7]["visible"])

    def test_transfers_are_direct_and_do_not_wait_for_the_gpu_queue(self):
        image_tab_models = [
            m for m in registry.load_base_models(settings.load_prefs())
            if not m.family.startswith("fibo2")
        ]
        functions = [fn for fn in self.demo.fns.values()
                     if getattr(fn.fn, "__name__", "") == "transfer_image"]
        self.assertEqual(len(functions), 2 * len(image_tab_models))
        for fn in functions:
            self.assertFalse(fn.queue)
            self.assertTrue(any(event in ("click", "input") for _, event in fn.targets))

    def test_payload_stays_below_2_mb(self):
        # Measure the UTF-8 payload served to the browser, including schemas.
        from gradio.routes import App
        from starlette.testclient import TestClient

        with TestClient(App.create_app(self.demo)) as client:
            response = client.get("/config")
        self.assertEqual(response.status_code, 200)
        self.assertLess(len(response.content), 2_000_000)



if __name__ == "__main__":
    unittest.main()
