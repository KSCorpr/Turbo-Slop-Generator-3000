"""Verify Kandinsky 6.0 VSR 2.0 catalog registration, installer, engine wrapper, and UI."""
from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import gradio as gr
from PIL import Image

from atelier import addons, inventory, model_catalog, settings, vsr2 as artifacts
from atelier.engine import vsr2
from atelier.ui import vsr2_tab
from scripts import setup_media


class KandinskyVSR2Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(settings, "ROOT", self.root))
        self.stack.enter_context(patch.object(settings, "TMP_DIR", self.root / "tmp"))
        self.stack.enter_context(patch.object(settings, "OUTPUT_DIR", self.root / "outputs"))
        (self.root / "outputs").mkdir()
        self.source_img = self.root / "frame.png"
        Image.new("RGBA", (320, 180), (40, 120, 200, 255)).save(self.source_img)
        self.source_vid = self.root / "clip.mp4"
        self.source_vid.write_bytes(b"fake-mp4")

    def _populate_installed(self):
        root = addons.root("vsr2")
        py = addons.python("vsr2")
        py.parent.mkdir(parents=True, exist_ok=True)
        py.write_bytes(b"py")
        for filename, size in artifacts.FILES.items():
            dest = artifacts.model_dir() / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as fh:
                fh.truncate(size)
        (root / "installed.json").write_text(
            json.dumps({"revision": artifacts.MODEL_REVISION, "pipeline": "Kandinsky6SRPipeline"}),
            encoding="utf-8",
        )

    def test_catalog_inventory_and_setup_media(self):
        self.assertEqual(
            [key for _, key in model_catalog.choices("Video & 3D", "VSR")],
            ["addon:vsr2"],
        )
        self.assertFalse(model_catalog.ready("addon:vsr2"))
        with patch.object(model_catalog.JOB, "run", side_effect=lambda *_, **__: self._populate_installed()) as run:
            model_catalog.install("addon:vsr2", log=lambda _: None)
        self.assertEqual(run.call_args.args[0][-1], "vsr2")

        entries = {item.key: item for item in inventory.items()}
        self.assertEqual(entries["vsr2_models"].paths, [artifacts.model_dir()])
        self.assertNotIn(artifacts.model_dir(), entries["engine_vsr2"].paths)

        py = addons.python("vsr2")

        def fake_download(repo_id, filename, revision, local_dir):
            self.assertEqual(repo_id, artifacts.MODEL_REPO)
            self.assertEqual(revision, artifacts.MODEL_REVISION)
            dest = Path(local_dir) / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as fh:
                fh.truncate(artifacts.FILES[filename])
            return str(dest)

        with patch.object(setup_media, "environment", return_value=py), \
             patch.object(setup_media, "pip") as pip_mock, \
             patch.object(setup_media, "run") as run_mock, \
             patch.object(artifacts.transfers, "hf_hub_download", side_effect=fake_download):
            setup_media.main(["vsr2"])

        self.assertTrue(artifacts.ready())
        self.assertIn("--probe", [str(a) for a in run_mock.call_args.args])
        self.assertTrue(any(artifacts.DIFFUSERS_SPEC in str(c) for c in pip_mock.call_args_list))

    def test_validation_and_target_sizes(self):
        self.assertEqual(vsr2.target_size((320, 180), 2), (640, 360))
        self.assertEqual(vsr2.target_size((320, 180), 2.25), (720, 405))
        self.assertEqual(vsr2.target_size((320, 180), 4), (1280, 720))
        with self.assertRaises(ValueError):
            vsr2.validate_controls(3, 2, 0.7, 0.2, "auto", "auto")
        with self.assertRaises(ValueError):
            vsr2.validate_controls(2, 0, 0.7, 0.2, "auto", "auto")

    def test_upscale_image_and_video_muxes_audio_offline(self):
        self._populate_installed()

        def fake_img_run(cmd, log, env=None):
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            out = Path(cmd[cmd.index("--output") + 1])
            Image.new("RGB", (640, 360), (20, 40, 60)).save(out)

        with patch.object(vsr2.JOB, "run", side_effect=fake_img_run):
            out_img = vsr2.upscale(self.source_img, scale=2, steps=2)
        self.assertTrue(out_img.is_file())
        with Image.open(out_img) as rendered:
            self.assertEqual(rendered.size, (640, 360))

        calls: list[list[str]] = []

        def fake_vid_run(cmd, log, env=None):
            calls.append([str(c) for c in cmd])
            if "--output" in cmd:
                Path(cmd[cmd.index("--output") + 1]).write_bytes(b"upscaled-video")
            elif str(cmd[0]).endswith("ffmpeg") or "ffmpeg" in str(cmd[0]).lower():
                Path(cmd[-1]).write_bytes(b"muxed-video")

        with patch.object(vsr2, "source_dimensions", return_value=(480, 270)), \
             patch.object(vsr2.video, "_ffmpeg_exe", return_value="ffmpeg"), \
             patch.object(vsr2.JOB, "run", side_effect=fake_vid_run):
            out_vid = vsr2.upscale(self.source_vid, scale=2.25, steps=2, memory_mode="sequential")
        self.assertTrue(out_vid.is_file())
        self.assertEqual(out_vid.suffix, ".mp4")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][calls[0].index("--scale") + 1], "2.25")
        self.assertEqual(calls[0][calls[0].index("--memory-mode") + 1], "sequential")
        self.assertIn("-map", calls[1])

    def test_ui_tab_renders_flat_with_zero_accordions(self):
        with gr.Blocks() as demo:
            vsr2_tab.build_vsr2_tab()
        self.addCleanup(demo.close)
        acc = [b for b in demo.blocks.values() if isinstance(b, gr.Accordion)]
        self.assertEqual(acc, [])


if __name__ == "__main__":
    unittest.main()
