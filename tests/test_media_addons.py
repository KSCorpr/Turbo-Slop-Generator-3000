"""Media integration gates: validation, cancellation and output handling."""
from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from atelier import addons, settings
from atelier.engine import seedvr2
from atelier.engine.local_jobs import LocalJob


class CommandTests(unittest.TestCase):
    def test_seed_presets_bound_video_memory_and_disable_noise_injection(self):
        for key in addons.SEED_MODELS:
            cmd = seedvr2.build_command(Path("in file.mp4"), Path("out.mp4"), key,
                                        1080, is_video=True)
            self.assertEqual(cmd[cmd.index("--batch_size") + 1], "5")
            self.assertEqual(cmd[cmd.index("--chunk_size") + 1], "33")
            self.assertIn("--vae_decode_tiled", cmd)
            self.assertEqual(cmd[cmd.index("--input_noise_scale") + 1], "0")
            self.assertNotIn("--cuda_device", cmd)  # mapping comes from child env
        with self.assertRaises(ValueError):
            seedvr2.build_command(Path("in.png"), Path("out.png"), "../model", 1080, is_video=False)


class SeedInputTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.output = self.root / "result.png"
        self.scratch = self.root / "scratch"
        self.scratch.mkdir()
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.job = LocalJob()
        self.stack.enter_context(patch.object(seedvr2, "JOB", self.job))
        self.stack.enter_context(patch.object(settings, "TMP_DIR", self.scratch))
        self.stack.enter_context(patch.object(addons, "ready", return_value=True))
        self.stack.enter_context(patch.object(addons, "root", return_value=self.root))
        self.stack.enter_context(patch.object(seedvr2.sdcpp, "unique_output", return_value=self.output))

    def test_unicode_jpeg_and_transparent_png_are_snapshotted_without_recompression(self):
        for extension, mode in ((".jpg", "RGB"), (".PNG", "RGBA")):
            with self.subTest(extension=extension):
                source = self.root / ("Abandoned_concrete_str…_é_日本" + extension)
                Image.new(mode, (53, 37), (17, 92, 154, 80) if mode == "RGBA"
                          else (17, 92, 154)).save(source)
                original = source.read_bytes()
                seen = []

                def run(command, log, **kwargs):
                    staged = Path(command[3])
                    target = Path(command[command.index("--output") + 1])
                    self.assertTrue(staged.name.isascii())
                    self.assertTrue(target.name.isascii())
                    self.assertEqual(staged.read_bytes(), original)
                    self.assertNotEqual(staged, source)
                    seen.append(staged)
                    with Image.open(staged) as image:
                        image.save(target)

                with patch.object(self.job, "run", side_effect=run):
                    result = seedvr2.restore(source, log=lambda line: None)
                self.assertEqual(result, self.output)
                self.assertEqual(source.read_bytes(), original)
                with Image.open(result) as image:
                    self.assertEqual(image.size, (53, 37))
                    self.assertEqual(image.mode, mode)
                    if mode == "RGBA":
                        self.assertEqual(image.getpixel((0, 0))[3], 80)
                self.assertFalse(seen[0].exists())
                self.assertEqual(list(self.scratch.iterdir()), [])

    def test_failure_and_cancellation_clean_up_snapshot_and_publish_no_output(self):
        source = self.root / "entrée…jpg.jpg"
        Image.new("RGB", (16, 16)).save(source)
        for cancel in (False, True):
            with self.subTest(cancel=cancel):
                def run(command, log, **kwargs):
                    self.assertTrue(Path(command[3]).is_file())
                    if cancel:
                        self.job.cancel()
                        self.job.check()
                    raise RuntimeError("engine failed")

                with patch.object(self.job, "run", side_effect=run):
                    with self.assertRaisesRegex(RuntimeError, "cancelled" if cancel else "engine failed"):
                        seedvr2.restore(source, log=lambda line: None)
                self.assertFalse(self.output.exists())
                self.assertTrue(source.exists())
                self.assertEqual(list(self.scratch.iterdir()), [])

    def test_video_audio_uses_snapshot_even_if_cached_upload_disappears(self):
        source = self.root / "vidéo…mp4.mp4"
        source.write_bytes(b"original video and audio")
        self.output = self.root / "result.mp4"
        binary = self.root / "ffmpeg-bundled"
        binary.write_bytes(b"executable")
        commands = []

        def run(command, log, **kwargs):
            commands.append(command)
            if len(commands) == 1:
                staged = Path(command[3])
                self.assertEqual(staged.read_bytes(), b"original video and audio")
                source.unlink()  # mimic Gradio evicting its cached upload
                Path(command[command.index("--output") + 1]).write_bytes(b"restored video")
            else:
                audio = Path(command[command.index("-i", command.index("-i") + 1) + 1])
                self.assertEqual(audio.read_bytes(), b"original video and audio")
                self.assertTrue(audio.name.isascii())
                self.assertEqual(command[command.index("-c:v") + 1], "copy")
                Path(command[-1]).write_bytes(b"restored video with audio")

        with patch.object(seedvr2.sdcpp, "unique_output", return_value=self.output), \
             patch.object(seedvr2.video, "_ffmpeg_exe", return_value=str(binary)), \
             patch.object(self.job, "run", side_effect=run):
            result = seedvr2.restore(source, log=lambda line: None)
        self.assertEqual(result.read_bytes(), b"restored video with audio")
        self.assertEqual(len(commands), 2)
        self.assertEqual(list(self.scratch.iterdir()), [])


class JobTests(unittest.TestCase):
    def test_cancellation_stops_process_and_prevents_next_stage(self):
        job = LocalJob()
        ready = threading.Event()
        errors = []
        def worker():
            try:
                with job.session():
                    job.run([sys.executable, "-u", "-c",
                             "import time; print('ready'); time.sleep(60)"],
                            lambda line: ready.set() if line == "ready" else None)
                    errors.append("incorrectly reached second stage")
            except RuntimeError as exc:
                errors.append(str(exc))
        thread = threading.Thread(target=worker)
        thread.start()
        self.assertTrue(ready.wait(10))
        job.cancel()
        thread.join(10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIn("cancelled", errors[0])
        self.assertIsNone(job._proc)
        # A new job must not inherit the cancelled state.
        with job.session():
            job.run([sys.executable, "-c", "print('new job')"], lambda line: None)

    def test_logging_failure_reaps_worker(self):
        job = LocalJob()
        def log(line):
            if line == "ready":
                raise ValueError("consumer failed")
        with self.assertRaisesRegex(ValueError, "consumer failed"), job.session():
            job.run([sys.executable, "-u", "-c", "import time; print('ready'); time.sleep(60)"], log)
        self.assertIsNone(job._proc)


if __name__ == "__main__":
    unittest.main()
