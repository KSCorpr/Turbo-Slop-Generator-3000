"""Exercise the two real device layouts with tiny local files and no model downloads."""
import hashlib
import json
import subprocess
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from atelier import benchmark, fastwan, hardware, model_catalog, registry, settings
from atelier.engine import fastwan as motion
from atelier.engine import sdcpp, studio, video
from atelier.ui.settings_tab import _save
from atelier.ui.studio_tab import profile_key

GTX = hardware.Gpu(0, "NVIDIA GeForce GTX 1080 Ti", 11, "pascal", False)
RTX = hardware.Gpu(1, "NVIDIA GeForce RTX 3060", 12, "ampere", True)
OFFICE = hardware.Gpu(0, "NVIDIA GeForce RTX 2080 Ti", 11, "turing", True)
HELP = ("--auto-fit on|off --t5xxl --video-frames --sigmas --vae-tile-size --max-vram "
        "--fps --temporal-tiling --flash-attn --vae-tiling --offload-to-cpu --disable-prefetch")


class ArtistStudio(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ("MODELS_DIR", "OUTPUT_DIR", "TMP_DIR", "USERDATA_DIR", "PREFS_FILE",
                     "LORA_DIR", "CUSTOM_DIR", "BIN_DIR", "CACHE_DIR"):
            self.enterContext(patch.object(settings, name, self.root / name))
        self.cards = self.enterContext(patch.object(hardware, "detect_gpus", return_value=(GTX, RTX)))
        self.enterContext(patch.object(hardware, "free_vram_gb", return_value=10.0))
        self.enterContext(patch.object(settings, "find_sd_cli", return_value=self.root / "sd-cli.exe"))
        self.enterContext(patch.object(sdcpp, "binary_help", return_value=HELP))
        settings.ensure_dirs()
        self.image = self.root / "photo.png"
        Image.new("RGB", (192, 128), "#91683b").save(self.image)

    def test_device_remap_and_portable_fallback(self):
        p = _save(**hardware.studio_profile("home"), theme="dark", download_limit_mbps=8)
        self.assertEqual((settings.generation_gpu_index(p), p["text_gpu_index"]), (1, 0))
        self.cards.return_value = (replace(RTX, index=0), replace(GTX, index=1))
        p = settings.load_prefs()
        self.assertEqual((settings.generation_gpu_index(p), p["text_gpu_index"]), (0, 1))
        self.cards.return_value = (OFFICE,)
        self.assertEqual(profile_key(settings.load_prefs()), "auto")
        with self.assertRaises(ValueError):
            hardware.studio_profile("home")
        p = _save(**hardware.studio_profile("office"))
        self.assertEqual((p["auto_gpu_index"], p["text_gpu_index"]), (0, 0))
        self.assertEqual(profile_key(_save(system_mode="manual", gpu_index=0)), None)
        p = _save(**hardware.studio_profile("auto"))
        self.assertEqual((p["theme"], p["download_limit_mbps"]), ("dark", 8))
        self.assertIsNone(p["auto_gpu_index"])
        self.assertIsNone(p["text_gpu_index"])

    def test_physical_variants(self):
        self.assertEqual(hardware.studio_profile("home", (RTX,))["text_gpu_index"], 1)
        self.assertEqual(hardware.studio_profile("home", (RTX, replace(GTX, name="GTX 1080")))["text_gpu_index"], 0)
        for card in (replace(RTX, name="RTX 3060 Ti"), replace(RTX, vram_gb=8), GTX):
            with self.assertRaises(ValueError):
                hardware.studio_profile("home", (card,))

    def test_klein_variants_and_manual_override(self):
        for cards, quant, variant in (((GTX, RTX), "Q8_0", "q8"), ((OFFICE,), "Q6_K", "q6")):
            self.cards.return_value = cards
            prefs = settings.load_prefs()
            self.assertEqual(fastwan.preferred(prefs), variant)
            model = studio.model_for("flux2-klein-4b")
            self.assertEqual(model.defaults["steps"], 4)
            self.assertEqual(model.components[0].requested(), f"flux-2-klein-4b-{quant}.gguf")
            self.assertEqual(model.components[1].requested(), "Qwen3-4B-Q6_K.gguf")
            self.assertEqual(model.components[2].requested(), "split_files/vae/flux2-vae.safetensors")
            for mode in benchmark._measurement_modes(prefs, False):
                trial = benchmark._benchmark_prefs(prefs, mode.prefs_patch)
                actual = registry.get_base_model(model.id, trial)
                self.assertEqual(actual.components[0].requested(), model.components[0].requested())
            manual = dict(prefs, system_mode="manual", quant="Q4_K_M", enc_quant="Q5_K_M")
            diff, text, _ = registry.get_base_model(model.id, manual).components
            self.assertEqual((diff.quant, text.quant), ("Q4_K_M", "Q5_K_M"))

    def test_real_klein_command_and_numbered_outputs_for_both_machines(self):
        for cards, profile, quant in (((GTX, RTX), "home", "Q8_0"), ((OFFICE,), "office", "Q6_K")):
            self.cards.return_value = cards
            _save(**hardware.studio_profile(profile))
            for component in studio.model_for("flux2-klein-4b").components:
                w = settings.model_repo_dir(component.repo) / component.requested()
                w.parent.mkdir(parents=True, exist_ok=True)
                w.write_bytes(b"fixture")

            def run(cmd, *, log, gpu_index, all_gpus):
                self.assertEqual(gpu_index, cards[-1].index)
                self.assertFalse(all_gpus)
                self.assertIn(quant, cmd[cmd.index("--diffusion-model") + 1])
                self.assertIn("Qwen3-4B-Q6_K", cmd[cmd.index("--llm") + 1])
                self.assertEqual(cmd[cmd.index("-b") + 1], "4")
                self.assertEqual(cmd[cmd.index("--steps") + 1], "4")
                self.assertTrue(Path(cmd[cmd.index("-r") + 1]).is_file())
                out = Path(cmd[cmd.index("-o") + 1])
                for i in range(4):
                    target = (out if i == 0 and profile == "home"
                              else out.with_name(f"{out.stem}_{i+1}.png"))
                    target.write_bytes(self.image.read_bytes())

            with patch.object(sdcpp, "run", side_effect=run):
                paths, proof, _ = studio.render("Villa", self.image, "square", "draft", "flux2-klein-4b",
                                                "none", 4, 97, log=lambda _: None)
            self.assertTrue(proof.is_file())
            self.assertEqual(len(paths), 4)
            for i, path in enumerate(paths):
                self.assertIn(f"Seed: {97+i}", Path(path).with_suffix(".txt").read_text(encoding="utf-8"))

    def test_variations_share_one_call_and_keep_the_originals(self):
        def generate(**kw):
            self.assertEqual((kw["steps"], kw["batch_count"], kw["seed"]), (4, 4, 65))
            self.assertIn("Architectural", kw["prompt"])
            self.assertNotIn("init_image", kw)
            self.assertTrue(kw["ref_image"].is_file())
            paths = [settings.OUTPUT_DIR / f"study-{i}.png" for i in range(4)]
            for p in paths:
                p.write_bytes(self.image.read_bytes())
            return paths

        with patch.object(registry, "model_is_ready", return_value=True), \
                patch.object(studio.generate, "generate", side_effect=generate) as run:
            paths, sheet, seed = studio.render("Villa", self.image, "wide", "draft", "flux2-klein-4b",
                                              "arch", 4, 65)
        run.assert_called_once()
        self.assertEqual(seed, 65)
        self.assertEqual(len(paths), 4)
        self.assertEqual(Path(paths[0]).read_bytes(), self.image.read_bytes())
        with Image.open(sheet) as im:
            self.assertEqual(im.size, (1280, 1336))

    def tiny_pack(self, variant):
        for weight in fastwan.WEIGHTS.values():
            self.assertRegex(weight.revision, "^[0-9a-f]{40}$")
            self.assertRegex(weight.sha, "^[0-9a-f]{64}$")
        fixtures = {key: replace(w, sha=hashlib.sha256(w.filename.encode()).hexdigest())
                    for key, w in fastwan.WEIGHTS.items()}
        self.enterContext(patch.dict(fastwan.WEIGHTS, fixtures))
        for weight in fastwan.parts(variant).values():
            path = weight.path()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(weight.filename.encode())
        fastwan.verified(variant, log=lambda _: None)

    def test_shared_downloads_and_fingerprint_changes(self):
        self.tiny_pack("q6")
        self.assertTrue(model_catalog.ready(fastwan.PACKAGE, "q6"))
        self.assertEqual(fastwan.preferred(settings.load_prefs()), "q6")
        new = fastwan.WEIGHTS["q8"]

        def fetch(**kwargs):
            self.assertEqual(kwargs["filename"], new.filename)
            self.assertEqual(kwargs["revision"], new.revision)
            new.path().write_bytes(new.filename.encode())

        with patch.object(fastwan.transfers, "hf_hub_download", side_effect=fetch) as downloader:
            model_catalog.install(fastwan.PACKAGE, "q8", log=lambda _: None)
            downloader.assert_called_once()
        self.assertEqual(fastwan.preferred(settings.load_prefs()), "q8")
        new.path().write_bytes(b"corrupt")
        self.assertFalse(fastwan.ready("q8"))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            fastwan.verified("q8", log=lambda _: None)

    def test_native_video_command_retry_and_real_ffmpeg_outputs(self):
        self.tiny_pack("q8")
        ffmpeg = video._ffmpeg_exe()
        commands = []

        def run(cmd, *, log, gpu_index):
            self.assertEqual(gpu_index, 1)
            commands.append(cmd)
            with Image.open(cmd[cmd.index("--init-img") + 1]) as im:
                self.assertEqual(im.size, (384, 640))
            if len(commands) == 1:
                raise sdcpp.VramError("simulated GPU pressure")
            subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                            "testsrc2=size=128x80:rate=16", "-frames:v", "33", "-c:v",
                            "mjpeg", "-threads", "1", cmd[cmd.index("-o") + 1]], check=True)

        with patch.object(sdcpp, "run", side_effect=run):
            mp4, sequence, seed = motion.render("Waves", self.image, "portrait", "draft", 2, "push",
                                               44, export_png=True, log=lambda _: None)
        self.assertEqual(seed, 44)
        self.assertEqual(len(commands), 2)
        for i, cmd in enumerate(commands):
            for flag, value in {"--mode": "vid_gen", "--steps": "3", "--sigmas": motion.SIGMAS,
                                "--sampling-method": "lcm", "--fps": "16", "--video-frames": "33",
                                "--flash-attn": "off,diffusion=on", "-s": "44", "-W": "384", "-H": "640",
                                "--max-vram": ("7", "5.5")[i],
                                "--vae-tile-size": ("256x256", "128x128")[i]}.items():
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
            self.assertIn("--t5xxl", cmd)
            self.assertNotIn("--llm", cmd)
            self.assertIn("--offload-to-cpu", cmd)
            self.assertIn("--vae-tiling", cmd)
            self.assertEqual("--disable-prefetch" in cmd, bool(i))
        self.assertIn(b"ftyp", mp4.read_bytes()[:16])
        self.assertFalse(mp4.with_suffix(".avi").exists())
        self.assertEqual(json.loads(mp4.with_suffix(".json").read_text())["seed"], 44)
        with zipfile.ZipFile(sequence) as archive:
            self.assertEqual(archive.namelist(), [f"frame-{n:05d}.png" for n in range(33)])
            with archive.open("frame-00032.png") as frame, Image.open(frame) as im:
                self.assertEqual(im.size, (128, 80))

    def test_office_no_reference_and_no_retry_on_generic_error(self):
        self.cards.return_value = (OFFICE,)
        self.tiny_pack("q6")
        with patch.object(hardware, "free_vram_gb", return_value=6.25), \
                patch.object(sdcpp, "run", side_effect=sdcpp.EngineError("cancelled")) as run:
            with self.assertRaisesRegex(sdcpp.EngineError, "cancelled"):
                motion.render("Waves", None, "wide", "finish", 5, "static", 99, log=lambda _: None)
        run.assert_called_once()
        cmd = run.call_args.args[0]
        self.assertEqual(run.call_args.kwargs["gpu_index"], 0)
        self.assertNotIn("--init-img", cmd)
        self.assertEqual(cmd[cmd.index("--video-frames") + 1], "81")
        self.assertEqual(cmd[cmd.index("--max-vram") + 1], "5")
        self.assertIn("q6_k", cmd[cmd.index("--diffusion-model") + 1])
