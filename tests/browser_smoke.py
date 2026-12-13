"""Exercise the real UI with a simulated engine; no models/GPU/downloads.

python -m pip install -r requirements-dev.txt
python -m playwright install chromium
python tests/browser_smoke.py --screenshots tmp/ui-check
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["NO_PROXY"] = "127.0.0.1,localhost"
os.environ["no_proxy"] = "127.0.0.1,localhost"
# app redirects XDG_CACHE_HOME to its portable runtime. The test browser
# was installed beforehand, using the runner's original cache directory.
if sys.platform.startswith("linux"):
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(cache / "ms-playwright"))

from PIL import Image, ImageDraw
from playwright.sync_api import expect, sync_playwright

import app
from atelier import hardware, registry, settings
from atelier.engine import generate as engine
from atelier.engine import seedvr2
from atelier.ui import media_tabs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    expect.set_options(timeout=15000)
    calls = []
    h3_edits = []
    seed_calls = []
    seed_installs = []
    cancelled = threading.Event()
    interrupted = threading.Event()
    engine_started = threading.Event()
    active, peak = 0, 0
    with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
        folder = Path(directory)
        screenshots = (args.screenshots or folder / "screenshots").resolve()
        screenshots.mkdir(parents=True, exist_ok=True)
        for name in ("OUTPUT_DIR", "TMP_DIR", "USERDATA_DIR", "MODELS_DIR", "CUSTOM_DIR", "LORA_DIR", "BIN_DIR"):
            path = folder / name.lower()
            path.mkdir()
            stack.enter_context(patch.object(settings, name, path))
        stack.enter_context(patch.object(settings, "PREFS_FILE", settings.USERDATA_DIR / "preferences.json"))

        sample = Image.new("RGBA", (1024, 768), (234, 231, 222, 255))
        draw = ImageDraw.Draw(sample)
        draw.rectangle((110, 110, 560, 650), fill="#253b3e")
        draw.ellipse((365, 180, 880, 690), fill="#be5633")
        for i in range(30):
            path = settings.OUTPUT_DIR / f"fixture-{i:02d}.png"
            sample.save(path)
            path.with_suffix(".txt").write_text(
                "A studio browser test\nModel: Flux (flux2-klein-9b)\nSteps: 4, Seed: 42", encoding="utf-8")

        (settings.OUTPUT_DIR / "ltx-2.5-smoke.avi").write_bytes(b"saved video fixture")

        def generate(**kwargs):
            nonlocal active, peak
            if kwargs["model_id"] == "flux2-klein-4b" and kwargs["batch_count"] == 4:
                variants = []
                for i in range(4):
                    path = settings.OUTPUT_DIR / f"study-{i}.png"
                    Image.new("RGB", (512, 288), (i * 65, 100, 140)).save(path)
                    variants.append(path)
                return variants
            cancelled.clear()
            active += 1
            peak = max(peak, active)
            calls.append(kwargs["prompt"])
            if kwargs["model_id"] == "minimax-h3-image":
                colors = []
                for path in kwargs["ref_image"] or []:
                    with Image.open(path) as image:
                        colors.append(image.getpixel((0, 0)))
                h3_edits.append((kwargs["prompt"], colors))
            engine_started.set()
            try:
                if "Cancel request" in kwargs["prompt"] and kwargs.get("preview_path"):
                    # Keep this simulated inference alive until Stop. A 750 ms
                    # normal fixture can finish before a slow CI browser clicks.
                    if not cancelled.wait(15):
                        raise RuntimeError("The browser did not request cancellation.")
                    interrupted.set()
                    raise RuntimeError("Interrupted by the user.")
                for step in range(3):
                    if cancelled.wait(0.25):
                        interrupted.set()
                        raise RuntimeError("Interrupted by the user.")
                    if kwargs.get("preview_path"):
                        sample.save(str(kwargs["preview_path"]).replace("%03d", f"{step:03d}"))
                    kwargs["log"](f"{step + 1}/{kwargs['steps']}")
                path = settings.OUTPUT_DIR / f"simulated-{len(calls)}.png"
                sample.resize((kwargs["width"], kwargs["height"])).save(path)
                path.with_suffix(".txt").write_text(
                    kwargs["prompt"] + "\nModel: Flux (flux2-klein-9b)\nSteps: 4, Seed: 42", encoding="utf-8")
                return [path]
            finally:
                active -= 1

        def cancel():
            cancelled.set()
            return "Generation cancelled."

        def restore_seed(source, model, resolution, seed, log, *, scale=None, detail_strength=100, attention="auto"):
            if not source:
                raise ValueError("Import an image or a video first.")
            seed_calls.append({"source": str(source), "model": model, "scale": scale, "details": detail_strength,
                               "attention": attention})
            path = settings.OUTPUT_DIR / "seedvr2-simulated.png"
            with Image.open(source) as im:
                target = seedvr2.output_resolution(Path(source), resolution, scale)
                ratio = target / min(im.size)
                im.convert("RGB").resize(tuple(int(edge * ratio) for edge in im.size)).save(path)
            log("Simulated SeedVR2 restoration completed.")
            return path

        stack.enter_context(patch.object(engine, "generate", generate))
        stack.enter_context(patch.object(engine, "cancel", cancel))
        stack.enter_context(patch.object(seedvr2, "restore", restore_seed))
        def install_seed(name, job, log, quant=None, *, optimizations=False, precision=None):
            seed_installs.append((name, optimizations, precision))
            log("Simulated optimization installation completed.")

        stack.enter_context(patch.object(media_tabs, "install_action", install_seed))
        start = time.perf_counter()
        demo = app.build_app().queue(max_size=16)
        build_seconds = time.perf_counter() - start
        port = app.net.find_free_port(7861)
        demo.launch(server_name=app.HOST, server_port=port, inbrowser=False,
                    prevent_thread_lock=True, ssr_mode=False, quiet=True,
                    allowed_paths=settings.served_paths(), **app.presentation())
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True)
                page = browser.new_page(viewport={"width": 1440, "height": 1000})
                errors = []
                def record_error(error):
                    errors.append(error.stack)
                    print(error.stack, flush=True)
                page.on("pageerror", record_error)
                started = time.perf_counter()
                page.goto(f"http://127.0.0.1:{port}/?__theme=light", wait_until="domcontentloaded")
                expect(page.get_by_role("tab", name="Images", exact=True)).to_be_visible()
                expect(page.locator("#studio-brief textarea")).to_be_visible()
                page.screenshot(path=str(screenshots / "studio-artist.png"))
                page.locator("#studio-task").get_by_text("Video", exact=True).click()
                expect(page.locator("#studio-motion textarea")).to_be_visible()
                expect(page.locator("#studio-install")).to_contain_text("FastWan")
                page.screenshot(path=str(screenshots / "studio-motion.png"))
                page.get_by_role("tab", name="Images", exact=True).click()
                prompt = page.locator(".studio-prompt textarea:visible")
                expect(prompt).to_be_visible()
                ready_seconds = time.perf_counter() - started
                # Exercise every experimental choice through the real dropdown:
                # the explanation must track the selected preset, including Qwen.
                model_tabs = {
                    "flux2-klein-9b": "Flux.2 Klein", "flux2-klein-4b": "Flux.2 Klein 4B",
                    "ideogram-4.6-dev": "Ideogram 4.6 Dev",
                    "qwen-image-2.1-turbo": "Qwen Image 2.1 Turbo", "moss-image-sft": "MOSS-Image SFT",
                    "moss-image-kromoss": "Kromoss", "moss-image-juggernaut-turbo": "Juggernaut Moss Turbo",
                    "minimax-h3-image": "MiniMax H3 Image",
                    "krea2-turbo": "Krea 2 Turbo", "krea2-realism": "Krea 2 Realism",
                }
                def open_tab(title, nav="model-nav"):
                    # Gradio re-measures the row when its parent is revealed.
                    # A menu entry can become a regular tab during that layout.
                    row = page.locator(f"#{nav} > .tab-wrapper")
                    expect(row).to_be_visible()
                    tab = row.get_by_role("tab", name=title, exact=True)
                    menu = row.locator(".overflow-menu")
                    item = menu.get_by_role("button", name=title, exact=True)
                    if not tab.is_visible() and menu.get_by_text(title, exact=True).count():
                        menu.locator("button").first.click()
                    tab.or_(item).first.click()

                preset_checks = 0
                for model in registry.load_base_models({}):
                    if model.id in ("fibo2-dev", "fibo2-edit-turbo"):
                        continue  # These serve Vintage Restore, outside Images.
                    open_tab(model_tabs[model.id])
                    picker = page.locator(f'[id="{model.id}-sampling-preset"] input')
                    note = page.locator(f'[id="{model.id}-sampling-preset"]')
                    for preset in model.presets:
                        if not preset.get("experimental"):
                            continue
                        picker.click()
                        page.get_by_role("option", name=preset["name"], exact=True).click()
                        expect(note).to_contain_text(preset["note"])
                        preset_checks += 1
                    picker.click()
                    page.get_by_role("option", name=model.presets[0]["name"], exact=True).click()
                    expect(note).to_contain_text("Baseline preset")
                page.get_by_role("tab", name="Flux.2 Klein", exact=True).click()
                prompt.scroll_into_view_if_needed()
                page.screenshot(path=str(screenshots / "studio-light.png"))

                # Optional media workspaces must mount correctly and report
                # missing inputs without launching installers or GPU engines.
                page.get_by_role("tab", name="Tools & 3D", exact=True).click()
                open_tab("SeedVR2 upscale", "tool-nav")
                expect(page.get_by_role("button", name="Install / repair SeedVR2", exact=True)).to_be_visible()
                expect(page.locator("#seedvr2-attention")).not_to_be_visible()
                expect(page.get_by_role("button", name="Install optimizations", exact=True)).not_to_be_visible()
                page.get_by_role("button", name="Install / repair SeedVR2", exact=True).click()
                expect(page.locator("#seedvr2-status")).to_contain_text("Completed.")
                assert seed_installs == [("seedvr2-convrot", False, "w4a8")], seed_installs
                page.locator("#seedvr2-model input").click()
                page.get_by_role("option", name="Classic 3B · GGUF Q8 · GTX compatible", exact=True).click()
                page.get_by_role("button", name="Install optimizations", exact=True).click()
                expect(page.locator("#seedvr2-status")).to_contain_text("Completed.")
                assert seed_installs == [("seedvr2-convrot", False, "w4a8"), ("seedvr2", True, None)], seed_installs
                expect(page.locator("#seedvr2-attention")).to_be_visible()
                page.locator("#seedvr2-model input").click()
                page.get_by_role("option", name="3B · ConvRot W4A8 · RTX · ~2 GB weights", exact=True).click()
                expect(page.locator("#seedvr2-attention")).not_to_be_visible()
                page.get_by_role("button", name="Restore", exact=True).click()
                expect(page.get_by_text("Failed: Import an image or a video first.", exact=True)).to_be_visible()
                seed_source = folder / "brutalisme…é_日本.jpg"
                sample.convert("RGB").save(seed_source)
                page.locator("#seedvr2-source-file input[type=file]").set_input_files(str(seed_source))
                expect(page.locator("#seedvr2-source-preview img")).to_be_visible()
                expect(page.locator("#seedvr2-source-info")).to_contain_text("1024 × 768")
                expect(page.locator("#seedvr2-size-info")).to_contain_text("2048 × 1536")
                page.locator("#seedvr2-scale").get_by_role("radio", name="Custom", exact=True).check()
                expect(page.locator("#seedvr2-resolution input")).to_be_visible()
                expect(page.locator("#seedvr2-size-info")).to_contain_text("1440 × 1080")
                page.locator("#seedvr2-scale").get_by_role("radio", name="×4", exact=True).check()
                expect(page.locator("#seedvr2-resolution input")).not_to_be_visible()
                expect(page.locator("#seedvr2-size-info")).to_contain_text("4096 × 3072")
                page.locator("#seedvr2-detail-strength input[type=number]").fill("35")
                page.locator("#seedvr2-detail-strength input[type=number]").press("Tab")
                page.wait_for_function("document.querySelector('#seedvr2-source-preview img')?.naturalWidth > 0")
                assert not seed_calls, "Upload triggered restoration instead of preview"
                page.get_by_role("button", name="Restore", exact=True).click()
                expect(page.locator("#seedvr2-status")).to_contain_text("Completed.")
                expect(page.locator("#seedvr2-restored-image img")).to_be_visible()
                page.wait_for_function("document.querySelector('#seedvr2-restored-image img')?.naturalWidth === 4096")
                assert len(seed_calls) == 1, seed_calls
                assert seed_calls[0]["scale"] == 4 and seed_calls[0]["details"] == 35, seed_calls
                assert seed_calls[0]["attention"] == "auto", seed_calls
                assert seed_calls[0]["model"] == "3b-w4a8", seed_calls
                page.screenshot(path=str(screenshots / "studio-seedvr2.png"))

                assert page.get_by_role("tab", name="Video", exact=True).count() == 0
                page.get_by_role("tab", name="System", exact=True).click()
                page.get_by_role("tab", name="Storage & help", exact=True).click()
                expect(page.get_by_role("button", name="Convert AVI to MP4", exact=True)).to_be_visible()
                page.get_by_role("tab", name="Images", exact=True).click()
                open_tab("Krea 2 Turbo")
                page.get_by_role("button", name="Manage weights", exact=True).click()
                expect(page.get_by_role("tab", name="Models", exact=True)).to_have_attribute("aria-selected", "true")
                expect(page.locator("#catalog-image-card")).to_contain_text("Krea 2 Turbo")
                expect(page.get_by_role("button", name="Download selected image weights", exact=True)).to_be_visible()
                page.get_by_role("textbox", name="Search packages").press_sequentially("no-such-package", delay=35)
                expect(page.get_by_text("No packages match your search.", exact=True)).to_be_visible()
                search = page.get_by_role("textbox", name="Search packages")
                search.press("Control+A")
                search.press_sequentially("FastWan", delay=35)
                expect(page.locator("#catalog-tool-card")).to_contain_text("FastWan")
                page.screenshot(path=str(screenshots / "studio-models.png"))
                page.get_by_role("tab", name="Images", exact=True).click()
                page.get_by_role("tab", name="Flux.2 Klein", exact=True).click()
                reference = page.locator(".primary-reference:visible")
                expect(reference.get_by_text("More reference images", exact=True)).to_be_visible()
                expect(reference.get_by_text("Image to edit", exact=True)).to_be_visible()
                expect(reference.get_by_text("Reference 2 (optional)", exact=True)).not_to_be_visible()

                # Keyboard generation must produce exactly one request.
                prompt.fill("Shortcut request")
                prompt.press("Control+Enter")
                expect(page.locator(".studio-status:visible").first).to_contain_text("Done")
                assert calls == ["Shortcut request"], calls
                assert not list(settings.TMP_DIR.glob("preview_*.png"))

                # Programmatic hand-offs must work without a manual tab click.
                page.get_by_role("button", name=re.compile("Send the selection to Image")).click()
                expect(page.get_by_role("tab", name="Tools & 3D", exact=True)).to_have_attribute("aria-selected", "true")
                expect(page.get_by_role("tab", name=re.compile("Image → 3D"))).to_have_attribute("aria-selected", "true")
                expect(page.locator("img:visible").first).to_be_visible()

                page.get_by_role("tab", name="Gallery", exact=True).click()
                expect(page.locator("#history-grid img")).to_have_count(24)
                page.get_by_role("button", name="Next", exact=True).click()
                expect(page.locator("#history-grid img")).to_have_count(8)
                page.locator("#history-grid img").first.click()
                expect(page.locator("#history-prompt textarea")).to_have_value("A studio browser test")
                page.screenshot(path=str(screenshots / "studio-gallery.png"))
                expect(page.get_by_role("button", name="Send original to upscale", exact=True)).to_have_count(0)

                page.get_by_role("tab", name="Images", exact=True).click()
                page.get_by_role("tab", name="Gallery", exact=True).click()
                expect(page.locator("#history-grid img")).to_have_count(24)
                page.locator("#history-grid img").first.click()
                page.get_by_role("button", name="Use prompt in Images", exact=True).click()
                expect(prompt).to_have_value("Shortcut request")

                # Advanced styles should become usable after their lazy load.
                page.get_by_role("button", name=re.compile("Styles — presets")).click()
                expect(page.get_by_role("tab", name=re.compile("Artistic"))).to_be_visible()
                page.get_by_role("tab", name=re.compile("Artistic")).click()
                page.get_by_role("button", name="🎲 Random (wildcard)", exact=True).click()
                # Closing/reopening must not clear the selected styles.
                page.get_by_role("button", name=re.compile("Styles — presets")).click()

                # All model workspaces still exist and use the new navigation.
                for title in ("Qwen Image 2.1 Turbo", "Krea 2 Turbo", "MOSS-Image SFT", "Flux.2 Klein"):
                    open_tab(title)
                    expect(prompt).to_be_visible()

                # Stop executes outside the inference queue.
                engine_started.clear()
                prompt.fill("Cancel request")
                page.get_by_role("button", name="Generate", exact=True).click()
                expect(page.locator(".studio-status:visible").first).to_contain_text("Loading")
                assert engine_started.wait(10), "Simulated inference never started"
                page.get_by_role("button", name="Stop", exact=True).click()
                expect(page.locator(".studio-status:visible").first).to_contain_text(re.compile("cancelled|Error"))
                assert interrupted.wait(5), "Stop did not interrupt the worker"
                assert active == 0 and peak == 1, (active, peak)

                page.get_by_role("tab", name="Tools & 3D", exact=True).click()
                for removed in ("10 views / 360°", "SVG & layers", "🧩 Layers", "🙂 Faces", "🖐️ Details", "✨ SDXL upscale"):
                    assert page.get_by_role("tab", name=removed, exact=True).count() == 0, removed

                for title in ("Tools & 3D", "Models", "System", "Images"):
                    page.get_by_role("tab", name=title, exact=True).click()
                    expect(page.get_by_role("tab", name=title, exact=True)).to_have_attribute("aria-selected", "true")

                page.goto(f"http://127.0.0.1:{port}/?__theme=dark", wait_until="domcontentloaded")
                expect(page.locator("#studio-brief textarea")).to_be_visible()
                page.screenshot(path=str(screenshots / "studio-dark.png"))
                page.set_viewport_size({"width": 390, "height": 844})
                page.wait_for_function("document.documentElement.scrollWidth <= window.innerWidth + 1")
                assert page.locator("#studio-nav").bounding_box()["width"] >= 350
                page.screenshot(path=str(screenshots / "studio-mobile.png"))
                page.set_viewport_size({"width": 1440, "height": 1000})
                page.get_by_role("tab", name="Images", exact=True).click()
                page.get_by_role("tab", name="MiniMax H3 Image", exact=True).click()
                edit_zone = page.locator(".primary-reference:visible")
                expect(edit_zone.get_by_text("<Picture 1>", exact=True).first).to_be_visible()
                ref_files = []
                colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
                for i, color in enumerate(colors, start=1):
                    path = folder / f"reference-{i}.png"
                    Image.new("RGB", (256, 256), color).save(path)
                    ref_files.append(str(path))
                page.locator("#minimax-h3-image-reference input[type=file]").set_input_files(ref_files[0])
                expect(page.locator("#minimax-h3-image-reference img")).to_be_visible()
                edit_zone.get_by_text("More reference images", exact=True).click()
                expect(edit_zone.get_by_text("Additional references (16 images total)")).to_be_visible()
                page.locator("#minimax-h3-image-extra-references input[type=file]").set_input_files(ref_files[1:])
                expect(edit_zone.get_by_label("reference-3.png", exact=True)).to_be_visible()
                instruction = "Edit <Picture 1> using <Picture 2> and <Picture 3>."
                page.locator(".studio-prompt textarea:visible").fill(instruction)
                page.get_by_role("button", name="Generate", exact=True).click()
                expect(page.locator(".studio-status:visible").first).to_contain_text("Done")
                assert h3_edits == [(instruction, colors)], h3_edits
                page.screenshot(path=str(screenshots / "studio-minimax-h3-image.png"))

                # The Studio should keep the selected image paired with its seed.
                home = (hardware.Gpu(0, "GTX 1080 Ti", 11, "pascal", False),
                        hardware.Gpu(1, "RTX 3060", 12, "ampere", True))
                with patch.object(hardware, "detect_gpus", return_value=home) as devices, \
                        patch.object(registry, "model_is_ready", return_value=True):
                    page.get_by_role("tab", name="Studio", exact=True).click()
                    page.locator("#profile-home").click()
                    expect(page.locator("#atelier-header")).to_contain_text("GTX 1080 Ti")
                    assert settings.load_prefs()["text_gpu_index"] == 0
                    page.locator("#studio-brief textarea").fill("A modernist villa")
                    page.locator("#studio-seed input").fill("143")
                    page.get_by_text("4 variations + proof sheet", exact=True).click()
                    page.locator("#studio-render").click()
                    expect(page.locator("#studio-message")).to_contain_text("4 ready")
                    page.screenshot(path=str(screenshots / "studio-proofs.png"))
                    page.locator("#studio-gallery img").last.click()
                    expect(page.locator("#studio-message")).to_contain_text("seed 146")
                    page.get_by_role("button", name="Reuse seed", exact=True).click()
                    expect(page.locator("#studio-seed input")).to_have_value("146")
                    page.locator("#studio-animate").click()
                    expect(page.locator("#studio-reference img")).to_be_visible()
                    expect(page.locator("#studio-install")).to_contain_text("Q8")
                    devices.return_value = (hardware.Gpu(0, "RTX 2080 Ti", 11, "turing", True),)
                    page.locator("#profile-office").click()
                    expect(page.locator("#studio-install")).to_contain_text("Q6")
                    page.locator("#profile-auto").click()
                    expect(page.locator("#profile-auto")).to_have_class(re.compile("primary"))
                    assert settings.load_prefs()["studio_profile"] == "auto"
                    page.get_by_role("tab", name="Gallery", exact=True).click()
                    page.locator("#history-grid img").first.click()
                    expect(page.locator("#history-grid img").first).to_be_visible()
                    page.locator("#history-animate").click()
                    expect(page.locator("#studio-motion textarea")).to_be_visible()

                expect(page.get_by_role("tab", name="Images", exact=True)).to_be_visible()
                assert not errors, errors
                browser.close()
            print(json.dumps({"build_seconds": round(build_seconds, 3), "browser_ready_seconds": round(ready_seconds, 3),
                              "config_bytes": len(json.dumps(demo.config, default=str)), "page_errors": errors,
                              "simulated_generations": len(calls), "peak_concurrent_generations": peak,
                              "experimental_presets_checked": preset_checks,
                              "simulated_seedvr2_restorations": len(seed_calls),
                              "screenshots": str(screenshots)}, indent=2))
        finally:
            demo.close()


if __name__ == "__main__":
    main()
