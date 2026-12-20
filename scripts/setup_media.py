#!/usr/bin/env python3
"""Install optional media engines without changing the main Torch environment."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from urllib.parse import unquote, urlsplit
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from atelier import addons, settings, transfers, seedvr2_acceleration as acceleration


def run(*args):
    print("$ " + subprocess.list2cmdline([str(a) for a in args]), flush=True)
    subprocess.run([str(a) for a in args], check=True)


def download(url, destination, *, attempts=4):
    """Retry transient failures; keep the destination until a complete transfer.

    Source archives use GitHub's archive host directly. The original archive
    endpoint is retained as a fallback, at the same pinned commit.
    """
    if attempts < 1:
        raise ValueError("At least one download attempt is required.")
    destination = Path(destination)
    parsed = urlsplit(url)
    parts = parsed.path.strip("/").split("/")
    urls = [url]
    if (parsed.scheme == "https" and parsed.hostname == "github.com"
            and len(parts) == 4 and parts[2] == "archive"
            and parts[3].endswith(".zip")):
        urls.insert(0, f"https://codeload.github.com/{parts[0]}/{parts[1]}"
                       f"/zip/{parts[3][:-4]}")
    partial = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(attempts):
        request = urllib.request.Request(urls[attempt % len(urls)],
                                         headers={"User-Agent": "TurboSlop-media/1"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as stream:
                shutil.copyfileobj(response, stream)
                length = response.headers.get("Content-Length")
                if length is not None and stream.tell() != int(length):
                    raise http.client.IncompleteRead(b"", max(0, int(length) - stream.tell()))
            partial.replace(destination)
            return
        except urllib.error.HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504):
                raise
            failure = f"HTTP {exc.code}"
            exc.close()
            last_error = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError,
                http.client.IncompleteRead, http.client.RemoteDisconnected) as exc:
            failure = type(exc).__name__
            last_error = exc
        finally:
            partial.unlink(missing_ok=True)
        if attempt + 1 < attempts:
            delay = 2 ** attempt
            print(f"Download interrupted ({failure}). Retrying "
                  f"{attempt + 2}/{attempts} in {delay}s...", flush=True)
            time.sleep(delay)
    raise RuntimeError(f"Download failed after {attempts} attempts ({failure}). "
                       "Retry Install / repair when the connection is available.") from last_error


def unpack(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as bundle:
            for entry in bundle.infolist():
                path = (destination / entry.filename).resolve()
                if not path.is_relative_to(destination.resolve()):
                    raise ValueError("Unsafe archive path")
            bundle.extractall(destination)
    else:
        with tarfile.open(archive) as bundle:
            bundle.extractall(destination, filter="data")


def _probe_environment(py):
    # Use the same interpreter discovery as uv pip install, without downloads.
    return subprocess.run(
        [sys.executable, "-m", "uv", "--offline", "--no-config", "--no-cache",
         "pip", "list", "--python", str(py)],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, encoding="utf-8", errors="replace",
    )


def environment(name):
    # uv provisions its own Python: Windows embeddable Python has no venv module.
    try:
        import uv  # noqa: F401
    except ImportError:
        run(sys.executable, "-m", "pip", "install", "uv>=0.8,<1")
    py = addons.python(name)
    venv = py.parents[1]
    # A Windows launcher can still exist after its base Python has gone away.
    if (venv / "pyvenv.cfg").is_file() and py.is_file() and _probe_environment(py).returncode == 0:
        return py
    if venv.exists():
        print(f"Rebuilding unusable Python environment: {venv}", flush=True)
        shutil.rmtree(venv)
    run(sys.executable, "-m", "uv", "venv", "--python", "3.12", "--managed-python", venv)
    probe = _probe_environment(py)
    if probe.returncode != 0:
        raise RuntimeError(f"Could not verify the new Python environment at {venv}.\n{probe.stderr.strip()}")
    settings.sync_local_pip_configs()
    return py


def pip(py, *args):
    run(sys.executable, "-m", "uv", "pip", "install", "--python", py, *args)


def install_seed():
    target = addons.root("seedvr2")
    target.mkdir(parents=True, exist_ok=True)
    (target / "installed.json").unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(dir=target) as temp:
        stage = Path(temp)
        archive = stage / "source.zip"
        download("https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler/archive/"
                 + addons.SEED_COMMIT + ".zip", archive)
        unpack(archive, stage / "unpacked")
        source = next((stage / "unpacked").iterdir())
        if (target / "source").exists():
            shutil.rmtree(target / "source")
        shutil.move(str(source), target / "source")
    py = environment("seedvr2")
    # CUDA 12.8 supports Turing (RTX 2080 Ti), Ampere (RTX 3060), Ada and
    # Blackwell and matches the prebuilt SageAttention / FlashAttention wheels.
    constraints = target / "torch-constraints.txt"
    constraints.write_text("torch==2.7.1+cu128\ntorchvision==0.22.1+cu128\n", encoding="utf-8")
    pip(py, "torch==2.7.1+cu128", "torchvision==0.22.1+cu128",
        "--index-url", "https://download.pytorch.org/whl/cu128")
    pip(py, "-c", constraints, "-r", target / "source" / "requirements.txt")
    run(py, target / "source" / "inference_cli.py", "--help")
    (target / "installed.json").write_text(json.dumps({"commit": addons.SEED_COMMIT}))
    print("SeedVR2 installed. The selected DiT and VAE download on first use.", flush=True)


def install_seed_optimizations():
    if not addons.ready("seedvr2"):
        raise RuntimeError("Use Install / repair SeedVR2 first.")
    target = addons.root("seedvr2")
    py = addons.python("seedvr2")
    with tempfile.TemporaryDirectory(dir=target) as temporary:
        stage = Path(temporary)
        report_path = stage / "probe.json"
        command = [py, "-u", Path(acceleration.__file__), "--output", report_path]
        run(*command, "--mode", "info")
        info = json.loads(report_path.read_text(encoding="utf-8"))
        wheels, message = acceleration.wheel_plan(info)
        print("Selected GPU: " + info["gpu"]["name"], flush=True)
        if info.get("compiler"):
            print("SeedVR2 compiler: " + info["compiler"], flush=True)
        print(message, flush=True)
        failures = []
        for wheel in wheels:
            try:
                filename = unquote(Path(urlsplit(wheel.url).path).name)
                archive = stage / filename
                print("Installing " + wheel.name, flush=True)
                download(wheel.url, archive)
                with archive.open("rb") as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if actual != wheel.sha256:
                    raise RuntimeError(wheel.name + " wheel checksum mismatch.")
                # No compilation, dependency resolution or Torch replacement.
                pip(py, "--no-deps", "--only-binary", ":all:", archive)
            except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
                failure = f"{wheel.name}: {exc}"
                failures.append(failure)
                print("Optional installation failed: " + failure, flush=True)
        run(*command, "--mode", "all")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["installation_failures"] = failures
        marker = target / acceleration.MARKER
        partial = marker.with_suffix(".json.part")
        partial.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        partial.replace(marker)
        selected = acceleration.choose_mode("auto", report)
        if selected == "sdpa":
            print("Optional acceleration unavailable: no attention backend passed the GPU test. "
                  "SeedVR2 remains ready with SDPA. See the diagnostics above; "
                  "use Attention > SDPA to skip optional checks.", flush=True)
            return
        print(f"SeedVR2 optimizations ready: {selected}. Auto rechecks the selected GPU before use.",
              flush=True)


def _install_source(repo, commit, target):
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        stage = Path(temporary)
        archive = stage / "source.zip"
        download(f"https://github.com/{repo}/archive/{commit}.zip", archive)
        unpack(archive, stage / "unpacked")
        source = next((stage / "unpacked").iterdir())
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(source), target)


def install_seed_convrot(precision="w4a8"):
    target = addons.root("seedvr2-convrot")
    target.mkdir(parents=True, exist_ok=True)
    marker = target / "installed.json"
    marker.unlink(missing_ok=True)
    py = environment("seedvr2-convrot")
    wrapper = ROOT / "scripts" / "tools" / "run_seedvr2_convrot.py"
    # Comfy's pinned quant_ops disables native CUDA kernels on Torch cu126.
    # Check the driver before downloading packages or replacing the sources.
    run(py, wrapper, "--addon-root", target, "--check-driver")
    constraints = target / "torch-constraints.txt"
    # Pin the local CUDA version too: 2.13.0 alone accepts an installed cu126
    # build, so changing only --index-url can silently leave the wrong runtime.
    constraints.write_text("torch==2.13.0+cu130\ntorchvision==0.28.0+cu130\n"
                           "comfy-kitchen==0.2.37\n", encoding="utf-8")
    pip(py, "torch==2.13.0+cu130", "torchvision==0.28.0+cu130",
        "--index-url", "https://download.pytorch.org/whl/cu130")
    run(py, "-c", "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; "
        "assert torch.cuda.get_device_capability(0) >= (7, 5), 'Select an RTX GPU'; "
        "print('Selected GPU:', torch.cuda.get_device_name(0))")
    _install_source("ussoewwin/ComfyUI-SeedVR2-VideoUpscaler-with-TensorRT",
                    addons.SEED_CONVROT_COMMIT, target / "source")
    _install_source("Comfy-Org/ComfyUI", addons.COMFY_CONVROT_COMMIT, target / "comfy")
    cli = target / "source" / "inference_cli.py"
    cli.write_text(cli.read_text(encoding="utf-8").replace(
        "script_dir + ':'", "script_dir + os.pathsep"), encoding="utf-8")
    pip(py, "-c", constraints, "-r", target / "comfy" / "requirements.txt",
        "-r", target / "source" / "requirements.txt", "imageio-ffmpeg>=0.6,<1")
    run(py, wrapper, "--addon-root", target, "--probe", "--precision", precision)
    run(py, wrapper, "--addon-root", target, "--help")
    marker.write_text(json.dumps({"commit": addons.SEED_CONVROT_COMMIT,
                                 "comfy_commit": addons.COMFY_CONVROT_COMMIT,
                                 "torch_cuda": "13.0",
                                 "gpu_tested_precision": precision}), encoding="utf-8")
    print("SeedVR2 ConvRot installed; the selected model and shared VAE download on first use. "
          "No node editor or TensorRT VAE engine is required.", flush=True)


def install_kandinsky_sr(variant="diffusers"):
    from atelier import kandinsky_sr
    target = addons.root("kandinsky-sr")
    target.mkdir(parents=True, exist_ok=True)
    marker = target / "installed.json"
    existing_marker = {}
    try:
        raw = json.loads(marker.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            existing_marker = raw
    except (OSError, ValueError):
        pass
    marker.unlink(missing_ok=True)
    py = environment("kandinsky-sr")
    # CUDA 12.8 supports Turing (RTX 2080 Ti), Ampere (RTX 3060), Ada and Blackwell
    # and reuses the same cached PyTorch wheel across all isolated add-ons.
    constraints = target / "constraints.txt"
    constraints.write_text("torch==2.7.1+cu128\n", encoding="utf-8")
    print("Downloading & installing PyTorch CUDA 12.8 (~2.7 GB, cached across add-ons)...", flush=True)
    pip(py, "torch==2.7.1+cu128", "--index-url", "https://download.pytorch.org/whl/cu128")
    _install_source(kandinsky_sr.SOURCE_REPO, kandinsky_sr.SOURCE_COMMIT, target / "source")
    pip(py, "-c", constraints, f"{target / 'source'}[gguf]")
    if variant == "flash-gguf":
        try:
            print("Checking optional NATTEN binary wheel for fast Flash 31×31 attention…", flush=True)
            pip(py, "-c", constraints, "--only-binary", ":all:", "natten")
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            print(
                f"Optional NATTEN binary wheel unavailable ({exc}); "
                "Flash 2B will use built-in PyTorch neighborhood SDPA.",
                flush=True,
            )
    wrapper = ROOT / "scripts/tools/run_kandinsky_sr.py"
    probe_args = ["--addon-root", target, "--probe"]
    if variant == "flash-gguf":
        probe_args.append("--flash")
    # Verify GPU, Diffusers 0.41+ and KandinskyImageSRPipeline before downloading weights.
    run(py, wrapper, *probe_args)
    new_marker = dict(existing_marker)
    new_marker["commit"] = kandinsky_sr.SOURCE_COMMIT
    if variant == "flash-gguf":
        kandinsky_sr.download_flash_gguf()
        kandinsky_sr.download_taef1()
        new_marker["flash_revision"] = kandinsky_sr.FLASH_REVISION
        new_marker["flash_gguf_revision"] = kandinsky_sr.FLASH_GGUF_REVISION
        marker.write_text(json.dumps(new_marker), encoding="utf-8")
        print(
            "Kandinsky ImageSR 2.0 Flash 2B (GGUF Q8_0 + TAEF1) installed. "
            "Use Tools & 3D → Kandinsky SR 2.0 upscale (Engine: Flash 2B). All inference runs offline.",
            flush=True,
        )
    else:
        kandinsky_sr.download_models()
        new_marker["revision"] = kandinsky_sr.MODEL_REVISION
        marker.write_text(json.dumps(new_marker), encoding="utf-8")
        print("Kandinsky ImageSR 2.0 installed. Use Tools & 3D → Kandinsky SR 2.0 upscale. "
              "All inference runs offline.", flush=True)


def install_comfyui_backend():
    target = addons.root("comfyui-backend")
    target.mkdir(parents=True, exist_ok=True)
    marker = target / "installed.json"
    marker.unlink(missing_ok=True)
    py = environment("comfyui-backend")
    constraints = target / "constraints.txt"
    extra_idx: list[str] = []
    if platform.system() == "Darwin":
        pip(py, "torch", "torchvision", "torchaudio")
        constraints.write_text("", encoding="utf-8")
    else:
        # PyTorch CUDA 12.8 supports Turing (RTX 2080 Ti), Ampere (RTX 3060),
        # Ada and Blackwell while enabling comfy-kitchen native INT8/W4A8 kernels.
        cu_url = "https://download.pytorch.org/whl/cu128"
        constraints.write_text(
            "torch==2.7.1+cu128\ntorchvision==0.22.1+cu128\ntorchaudio==2.7.1+cu128\n",
            encoding="utf-8",
        )
        print("Downloading & installing PyTorch CUDA 12.8 (~2.7 GB, this may take a few minutes)...", flush=True)
        pip(py, "torch==2.7.1+cu128", "torchvision==0.22.1+cu128", "torchaudio==2.7.1+cu128",
            "--index-url", cu_url)
        extra_idx = ["--extra-index-url", cu_url]
    _install_source("Comfy-Org/ComfyUI", addons.COMFYUI_BACKEND_COMMIT, target / "source")
    gguf_dir = target / "source" / "custom_nodes" / "ComfyUI-GGUF"
    gguf_dir.parent.mkdir(parents=True, exist_ok=True)
    _install_source("city96/ComfyUI-GGUF", addons.COMFYUI_GGUF_COMMIT, gguf_dir)
    pixel_dir = target / "source" / "custom_nodes" / "ComfyUI-Krea2-PixelHead"
    _install_source("Wither033/ComfyUI-Krea2-PixelHead", addons.COMFYUI_PIXELHEAD_COMMIT, pixel_dir)
    strata_dir = target / "source" / "custom_nodes" / "ComfyUI-StrataRing"
    _install_source("alexeyvolkoff/ComfyUI-StrataRing", addons.COMFYUI_STRATARING_COMMIT, strata_dir)
    pixel_head_dir = settings.model_repo_dir(addons.KREA2_PIXELHEAD_REPO) / "pixel_heads"
    pixel_head_dir.mkdir(parents=True, exist_ok=True)
    transfers.hf_hub_download(
        repo_id=addons.KREA2_PIXELHEAD_REPO,
        filename=addons.KREA2_PIXELHEAD_FILE,
        revision=addons.KREA2_PIXELHEAD_REVISION,
        local_dir=str(pixel_head_dir),
    )
    req_args = ["-c", constraints, *extra_idx] if constraints.read_text(encoding="utf-8").strip() else []
    pip(py, *req_args, "-r", target / "source" / "requirements.txt",
        "-r", gguf_dir / "requirements.txt")
    run(py, "-c",
        "import torch, gguf; "
        "dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'; "
        "print('ComfyUI backend ready:', torch.__version__, 'on', dev)")
    marker.write_text(json.dumps({
        "commit": addons.COMFYUI_BACKEND_COMMIT,
        "gguf_commit": addons.COMFYUI_GGUF_COMMIT,
        "pixelhead_commit": addons.COMFYUI_PIXELHEAD_COMMIT,
        "strataring_commit": addons.COMFYUI_STRATARING_COMMIT,
    }), encoding="utf-8")
    print("ComfyUI backend installed (+ ComfyUI-GGUF + Krea2-PixelHead + StrataRing). "
          "Turbo-Slop-Generator will auto-start it when you generate with ComfyUI.", flush=True)


def install_pbr():
    from atelier import pbr
    target = addons.root("pbr")
    target.mkdir(parents=True, exist_ok=True)
    marker = target / "installed.json"
    marker.unlink(missing_ok=True)
    py = environment("pbr")
    constraints = target / "constraints.txt"
    if platform.system() == "Darwin":
        pip(py, "torch", "torchvision")
        constraints.write_text("", encoding="utf-8")
    else:
        constraints.write_text("torch==2.7.1+cu128\ntorchvision==0.22.1+cu128\n", encoding="utf-8")
        print("Downloading & installing PyTorch CUDA 12.8 (~2.7 GB, cached across add-ons)...", flush=True)
        pip(py, "torch==2.7.1+cu128", "torchvision==0.22.1+cu128",
            "--index-url", "https://download.pytorch.org/whl/cu128")
    req_args = ["-c", constraints] if constraints.read_text(encoding="utf-8").strip() else []
    pip(py, *req_args, pbr.DIFFUSERS_SPEC, "transformers>=4.45,<5",
        "accelerate>=1.0,<2", "safetensors>=0.5,<0.8", "huggingface_hub>=0.26,<1",
        "numpy>=1.26,<3", "Pillow>=10.2,<13")
    wrapper = ROOT / "scripts/tools/run_pbr.py"
    run(py, wrapper, "--addon-root", target, "--probe")
    pbr.download_models()
    marker.write_text(json.dumps({
        "iid_revision": pbr.IID_REVISION,
        "normals_revision": pbr.NORMALS_REVISION,
    }), encoding="utf-8")
    print("AI PBR (Marigold IID + Normals) installed. Use Tools & 3D → PBR Maps.", flush=True)


def install_unlimited_svg():
    from atelier import unlimited_svg
    target = addons.root("unlimited-svg")
    target.mkdir(parents=True, exist_ok=True)
    marker = target / "installed.json"
    marker.unlink(missing_ok=True)
    py = environment("unlimited-svg")
    constraints = target / "constraints.txt"
    if platform.system() == "Darwin":
        pip(py, "torch", "torchvision")
        constraints.write_text("", encoding="utf-8")
    else:
        constraints.write_text("torch==2.7.1+cu128\ntorchvision==0.22.1+cu128\n", encoding="utf-8")
        print("Downloading & installing PyTorch CUDA 12.8 (~2.7 GB, cached across add-ons)...", flush=True)
        pip(py, "torch==2.7.1+cu128", "torchvision==0.22.1+cu128",
            "--index-url", "https://download.pytorch.org/whl/cu128")
    req_args = ["-c", constraints] if constraints.read_text(encoding="utf-8").strip() else []
    pip(
        py,
        *req_args,
        "transformers==4.46.3",
        "tokenizers==0.20.3",
        "safetensors>=0.5,<0.9",
        "einops>=0.8,<1",
        "addict>=2.4,<3",
        "easydict>=1.13,<2",
        "accelerate>=1.0,<2",
        "huggingface_hub>=0.26,<1",
        "Pillow>=10.2,<14",
    )
    wrapper = ROOT / "scripts/tools/run_unlimited_svg.py"
    run(py, wrapper, "--addon-root", target, "--probe")
    unlimited_svg.download_models()
    marker.write_text(json.dumps({
        "repo": unlimited_svg.REPO,
        "revision": unlimited_svg.REVISION,
    }), encoding="utf-8")
    print("Unlimited-SVG installed. Use Tools & 3D → Image to SVG.", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("tool", choices=[
        "seedvr2", "seedvr2-convrot", "kandinsky-sr", "pbr", "unlimited-svg", "comfyui-backend",
    ])
    parser.add_argument("--precision", choices=["int8", "w4a8"], default="w4a8")
    parser.add_argument("--variant", choices=["diffusers", "flash-gguf"], default="diffusers")
    parser.add_argument("--optimizations", action="store_true",
                        help="Install and test optional SeedVR2 Windows attention wheels.")
    args = parser.parse_args(argv)
    if args.optimizations and args.tool != "seedvr2":
        parser.error("--optimizations is available for seedvr2 only")
    settings.configure_local_caches(create=True)
    {"seedvr2": install_seed_optimizations if args.optimizations else install_seed,
     "kandinsky-sr": lambda: install_kandinsky_sr(args.variant),
     "pbr": install_pbr,
     "unlimited-svg": install_unlimited_svg,
     "comfyui-backend": install_comfyui_backend,
     "seedvr2-convrot": lambda: install_seed_convrot(args.precision)}[args.tool]()


if __name__ == "__main__":
    main()
