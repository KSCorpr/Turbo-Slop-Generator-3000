#!/usr/bin/env python3
"""Installe les outils du Toolkit (Python embarqué, aucune commande à taper).

O utils / Tools :
  depth   -> Depth Anything 3 (DA3-SMALL) : carte de profondeur.
  bg      -> BiRefNet (ZhengPeng7/BiRefNet) : suppression d'arrière-plan (PNG transparent).
  sam     -> Segment Anything (facebook/sam-vit-base) : extraction d'objet au clic.
  describe -> Qwen2.5-VL-3B : image → prompt.

Réutilise les helpers torch CUDA de _torch_setup (build adaptée au GPU,
sans verrouiller de DLL). Lançable depuis l'interface ou en ligne :
    python scripts/setup_tools.py depth
"""
from __future__ import annotations

import argparse
import importlib.metadata
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from atelier import settings  # noqa: E402
from _torch_setup import ensure_torch_cuda, pin_numpy, sh  # noqa: E402

# Depth Anything 3 Small (~137 Mo) : pure PyTorch, pas besoin de pycolmap/open3d/xformers.
DEPTH_REPO = "depth-anything/DA3-SMALL"
DEPTH_REVISION = "e08cab65ca0ec38e7826075418411ab90cab4da3"
DEPTH_SOURCE_REPO = "ByteDance-Seed/depth-anything-3"
DEPTH_SOURCE_COMMIT = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
# BiRefNet (~444 Mo) : détourage haute précision sous licence MIT.
BG_REPO = "ZhengPeng7/BiRefNet"
BG_REVISION = "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"
BG_DEFAULT_VARIANT = "hr-matting"
BG_VARIANTS: dict[str, dict[str, str]] = {
    "hr-matting": {
        "repo": "ZhengPeng7/BiRefNet_HR-matting",
        "revision": "5d6b6f8adcb5b417c871b1d84ceaae9871355b7f",
        "subdir": "model_hr_matting",
        "label": "BiRefNet HR Matting · 2048 px (best for 8K · soft hair & edges)",
    },
    "dynamic-matting": {
        "repo": "ZhengPeng7/BiRefNet_dynamic-matting",
        "revision": "074df545be87034e74a96bf71566ecbbc4c15f0a",
        "subdir": "model_dynamic_matting",
        "label": "BiRefNet Dynamic Matting · aspect-preserving up to 3072 px",
    },
    "hr-general": {
        "repo": "ZhengPeng7/BiRefNet_HR",
        "revision": "a7a562f6fd16021180f2f4348f4de003a2d3d1e1",
        "subdir": "model_hr_general",
        "label": "BiRefNet HR General · 2048 px (crisp hard edges / products)",
    },
    "standard": {
        "repo": BG_REPO,
        "revision": BG_REVISION,
        "subdir": "model",
        "label": "BiRefNet Standard · 1024 px (legacy fast)",
    },
}
# Segment Anything (base, ~375 Mo) via transformers, depuis HF.
SAM_REPO = "facebook/sam-vit-base"
DESCRIBE_REPO = "Qwen/Qwen2.5-VL-3B-Instruct"
# Épinglage PROPRE à cet outil, plus serré que le pin global : 4.45 suffirait
# aux autres add-ons mais ne connaît pas ce modèle, et l'échec serait un
# « KeyError: qwen2_5_vl » incompréhensible au premier clic.
DESCRIBE_TRANSFORMERS_PIN = "transformers>=4.49,<4.50"
# Compatibility constraint for older shared Python installations: recent
# diffusers imports can break Transformers with the Pascal-compatible Torch.
# Isolated restoration and 3D runtimes manage their own dependencies.
DIFFUSERS_PIN = "diffusers==0.33.1"

# NumPy < 2 : impose par notre socle torch 2.4.1 / torchvision 0.19.
# Le passer DANS la commande pip (au lieu de le re-figer apres coup avec
# pin_numpy) change tout : le resolveur choisit alors lui-meme une version
# d'opencv-python compatible avec numpy 1.x, au lieu qu'on installe la derniere
# puis qu'on casse sa dependance en redescendant numpy. On ne devine plus la
# borne d'opencv — pip la trouve.
NUMPY_PIN = "numpy>=1.24,<2"
SPANDREL_PIN = "spandrel>=0.4,<0.5"

# transformers : borne BASSE pour les add-ons qui l'utilisent, borne HAUTE dictée par torch.
TRANSFORMERS_PIN = "transformers>=4.45,<4.50"

# Paquets dont on IMPOSE la version, quoi qu'en disent les requirements amont.
# Tous les add-ons partagent un seul Python : ce qui n'est pas borne ici finit
# par etre decide par le dernier « pip install » lance.
_PINS = {"diffusers": DIFFUSERS_PIN, "numpy": NUMPY_PIN,
         "transformers": TRANSFORMERS_PIN}


def _shared_constraints(folder: Path) -> Path:
    constraints = folder / "torch-constraints.txt"
    pins = [TRANSFORMERS_PIN, NUMPY_PIN]
    for package in ("torch", "torchvision", "torchaudio"):
        try:
            pins.append(f"{package}=={importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            pass
    constraints.write_text("\n".join(pins) + "\n", encoding="utf-8")
    return constraints


def _download_github_source(repo: str, commit: str, target: Path) -> None:
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp)
        archive = stage / "src.zip"
        urllib.request.urlretrieve(f"https://github.com/{repo}/archive/{commit}.zip", archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(stage / "unpacked")
        root_dir = next((stage / "unpacked").iterdir())
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(root_dir), target)


def install_depth():
    tool_dir = settings.ROOT / "tools_repo" / "depth"
    model_dir = tool_dir / "model"
    source_dir = tool_dir / "source"
    tool_dir.mkdir(parents=True, exist_ok=True)
    ensure_torch_cuda()
    print("Installing Depth Anything 3 dependencies…")
    with tempfile.TemporaryDirectory(prefix="da3 setup ") as tmp:
        constraints = _shared_constraints(Path(tmp))
        sh([sys.executable, "-m", "pip", "install", "-c", str(constraints),
            "addict", "omegaconf", "einops", "opencv-python-headless<4.12",
            "imageio", "safetensors", "huggingface_hub", "tqdm", "pillow", NUMPY_PIN])
    print(f"Downloading Depth Anything 3 runtime ({DEPTH_SOURCE_REPO})…")
    _download_github_source(DEPTH_SOURCE_REPO, DEPTH_SOURCE_COMMIT, source_dir)
    print(f"\nDownloading Depth Anything 3 model ({DEPTH_REPO})…")
    from atelier.transfers import model_snapshot_download
    model_snapshot_download(repo_id=DEPTH_REPO, local_dir=str(model_dir))
    pin_numpy()
    print("\n[OK] Depth Anything 3 (DA3-SMALL) installed.")


def install_bg(variant: str = BG_DEFAULT_VARIANT):
    spec = BG_VARIANTS.get(variant)
    if spec is None:
        raise ValueError(f"Unknown BiRefNet variant: {variant} (expected: {', '.join(BG_VARIANTS)})")
    model_dir = settings.ROOT / "tools_repo" / "bg" / spec["subdir"]
    ensure_torch_cuda()
    print("Installing BiRefNet dependencies (transformers, timm, kornia)…")
    with tempfile.TemporaryDirectory(prefix="birefnet setup ") as tmp:
        constraints = _shared_constraints(Path(tmp))
        sh([sys.executable, "-m", "pip", "install", "-c", str(constraints),
            TRANSFORMERS_PIN, NUMPY_PIN, "timm", "kornia", "einops", "scipy", "scikit-image", "pillow"])
    repo = spec["repo"]
    revision = spec["revision"]
    print(f"\nDownloading the background-removal model ({repo})…")
    from atelier.transfers import model_snapshot_download
    model_snapshot_download(repo_id=repo, revision=revision, local_dir=str(model_dir))
    pin_numpy()
    print(f"\n[OK] {spec['label']} installed. Available in the Toolkit tab.")


def install_sam():
    model_dir = settings.ROOT / "tools_repo" / "sam" / "model"
    ensure_torch_cuda()
    print("Installation de transformers…")
    sh([sys.executable, "-m", "pip", "install",
        TRANSFORMERS_PIN, NUMPY_PIN, "pillow"])
    print(f"\nDownloading Segment Anything ({SAM_REPO})…")
    from atelier.transfers import model_snapshot_download
    model_snapshot_download(repo_id=SAM_REPO, local_dir=str(model_dir))
    pin_numpy()
    print("\n[OK] Segment Anything installed. Available in the Toolkit tab.")


def install_describe():
    model_dir = settings.ROOT / "tools_repo" / "describe" / "model"
    ensure_torch_cuda()
    print("Installation de transformers + accelerate…")
    sh([sys.executable, "-m", "pip", "install",
        DESCRIBE_TRANSFORMERS_PIN, NUMPY_PIN, "accelerate", "safetensors",
        "pillow"])
    print(f"\nDownloading the image → prompt model ({DESCRIBE_REPO}, "
          f"~7.5 GB)…")
    from atelier.transfers import snapshot_download
    snapshot_download(repo_id=DESCRIBE_REPO, local_dir=str(model_dir),
                      allow_patterns=["*.json", "*.safetensors", "*.txt",
                                      "tokenizer*", "vocab*", "merges*",
                                      "preprocessor*", "chat_template*"])
    pin_numpy()
    print("\n[OK] Image → prompt installed. Tools tab → “📝 Image → prompt”.")


def install_spandrel():
    """Install the modern upscaler runtime without downloading face models."""
    torch_probe = subprocess.run(
        [sys.executable, "-c", "import torch"], stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, timeout=120)
    if torch_probe.returncode != 0:
        ensure_torch_cuda()
    # Keep the working GPU build: torchvision/timm resolution must not replace
    # Torch with a newer build that drops support for the user's card.
    with tempfile.TemporaryDirectory(prefix="spandrel setup ") as temporary:
        constraints = Path(temporary) / "constraints.txt"
        pins = []
        for package in ("torch", "torchvision"):
            try:
                pins.append(f"{package}=={importlib.metadata.version(package)}")
            except importlib.metadata.PackageNotFoundError:
                pass
        constraints.write_text("\n".join(pins) + "\n", encoding="utf-8")
        print("Installing the modern upscaler runtime (Spandrel)…", flush=True)
        sh([sys.executable, "-m", "pip", "install", "-c", str(constraints),
            SPANDREL_PIN, NUMPY_PIN, "pillow"])
    sh([sys.executable, "-c",
        "from spandrel import ImageModelDescriptor, ModelLoader; "
        "import torch,numpy as np; torch.from_numpy(np.zeros((1,),dtype=np.float32)); "
        "print('Spandrel ready; Torch '+torch.__version__)"])


def ensure_spandrel():
    """Probe in a child before installation so Torch DLLs stay unlocked."""
    probe = subprocess.run(
        [sys.executable, "-c", "from spandrel import ImageModelDescriptor, ModelLoader; "
         "import torch,numpy as np; torch.from_numpy(np.zeros((1,),dtype=np.float32))"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace", timeout=120)
    if probe.returncode == 0:
        return
    print("Modern upscaler dependencies missing or unavailable; preparing Spandrel…", flush=True)
    print(probe.stdout.strip(), flush=True)
    install_spandrel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tool", choices=["depth", "bg", "sam", "describe", "spandrel"])
    ap.add_argument("--variant", default=BG_DEFAULT_VARIANT, choices=list(BG_VARIANTS),
                    help="BiRefNet checkpoint variant (used with 'bg').")
    args = ap.parse_args()
    settings.configure_hf_env()
    if args.tool == "depth":
        install_depth()
    elif args.tool == "bg":
        install_bg(args.variant)
    elif args.tool == "sam":
        install_sam()
    elif args.tool == "describe":
        install_describe()
    elif args.tool == "spandrel":
        install_spandrel()


if __name__ == "__main__":
    main()
