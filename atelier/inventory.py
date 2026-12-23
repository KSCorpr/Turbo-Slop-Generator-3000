"""Inventaire de tout ce qui s'installe sur le disque : moteurs, modèles,
add-ons du Toolkit, LoRA, sorties, temporaires.

Sert au gestionnaire « 🧹 Gestion & nettoyage » : lister ce qui occupe de la
place, avec sa taille, et permettre de le supprimer sélectivement. Aucun
chemin hors du dossier du projet n'est jamais listé ni supprimé.
"""
from __future__ import annotations

import shutil
import os
from dataclasses import dataclass, field
from pathlib import Path

from . import addons, registry, settings, taesd
from .engine import tools, trellis


@dataclass
class Item:
    key: str
    label: str
    category: str
    paths: list[Path] = field(default_factory=list)
    note: str = ""
    protected: bool = False        # supprimable, mais on prévient (données perso)

    @property
    def size(self) -> int:
        seen: set = set()
        return sum(path_size(p, seen=seen) for p in self.paths)

    @property
    def installed(self) -> bool:
        return any(p.exists() for p in self.paths)


def path_size(p: Path, *, seen=None) -> int:
    """Taille d'un fichier ou d'un dossier (récursif), 0 s'il n'existe pas."""
    try:
        if p.is_file():
            st=p.stat()
            key=(st.st_dev,st.st_ino)
            if seen is not None:
                if key in seen:
                    return 0
                seen.add(key)
            return st.st_size
        if p.is_dir():
            total = 0
            pending = [p]
            while pending:
                folder = pending.pop()
                try:
                    with os.scandir(folder) as entries:
                        for entry in entries:
                            try:
                                if entry.is_dir(follow_symlinks=False):
                                    # Windows junctions can lead back to a parent.
                                    if not getattr(os.path, "isjunction", lambda _: False)(entry.path):
                                        pending.append(entry.path)
                                elif entry.is_file(follow_symlinks=False):
                                    st=entry.stat(follow_symlinks=False)
                                    key=(st.st_dev,st.st_ino)
                                    if seen is None or key not in seen:
                                        total += st.st_size
                                        if seen is not None:
                                            seen.add(key)
                            except OSError:
                                continue
                except OSError:
                    continue
            return total
    except OSError:
        pass
    return 0


def human(n: int) -> str:
    if n <= 0:
        return "—"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            # Les octets s'écrivent en entier : « 512.0 B » n'a pas de sens.
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} TB"


def _engine_sdcpp_paths() -> list[Path]:
    """Binaire + DLL de sd.cpp dans bin/ (hors sous-dossier trellis)."""
    if not settings.BIN_DIR.is_dir():
        return []
    out = []
    for p in settings.BIN_DIR.iterdir():
        if p.name.lower() == "trellis":
            continue
        out.append(p)
    return out


def _model_dirs_for(model: registry.BaseModel) -> list[Path]:
    """Dossiers de dépôt HF utilisés par un modèle du catalogue."""
    dirs: list[Path] = []
    for repo in sorted(registry.model_repos(model)):
        if not repo:
            continue
        d = settings.model_repo_dir(repo)
        if d not in dirs:
            dirs.append(d)
    return dirs


def items(prefs: dict | None = None) -> list[Item]:
    """Tout ce qui peut occuper de la place, groupé par catégorie."""
    prefs = prefs or settings.load_prefs()
    out: list[Item] = []

    # --- Moteurs -----------------------------------------------------------
    out.append(Item(
        "engine_sdcpp", "stable-diffusion.cpp engine (sd-cli + DLLs)", "Engines",
        _engine_sdcpp_paths(),
        note="Reinstallable: install.bat / update.bat."))
    out.append(Item(
        "engine_trellis", "trellis.cpp engine (image → 3D)", "Engines",
        [trellis.TRELLIS_BIN_DIR],
        note="Reinstallable: the “Image → 3D” tab."))
    for name, label in (("seedvr2", "SeedVR2 classic"), ("seedvr2-convrot", "SeedVR2 ConvRot")):
        folder = addons.root(name)
        out.append(Item(f"engine_{name}", f"{label} runtime", "Engines",
                        [folder / part for part in (".venv", "source", "comfy", "installed.json", "ffmpeg")],
                        note="Reinstallable: SeedVR2 → Install / repair."))

    # --- Modèles du catalogue ---------------------------------------------
    out.append(Item("engine_kandinsky_sr", "Kandinsky ImageSR 2.0 runtime", "Engines",
                    [addons.root("kandinsky-sr") / part for part in
                     (".venv", "source", "installed.json", "constraints.txt")],
                    note="Reinstallable: Models → Kandinsky ImageSR 2.0 → Install / repair."))
    out.append(Item("kandinsky_sr_models", "Kandinsky ImageSR 2.0 legacy BF16 weights (~10.42 GB)", "Models",
                    [addons.root("kandinsky-sr") / "models"],
                    note="Legacy Diffusers BF16 transformer + FLUX.1-schnell VAE (MIT + Apache-2.0)."))
    from . import kandinsky_sr as _ksr, pbr as _pbr
    out.append(Item("kandinsky_sr_gguf", "Kandinsky ImageSR 2.0 · Native GGUF Q8_0 (~4.11 GB)", "Models",
                    [_ksr.gguf_dir()],
                    note="Official GGUF Q8_0 (×1/×2/×4) + FLUX.1-schnell VAE for native sd.cpp (100% VRAM on 11–12 GB)."))
    out.append(Item("kandinsky_sr_flash_native", "Kandinsky ImageSR 2.0 Flash 2B · Native INT8 ConvRot (~2.1 GB)", "Models",
                    [_ksr.flash_native_dir()],
                    note="Official MIT Flash 2B INT8 ConvRot for native sd.cpp (zero PyTorch venv; reuses shared FLUX VAE)."))
    out.append(Item("kandinsky_sr_flash", "Kandinsky ImageSR 2.0 Flash 2B · PyTorch GGUF Q8_0 (~2.2 GB)", "Models",
                    [_ksr.flash_gguf_dir(), _ksr.flash_model_dir(), _ksr.taef1_dir()],
                    note="Official MIT Flash 2B GGUF Q8_0 + configs/VAE + optional TAEF1 fast preview VAE."))
    out.append(Item("engine_pbr", "PBR Maps AI runtime (Marigold v1)", "Engines",
                    [addons.root("pbr") / part for part in
                     (".venv", "installed.json", "constraints.txt")],
                    note="Reinstallable: Models or Tools & 3D → PBR Maps."))
    out.append(Item("pbr_tatami_models", "Comfy Tatami PBR weights (Native sd.cpp · Qwen-Edit Q4_K_M + 5 LoRAs + VAEs)", "Models",
                    [_pbr.tatami_base_dir(), _pbr.tatami_dir()],
                    note="Apache-2.0/CC0 native sd.cpp PBR decomposition weights (zero PyTorch venv; ~22.3 GB)."))
    out.append(Item("pbr_models", "PBR Maps AI weights (~4.31 GB · Marigold IID + Normals)", "Models",
                    [addons.root("pbr") / "models"],
                    note="FP16 Albedo/Roughness/Metallic + Normals weights (shared VAE & text encoder)."))
    out.append(Item("engine_comfyui_backend", "ComfyUI backend runtime (+ ComfyUI-GGUF)", "Engines",
                    [addons.root("comfyui-backend") / part for part in
                     (".venv", "source", "installed.json", "constraints.txt")],
                    note="Reinstallable: Settings → Generation backend → ComfyUI → Install / update."))
    folder = addons.root("sam2")
    out.append(Item("engine_sam2", "SAM 2.1 runtime", "Engines",
                    [folder / part for part in (".venv", "source", "installed.json", "constraints.txt")],
                    note="Reinstallable: Toolkit → Cut out (SAM)."))
    out.append(Item("sam2_models", "SAM 2.1 small weights (~184 MB)", "Models",
                    [folder / "model"], note="Shared by click-to-cutout segmentation."))
    # Deux modèles peuvent vivre dans les MÊMES dossiers de dépôt (variantes
    # d'une même famille partageant encodeur ou VAE). Un dossier n'est listé
    # qu'une fois — sinon on compterait sa taille deux fois — mais l'élément
    # porte alors le nom de TOUS les modèles concernés : supprimer les efface
    # tous, et il faut que ce soit écrit avant le clic, pas découvert après.
    seen: dict[Path, int] = {}          # dossier -> index de l'élément porteur
    shared_names: dict[int, list[str]] = {}
    for m in registry.load_base_models(prefs):
        model_dirs = _model_dirs_for(m)
        new = [d for d in model_dirs if d not in seen]
        if new:
            idx = len(out)
            out.append(Item(f"model_{m.id}", f"Model — {m.name}", "Models",
                            new,
                            note="Downloadable again: Model catalog."))
            shared_names[idx] = [m.name]
            for d in new:
                seen[d] = idx
        elif model_dirs:
            # Entièrement contenu dans des dossiers déjà listés : on l'ajoute au
            # nom de l'élément porteur au lieu de le faire disparaître.
            idx = seen[model_dirs[0]]
            shared_names[idx].append(m.name)
    for idx, names in shared_names.items():
        if len(names) > 1:
            out[idx].label = "Models — " + " + ".join(names)
            out[idx].note = ("⚠️ Folders SHARED by these models: deleting "
                             "them removes them all. Downloadable again: "
                             "Model catalog.")

    # --- Autres modèles ----------------------------------------------------
    for spec in taesd.SPECS.values():
        out.append(Item("taesd_"+spec.key, "TAESD / "+spec.name, "Models", [spec.path().parent],
                        note="Shared tiny autoencoder. Reinstallable from Models → TAESD."))
    out.append(Item("upscalers", "Upscalers ESRGAN (GGUF)", "Models",
                    [registry.upscalers_dir()],
                    note="Optional upscalers for the image engine and high-resolution passes."))
    out.append(Item("seedvr2_models", "SeedVR2 weights (shared classic / ConvRot)", "Models",
                    [addons.root("seedvr2") / "models"],
                    note="Downloads on first restoration. Both runtimes share this cache."))
    out.append(Item("trellis_models", "TRELLIS.2 / Pixal3D weights (GGUF)",
                    "Models", [trellis.MODELS_DIR],
                    note="Reinstallable: the “Image → 3D” tab."))

    # --- Add-ons du Toolkit (PyTorch) -------------------------------------
    out += [
        Item("tool_depth", "Toolkit — Depth Anything 3 (DA3-SMALL)", "Toolkit add-ons",
             [tools.TOOLS_DIR / "depth"], note="Reinstallable in one click."),
        Item("tool_bg", "Toolkit — Background removal (BiRefNet HR / Matting)", "Toolkit add-ons",
             [tools.TOOLS_DIR / "bg"], note="Reinstallable in one click (MIT)."),
        Item("tool_sam", "Toolkit — SAM cut-out", "Toolkit add-ons",
             [tools.SAM_MODEL_DIR], note="Reinstallable in one click."),
        Item("tool_describe", "Toolkit — Image → prompt (~7.5 GB)",
             "Toolkit add-ons", [tools.DESCRIBE_MODEL_DIR],
             note="Reinstallable in one click."),
    ]

    # Removed features stay manageable without deleting downloaded user data
    # during an app update. Shared active encoders and VAEs are excluded.
    retired = [
        ("idol", "Idol weights", settings.model_repo_dir("speridlabs/idol")),
        ("idol_turbo", "Idol Turbo adapter", settings.model_repo_dir("akhaliq/idol-turbo")),
        ("idol_dino", "Idol DINOv3 weights", settings.model_repo_dir("facebook/dinov3-vith16plus-pretrain-lvd1689m")),
        ("idol_vae", "Idol FLUX.2-dev VAE", settings.model_repo_dir("black-forest-labs/FLUX.2-dev") / "vae"),
        ("ltx_gguf", "LTX 2.5 diffusion", settings.model_repo_dir("vantagewithai/LTX-2.5-GGUF")),
        ("ltx_components", "LTX 2.5 encoder and VAE", settings.model_repo_dir("Lightricks/LTX-2.5")),
        ("fastwan_gguf", "FastWan 2.2 5B diffusion", settings.model_repo_dir("Green-Sky/FastWan2.2-TI2V-5B-FullAttn-GGUF")),
        ("fastwan_t5", "FastWan 2.2 UMT5 encoder", settings.model_repo_dir("city96/umt5-xxl-encoder-gguf")),
        ("fastwan_vae", "FastWan 2.2 Wan VAE", settings.model_repo_dir("Comfy-Org/Wan-2.2")),
        ("flux3", "Flux.3 diffusion", settings.model_repo_dir("akhaliq/flux-3-image-klein-sd-gguf")),
        ("zimage", "Z-Image diffusion", settings.model_repo_dir("leejet/Z-Image-Turbo-GGUF")),
        ("zimage_native", "Z-Image native weights / VAE", settings.model_repo_dir("Comfy-Org/z_image_turbo")),
        ("zimage_encoder", "Z-Image text encoder", settings.model_repo_dir("unsloth/Qwen3-4B-Instruct-2507-GGUF")),
        ("taef1", "Z-Image tiny autoencoder", settings.model_repo_dir("madebyollin/taef1")),
        ("triposplat", "TripoSplat weights and encoders", settings.model_repo_dir("VAST-AI/TripoSplat")),
        ("ideogram46_gguf", "Ideogram 4.6 Dev GGUF weights", settings.model_repo_dir("leejet/Ideogram-4.6-dev-GGUF")),
        ("ideogram46_comfy", "Ideogram 4.6 Dev INT8 weights", settings.model_repo_dir("ideogram-ai/Ideogram-4.6-dev-Comfy")),
        ("kromoss", "Kromoss weights & small VAE", settings.model_repo_dir("lodestones/Kromoss")),
        ("kromoss_dmd2", "Kromoss DMD2 8-step LoRA", settings.LORA_DIR / "kromoss-dmd2"),
        ("juggernaut_moss", "Juggernaut Moss Turbo weights", settings.model_repo_dir("Kandoo/Juggernaut-Moss-Turbo-Beta")),
        ("adetailer", "ADetailer detectors", settings.MODELS_DIR / "adetailer"),
    ] + [(name, label, settings.ROOT / "tools_repo" / name) for name, label in (
        ("upscale", "SDXL creative upscale (including custom checkpoints)"),
        ("vosr", "VOSR 2.0 restoration runtime & weights"),
        ("vsr2", "Kandinsky VSR 2.0 runtime & weights"),
        ("steppe", "Steppe-Wan2.1 runtime & weights"),
        ("splat", "Capture splats (COLMAP + Brush)"),
        ("image-splats", "Image splats (TripoSplat runtime)"),
        ("enhance", "Prompt improver"), ("face", "Face restoration"),
        ("clip", "CLIP layer naming"), ("qwen-layered", "Qwen-Image-Layered"),
        ("svg", "SVG tracing / LayerTracer"), ("hivg", "HiVG"), ("omnisvg", "OmniSVG"),
        ("unlimited-svg", "Unlimited-SVG runtime & weights"))]
    for key, label, path in retired:
        if path.exists():
            out.append(Item("retired_" + key, label + " — removed", "Removed features", [path],
                            note="No longer used by the app. Optional cleanup; generated images are kept.",
                            protected=key == "upscale"))

    # --- Données utilisateur (prudence) -----------------------------------
    out += [
        Item("loras", "Installed LoRAs", "Your data", [settings.LORA_DIR],
             note="⚠️ Your local LoRA files.",
             protected=True),
        Item("custom", "Custom models (models/custom)", "Your data",
             [settings.CUSTOM_DIR],
             note="⚠️ Files you dropped in or converted by hand.", protected=True),
        Item("outputs", "Generated images & 3D (outputs/)", "Your data",
             [settings.OUTPUT_DIR],
             note="⚠️ Your creations.", protected=True),
        Item("tmp", "Temporary files (tmp/)", "Your data",
             [settings.TMP_DIR],
             note="Preview caches, working files and the interface's image "
                  "cache. Safe with the application CLOSED; while it is "
                  "running, images already on screen turn into broken icons "
                  "until the page is reloaded."),
        Item("cache", "App caches (.cache/ — uv, pip, Hugging Face, Torch, Triton)", "Your data",
             [settings.CACHE_DIR],
             note="Local package/wheel and JIT caches kept inside the app folder "
                  "for fast same-drive hardlinks. Safe to clear when closed; "
                  "models and Python runtimes are not affected."),
    ]
    return out


def by_key(key: str, prefs: dict | None = None) -> Item | None:
    return next((i for i in items(prefs) if i.key == key), None)


def total_size(prefs: dict | None = None) -> int:
    seen=set()
    return sum(path_size(p,seen=seen) for i in items(prefs) for p in i.paths)


def reclaimable_size(path):
    """Bytes freed only when this deletion removes the last hard link."""
    path=Path(path)
    counts={}
    candidates=[path] if path.is_file() else []
    if path.is_dir():
        for folder,dirs,files in os.walk(path,followlinks=False):
            dirs[:]=[d for d in dirs if not Path(folder,d).is_symlink() and
                     not getattr(os.path,"isjunction",lambda _:False)(Path(folder,d))]
            candidates.extend(Path(folder,f) for f in files)
    for file in candidates:
        if file.is_symlink():
            continue
        try:
            st=file.stat()
            key=(st.st_dev,st.st_ino)
            size,links,n=counts.get(key,(st.st_size,st.st_nlink,0))
            counts[key]=(size,links,n+1)
        except OSError:
            continue
    return sum(size for size,links,n in counts.values() if n >= links)


def delete(keys: list[str], prefs: dict | None = None) -> tuple[list[str], int]:
    """Supprime les éléments désignés. Retourne (messages, octets libérés).

    Sécurité : on ne supprime QUE des chemins situés sous le dossier du projet.
    """
    msgs: list[str] = []
    freed = 0
    root = settings.ROOT.resolve()
    table = {i.key: i for i in items(prefs)} if keys else {}
    for key in keys or []:
        item = table.get(key)
        if item is None:
            msgs.append(f"• {key}: unknown, ignored.")
            continue
        if not item.installed:
            msgs.append(f"• {item.label}: nothing to delete.")
            continue
        size = item.size
        ok = 0
        for p in item.paths:
            try:
                rp = p.resolve()
            except OSError:
                continue
            if root not in rp.parents and rp != root:
                msgs.append(f"• {item.label}: path outside the project ignored ({p}).")
                continue
            if rp == root:
                continue
            try:
                reclaimable=reclaimable_size(rp)
                if rp.is_dir():
                    shutil.rmtree(rp, ignore_errors=True)
                elif rp.exists():
                    rp.unlink()
                if rp.exists():
                    msgs.append(f"• {item.label}: some files remain in {p.name}.")
                    continue
                freed += reclaimable
                ok += 1
            except OSError as exc:
                msgs.append(f"• {item.label}: failed on {p.name} ({exc}).")
        if ok:
            msgs.append(f"✓ {item.label} removed ({human(size)} logical file size; shared data may remain).")
    # Les dossiers de base doivent continuer d'exister.
    settings.ensure_dirs()
    return msgs, freed
