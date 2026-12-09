"""Pipeline de génération : assemble un GenRequest depuis la bibliothèque, les
préférences matérielles et les LoRA, puis lance stable-diffusion.cpp.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Callable

from .. import hardware, registry, settings, system_profile, taesd, sage_attention, moss_dmd as moss_adapter
from .. import (
    h3_image_fidelity as h3_fidelity_adapter,
    h3_image_pdmd as h3_pdmd_adapter,
    kromoss,
    krea_distill as krea_adapter,
    krea_realism_v2 as krea_rv2_adapter,
)
from . import comfy_backend, sdcpp
from .sdcpp import GenRequest

# Official build 896 includes the Qwen 2.1 RGBA input fix; the supported CLI
# flags alone cannot distinguish an older binary from one that loads the model.
QWEN21_MIN_BUILD = 896
QWEN21_PREVIEW_BUILD = 901


def _engine_build_number() -> int | None:
    try:
        data = json.loads((settings.BIN_DIR / "engine-manifest.json").read_text(
            encoding="utf-8"))
        tag = data.get("tag") if isinstance(data, dict) else None
    except (OSError, ValueError, TypeError):
        return None  # Un binaire manuel sera validé par sd.cpp lui-même.
    match = re.fullmatch(r"master[-_](\d+)(?:[-_].*)?", tag, re.I) \
        if isinstance(tag, str) else None
    return int(match.group(1)) if match else None


def _check_engine_build(model: registry.BaseModel) -> None:
    minimum = int(model.defaults.get("min_engine_build") or 0)
    if not minimum:
        return
    build = _engine_build_number()
    if build is not None and build < minimum:
        raise sdcpp.EngineError(
            f"{model.name} needs sd.cpp build {minimum} or newer. "
            "Run update.bat (or ./update.sh on Linux/Mac), then restart the app.")


def _check_qwen_engine(model: registry.BaseModel,
                       preview_path: Path | None = None) -> None:
    if model.family != "qwen21":
        return
    build = _engine_build_number()
    if build is None:
        return  # Manually installed engine: sd.cpp will validate the model.
    if build < QWEN21_MIN_BUILD:
        raise sdcpp.EngineError(
            f"Qwen Image 2.1 needs sd.cpp build {QWEN21_MIN_BUILD} or newer. "
            "Run update.bat (or ./update.sh on Linux/Mac).")
    if preview_path is not None and build < QWEN21_PREVIEW_BUILD:
        raise sdcpp.EngineError(
            "Qwen Image 2.1 live preview at every step needs sd.cpp build "
            f"{QWEN21_PREVIEW_BUILD} or newer. Run update.bat (or ./update.sh "
            "on Linux/Mac) to update the engine.")


def _check_tokenizer_engine(model: registry.BaseModel, sd_cli: Path) -> None:
    if (any(c.role == "tokenizer" and not c.optional for c in model.components)
            and "--tokenizer" not in sdcpp.supported_options(sd_cli)):
        raise sdcpp.EngineError(
            f"{model.name} requires an engine with --tokenizer. Run update.bat "
            "(or ./update.sh on Linux/Mac), then restart the app.")


def cancel() -> str:
    """Annule la génération en cours."""
    msg = sdcpp.cancel_active()
    prefs = settings.load_prefs()
    if prefs.get("generation_backend") == "comfyui":
        if comfy_backend.interrupt(prefs.get("comfyui_url")):
            return "ComfyUI generation cancelled."
    return msg


def list_custom_models() -> list[str]:
    """Noms des fichiers de modèle déposés dans models/custom/ (téléchargés
    manuellement ailleurs)."""
    settings.ensure_dirs()
    out = []
    for p in sorted(settings.CUSTOM_DIR.glob("*")):
        if p.suffix.lower() in (".gguf", ".safetensors", ".sft", ".pth", ".ckpt"):
            out.append(p.name)
    return out


def custom_path(name: str | None) -> Path | None:
    if not name:
        return None
    p = settings.CUSTOM_DIR / name
    return p if p.is_file() else None


def list_loras() -> list[str]:
    """Noms des LoRA disponibles dans loras/ (sans extension)."""
    settings.ensure_dirs()
    out = []
    for p in sorted(settings.LORA_DIR.glob("*")):
        if p.suffix.lower() in (".safetensors", ".gguf", ".ckpt", ".pt"):
            out.append(p.stem)
    return out


def _component(model: registry.BaseModel, role: str) -> Path | None:
    comp = next((c for c in model.components if c.role == role), None)
    if comp is None:
        return None
    return registry.resolve_component_path(comp)


_SLOW_ENCODER_GPU = (
    "ℹ️ Text encoder moved back onto the generation GPU: the secondary card "
    "has no tensor cores and runs fp16 at a fraction of its speed (Pascal: "
    "1/64). It remains perfect for STORING weights, not for computing on "
    "them.")


# Réserve creusée par la reprise après OOM sous auto-fit. 3 Gio et non 1 : le
# but n'est pas de frôler la limite une seconde fois mais de faire basculer un
# module entier hors de la carte, et le module le plus petit (le VAE) pèse déjà
# plus d'un gigaoctet une fois son espace de calcul compté.
_OOM_RELIEF_SPARE_GIB = 3.0


def _te_on_cpu(params_backend: str) -> str:
    """La même résidence, mais avec l'encodeur en RAM.

    Utilisé par la reprise après OOM. On réécrit le champ `te=` au lieu de le
    concaténer : `"…,te=cuda1,te=cpu"` laisserait sd.cpp arbitrer selon son
    ordre de parsing, ce qui est précisément le genre de dépendance qu'on
    évite partout ailleurs.
    """
    if not params_backend:
        return ""
    parts = [p for p in params_backend.split(",") if not p.startswith("te=")]
    return ",".join([*parts, "te=cpu"])


def encoder_gpu_too_slow(enc_index: int | None,
                         gen_index: int | None) -> bool:
    """La 2e carte est-elle un mauvais endroit pour CALCULER l'encodeur ?

    Le partage d'encodeur a été pensé comme du stockage : la carte secondaire
    tient des poids que la principale n'a plus la place de garder. Mais elle
    les calcule aussi — et sur une Pascal grand public le fp16 tourne à 1/64
    de la vitesse fp32, ce qui transformait un encodage d'une seconde en
    trente-huit. On suit les TENSOR CORES, pas les noms de cartes : c'est le
    même critère que pour la flash-attention, et il ne se trompe pas sur les
    GTX 16xx.
    """
    if enc_index is None or gen_index is None or enc_index == gen_index:
        return False
    gpus = {g.index: g for g in hardware.detect_gpus()}
    enc, gen = gpus.get(enc_index), gpus.get(gen_index)
    if enc is None or gen is None:
        return False
    return gen.tensor_cores and not enc.tensor_cores


def _resolved_flags(prefs: dict) -> tuple[dict[str, bool], int | None]:
    """Flags d'optimisation effectifs + index GPU."""
    if prefs.get("system_mode") == "auto":
        prof = hardware.biased_profile(prefs.get("hardware_bias", "balanced"),
                                       settings.generation_gpu_index(prefs))
        flags = prof.flags()
        gpu_index = prof.gpu.index if prof.gpu else None
        flags["conv_direct_diffusion"] = False
        flags["conv_direct_vae"] = False
        return flags, gpu_index
    if prefs.get("auto_optimize", True):
        prof = hardware.auto_profile(prefs.get("gpu_index"))
        flags = prof.flags()
        gpu_index = prof.gpu.index if prof.gpu else None
    else:
        flags = dict(prefs.get("flags", {}))
        gpu_index = prefs.get("gpu_index")
    # Convolution directe : réglage DÉLIBÉRÉ de l'utilisateur, pas une
    # déduction matérielle. On l'ajoute après coup pour qu'il survive aussi
    # bien au profil automatique qu'aux presets « 1 clic », qui remplacent le
    # dictionnaire de flags en entier.
    flags["conv_direct_diffusion"] = bool(prefs.get("conv_direct_diffusion"))
    flags["conv_direct_vae"] = bool(prefs.get("conv_direct_vae"))
    return flags, gpu_index


def _apply_loras(prompt: str, loras: list[tuple[str, float]]) -> str:
    """Ajoute la syntaxe <lora:nom:poids> au prompt (consommée par sd.cpp CLI)."""
    tags = "".join(f" <lora:{name}:{weight:g}>" for name, weight in loras if name)
    return (prompt or "") + tags


def _lora_file(name: str) -> Path | None:
    """Résout le fichier LoRA à partir de son nom (sans extension)."""
    for ext in (".safetensors", ".gguf", ".ckpt", ".pt"):
        p = settings.LORA_DIR / f"{name}{ext}"
        if p.is_file():
            return p
    return None


def _minimax_h3_canvas(target_w: int, target_h: int,
                       multiple: int, min_area: int) -> tuple[int, int]:
    """Scale smaller MiniMax H3 requests onto a >= 4 MP native grid."""
    if min_area <= 0 or target_w * target_h >= min_area:
        return target_w, target_h
    scale = math.sqrt(min_area / (target_w * target_h))
    canvas_w = max(multiple, int(round(target_w * scale / multiple)) * multiple)
    canvas_h = max(multiple, int(round(target_h * scale / multiple)) * multiple)
    return canvas_w, canvas_h


def _file_size_gib(path: Path | None) -> float:
    if path is None:
        return 0.0
    try:
        return Path(path).stat().st_size / (1024 ** 3)
    except OSError:
        return 0.0


def _h3_image_memory_guard(
    *,
    diffusion: Path | None,
    vae: Path | None,
    width: int,
    height: int,
    has_reference: bool,
    gpu_index: int | None,
    flags: dict[str, bool],
    auto_fit: bool,
    params_backend: str,
    max_vram: str,
    sd_cli: Path,
    log: Callable[[str], None] | None = None,
) -> tuple[dict[str, bool], bool, str, str, list[str], bool, str]:
    """Tune sd.cpp memory flags for MiniMax H3 Image (4 MP–16 MP) to prevent VRAM OOM.

    Aligns with upstream sd.cpp docs/models/minimax_h3_image.md & performance.md:
    - Enables Flash Attention across all modules (`--flash-attn on`) instead of
      deprecated `--diffusion-fa` (which disables FA on the 36-layer ViT 2D VAE
      and Qwen3-VL text encoder).
    - Always enables `--vae-tiling`.
    - When diffusion + VAE weights plus high-MP compute exceed GPU VRAM (e.g.
      12.5 GB W4A8 or 21 GB INT8 on 11–16 GB cards, even under manual/machine
      presets that pin `diffusion=cuda0`), switches to `--offload-to-cpu` +
      segmented `--max-vram` + `--disable-prefetch` on the chosen GPU.
    - Passes `--model-args minimax_h3_attn_chunk_budget=<GiB>` to bound peak
      attention working set on 4 MP+ canvases and multi-reference edits.
    """
    flags = {**flags, "vae_tiling": True}
    gpus = hardware.detect_gpus()
    gpu = (next((g for g in gpus if g.index == gpu_index), None)
           if gpu_index is not None else None)
    if gpu is None and gpus:
        gpu = hardware.auto_profile().gpu

    image_gib = _file_size_gib(diffusion) + _file_size_gib(vae)
    pixels = max(1.0, (width * height) / (1024 ** 2))
    vram_gb = gpu.vram_gb if gpu else 0.0
    reserve = 1.5 + max(0.0, pixels - 1.0) * 0.8 + (1.0 if has_reference else 0.0)
    needs_offload = bool(
        gpu is not None and not gpu.is_apple and (
            (image_gib > 0.0 and image_gib + reserve > max(0.0, vram_gb - 1.0))
            or (image_gib == 0.0 and vram_gb <= 16.0)
        )
    )

    flash_attn_mode = ""
    if gpu is None or gpu.tensor_cores or flags.get("diffusion_fa"):
        flags["diffusion_fa"] = True
        flash_attn_mode = "on"

    disable_prefetch = False
    if needs_offload:
        auto_fit = False
        params_backend = ""
        flags["offload_to_cpu"] = True
        # Keep async next-segment prefetch enabled at <= 4 MP so the 210 MB
        # block transfers overlap GPU compute; only disable prefetch upfront
        # above 4 MP on <= 12 GB cards where the compute workspace alone is
        # ~7.8 GB and every ~200 MB of VRAM headroom matters.
        disable_prefetch = bool(pixels > 4.0 and vram_gb <= 12.0)
        spare = 2.0 if (pixels > 4.0 or has_reference) else 1.5
        if not max_vram or max_vram.startswith("-"):
            cur_spare = 0.0
            if max_vram.startswith("-"):
                try:
                    cur_spare = abs(float(max_vram))
                except ValueError:
                    cur_spare = 0.0
            max_vram = sdcpp.max_vram_arg(sdcpp.MAX_VRAM_AUTO, spare_gib=max(spare, cur_spare))

    if needs_offload and pixels > 4.0 and vram_gb <= 12.0:
        chunk_gib = 0.03125
    elif needs_offload and (vram_gb <= 12.0 or pixels > 4.0 or has_reference):
        chunk_gib = 0.0625
    elif needs_offload:
        chunk_gib = 0.25
    else:
        chunk_gib = 0.5
    model_args = [f"minimax_h3_attn_chunk_budget={chunk_gib:g}"]

    if log and needs_offload:
        known = sdcpp.supported_options(sd_cli)
        fa_note = "--flash-attn on" if "--flash-attn" in known else "--diffusion-fa"
        pf_note = ", --disable-prefetch" if (disable_prefetch and "--disable-prefetch" in known) else ""
        mv_note = f", --max-vram {max_vram}" if (max_vram and "--max-vram" in known) else ""
        ma_note = f", attn_chunk_budget={chunk_gib:g} GiB" if "--model-args" in known else ""
        log(f"MiniMax H3 Image VRAM guard ({width}x{height}): --offload-to-cpu, "
            f"--vae-tiling, {fa_note}{mv_note}{pf_note}{ma_note}.")
    return flags, auto_fit, params_backend, max_vram, model_args, disable_prefetch, flash_attn_mode


def _resize_minimax_outputs(paths: list[Path], width: int, height: int) -> None:
    """Downscale 4 MP MiniMax H3 canvas renders with Lanczos, preserving metadata."""
    import os
    import tempfile
    from PIL import Image, PngImagePlugin

    for path in paths:
        with Image.open(path) as img:
            if img.size == (width, height):
                continue
            fmt = img.format or "PNG"
            info = dict(img.info or {})
            resized = img.resize((width, height), Image.Resampling.LANCZOS)
        try:
            save_kw: dict = {}
            if fmt.upper() == "PNG":
                pnginfo = PngImagePlugin.PngInfo()
                has_text = False
                for key, value in info.items():
                    if isinstance(key, str) and isinstance(value, str):
                        pnginfo.add_text(key, value)
                        has_text = True
                if has_text:
                    save_kw["pnginfo"] = pnginfo
            if isinstance(info.get("icc_profile"), bytes):
                save_kw["icc_profile"] = info["icc_profile"]
            fd, temp_name = tempfile.mkstemp(dir=path.parent, suffix=path.suffix or ".png")
            try:
                with os.fdopen(fd, "wb") as stream:
                    resized.save(stream, format=fmt, **save_kw)
                os.replace(temp_name, path)
            finally:
                Path(temp_name).unlink(missing_ok=True)
        finally:
            resized.close()


def _write_prompt_sidecars(paths: list[Path], req: "GenRequest",
                           model: "registry.BaseModel", base_seed: int,
                           output_size: tuple[int, int] | None = None) -> None:
    """Écrit un .txt (style A1111) à côté de chaque image, pour retrouver le
    prompt et les réglages directement dans le dossier outputs/."""
    import time
    from ..fileio import atomic_write_text
    date = time.strftime("%Y-%m-%d %H:%M:%S")
    out_w, out_h = output_size if output_size is not None else (req.width, req.height)
    downscaled = (out_w, out_h) != (req.width, req.height)
    for i, p in enumerate(paths):
        seed = base_seed + i if (base_seed is not None and base_seed >= 0) \
            else base_seed
        saved_prompt = req.prompt or ""
        dmd_adapter = kromoss if model.id == "moss-image-kromoss" else moss_adapter
        is_moss_dmd = model.family == "moss_image" and dmd_adapter.strip_tag(saved_prompt) != saved_prompt
        if is_moss_dmd:
            saved_prompt = dmd_adapter.strip_tag(saved_prompt)
        is_krea_distill = model.id == "krea2-turbo" and "--sigmas" in req.extra_flags
        if is_krea_distill:
            saved_prompt = krea_adapter.strip_tag(saved_prompt)
        lines = [saved_prompt]
        if req.negative:
            lines.append(f"Negative prompt: {req.negative}")
        lines.append(f"Model: {model.name} ({model.id})")
        lines.append(
            f"Steps: {req.steps}, CFG: {req.cfg_scale}, Sampler: {req.sampler}, "
            f"Scheduler: {req.schedule or 'auto'}, Size: {out_w}x{out_h}"
            + (f" (canvas {req.width}x{req.height}, Lanczos downscale)" if downscaled else "")
            + f", Seed: {seed}, Flow shift: {req.flow_shift:g}")
        if is_moss_dmd:
            lines.append(f"MOSS DMD: 8 steps, LoRA strength {dmd_adapter.STRENGTH}, at_runtime")
        if is_krea_distill:
            lines.append(f"Krea 2 Turbo distillation LoRA: checkpoint 133000, strength 1, sigmas {krea_adapter.SIGMAS}")
        if req.attn_type == "int8":
            lines.append("INT8 Attention: enabled (--attn-type diffusion=int8)")
        elif req.sage_attn:
            lines.append("SageAttention: enabled")
        if req.taesd:
            lines.append(f"TAE: {req.taesd.name}, " + ("preview only" if req.taesd_preview_only else "full encoding/decoding"))
        if req.init_image:
            lines.append(f"img2img strength: {req.strength}")
        lines.append(f"Date: {date}")
        try:
            atomic_write_text(Path(p).with_suffix(".txt"), "\n".join(lines))
            atomic_write_text(Path(p).with_suffix(".json"), json.dumps({
                "schema_version": 1, "model_id": model.id,
                "model_name": model.name, "prompt": saved_prompt,
                "negative": req.negative or "", "seed": seed,
                "steps": req.steps, "cfg_scale": req.cfg_scale,
                "width": out_w, "height": out_h,
                **({"canvas_width": req.width, "canvas_height": req.height} if downscaled else {}),
                "sampler": req.sampler, "schedule": req.schedule or "auto",
                "flow_shift": req.flow_shift, "date": date,
                "sage_attention": req.sage_attn,
                **({"int8_attention": True} if req.attn_type == "int8" else {}),
                **({"taesd": req.taesd.name, "taesd_mode": "preview" if req.taesd_preview_only else "full"}
                   if req.taesd else {}),
                **({"moss_dmd": True, "dmd_lora_strength": dmd_adapter.STRENGTH,
                    "dmd_lora_file": dmd_adapter.FILENAME, "dmd_lora_revision": dmd_adapter.REVISION} if is_moss_dmd else {}),
                **({"krea_distill": True, "distill_lora_revision": krea_adapter.REVISION,
                    "distill_lora_strength": 1.0, "sigmas": [float(s) for s in krea_adapter.SIGMAS.split(",")]}
                   if is_krea_distill else {}),
            }, ensure_ascii=False, indent=2))
        except OSError:
            pass


def resolve_model_files(model: "registry.BaseModel",
                        diffusion_override=None, vae_override=None,
                        encoder_override=None, want_vision: bool = False,
                        require_vae: bool = True
                        ) -> dict:
    """Chemins des fichiers d'UN modèle du catalogue, ou une erreur lisible.

    Extrait de `generate()` pour être partagé avec le mode ADetailer : les
    deux ont besoin exactement du même modèle, résolu exactement pareil, et
    une seconde copie de cette logique dériverait — c'est déjà ce qui était
    arrivé entre la ligne de commande et le serveur résident.
    """
    # Famille « checkpoint complet » : un seul fichier via -m.
    has_full = any(c.role == "model" for c in model.components)
    if has_full:
        model_path = Path(diffusion_override) if diffusion_override \
            else _component(model, "model")
        vae = Path(vae_override) if vae_override else _component(model, "vae")
        diffusion = enc = uncond = t5xxl = clip_l = llm_vision = tokenizer = None
        if model_path is None or not Path(model_path).is_file():
            raise sdcpp.EngineError(
                f"“{model.name}”: checkpoint missing. Download it "
                "(Model catalog tab) or supply a local file.")
    else:
        model_path = None
        diffusion = Path(diffusion_override) if diffusion_override else _component(model, "diffusion")
        vae = Path(vae_override) if vae_override else _component(model, "vae")
        enc = Path(encoder_override) if encoder_override else _component(model, "text_encoder")
        tokenizer = _component(model, "tokenizer")
        uncond = _component(model, "uncond")
        t5xxl = _component(model, "t5xxl")
        clip_l = _component(model, "clip_l")
        # Projecteur vision (mmproj) : chargé UNIQUEMENT quand une image de
        # référence est fournie (Qwen 2.1 ou Krea 2 / Ostris Edit) — inutile en
        # text-to-image pur, et ça évite son coût mémoire.
        llm_vision = _component(model, "text_encoder_vision") if want_vision else None
        if want_vision and any(c.role == "text_encoder_vision" for c in model.components) \
                and (llm_vision is None or not llm_vision.is_file()):
            raise sdcpp.EngineError(
                f"“{model.name}”: the vision projector is missing. "
                "Download the model again in the Model catalog to edit images.")
        # On exige UNIQUEMENT les composants que le modèle déclare : certains
        # modèles peuvent ne pas avoir de VAE, ou utiliser t5xxl/clip_l au lieu
        # de l'encodeur llm. Robuste et sans hypothèse sur l'architecture.
        declared = {c.role for c in model.components}
        need: dict[str, "Path | None"] = {"diffusion": diffusion}
        if "vae" in declared and require_vae:
            need["vae"] = vae
        if "text_encoder" in declared:
            need["text_encoder"] = enc
        if "tokenizer" in declared:
            need["tokenizer"] = tokenizer
        if "t5xxl" in declared:
            need["t5xxl"] = t5xxl
        if "clip_l" in declared:
            need["clip_l"] = clip_l
        absent = [role for role, p in need.items()
                  if p is None or not Path(p).is_file()]
        if absent:
            raise sdcpp.EngineError(
                f"“{model.name}”: missing files ({', '.join(absent)}). "
                "Download the model (Model catalog tab) or supply valid "
                "local files.")

    return {"model_path": model_path, "diffusion": diffusion, "vae": vae,
            "enc": enc, "uncond": uncond, "t5xxl": t5xxl, "clip_l": clip_l,
            "llm_vision": llm_vision, "tokenizer": tokenizer}


def generate(
    model_id: str,
    prompt: str,
    negative: str,
    steps: int,
    cfg_scale: float,
    width: int,
    height: int,
    seed: int,
    batch_count: int,
    sampler: str | None = None,
    schedule: str = "auto",
    flow_shift: float = 0.0,
    init_image: Path | None = None,
    strength: float = 0.6,
    mask_image: Path | None = None,
    ref_image: "Path | list[Path] | None" = None,
    loras: list[tuple[str, float]] | None = None,
    diffusion_override: Path | None = None,
    vae_override: Path | None = None,
    encoder_override: Path | None = None,
    preview_path: Path | None = None,
    save_prompt: bool = True,
    hires: "sdcpp.HiresParams | None" = None,
    # None = suivre la préférence utilisateur ; une chaîne force la valeur
    # (la passe HD s'en sert pour activer la découpe même si la préférence
    # laisse la génération ordinaire tranquille).
    max_vram: str | None = None,
    max_ram: str | None = None,
    # Même logique que `max_vram` ci-dessus : la passe HD force le streaming
    # des couches pour une tentative précise, sans toucher aux préférences.
    stream_layers: bool | None = None,
    circular: bool = False,
    log: Callable[[str], None] | None = None,
    # Banc d'essai : préférences en mémoire, sans toucher au fichier utilisateur.
    prefs_override: dict | None = None,
    moss_dmd: bool = False,
    taesd_mode: str | None = None,
    krea_distill: bool = False,
    krea_realism_v2: bool = False,
    h3_image_fidelity: bool = False,
    h3_image_pdmd: bool = False,
    min_generation_area: int | None = None,
) -> list[Path]:
    # A benchmark supplies an in-memory placement deliberately. It must not
    # inherit the saved automatic mode, which would erase the tested flags.
    prefs = ({**prefs_override, "system_mode": "manual"}
             if prefs_override is not None else settings.load_prefs())
    use_comfy = prefs.get("generation_backend") == "comfyui"
    sd_cli = None if use_comfy else settings.find_sd_cli()
    if not use_comfy and sd_cli is None:
        raise sdcpp.EngineError(
            "The sd-cli binary was not found. Run the installation "
            "(install.bat) or “python scripts/get_sdcpp.py”.")

    model = registry.get_base_model(model_id, prefs)
    if model is None:
        raise sdcpp.EngineError(f"Unknown model: {model_id}")

    target_w, target_h = int(width), int(height)
    tiny_mode = ("off" if use_comfy else
                 (taesd.selected_mode(model_id, prefs) if taesd_mode is None else taesd_mode))
    # A preview-only choice does not load an extra network for jobs without previews.
    if tiny_mode == "preview" and preview_path is None:
        tiny_mode = "off"
    tiny_path = None if use_comfy else taesd.require(model, tiny_mode, sd_cli, vae_override)

    if not use_comfy:
        _check_engine_build(model)
        _check_tokenizer_engine(model, sd_cli)
    dmd_adapter = kromoss if model.id == "moss-image-kromoss" else moss_adapter
    if moss_dmd:
        if model.id not in {"moss-image-sft", "moss-image-kromoss"}:
            raise sdcpp.EngineError("The DMD adapter is only for MOSS-Image SFT or Kromoss.")
        if (steps != 8 or cfg_scale != 1 or sampler not in (None, "", "euler")
                or schedule not in (None, "", "auto", "discrete") or flow_shift not in (0, 5)):
            raise sdcpp.EngineError("Use DMD fast: 8 steps, CFG 1, Euler, Auto scheduler and flow shift 0 (auto) or 5.")
        if not use_comfy and "--lora-apply-mode" not in sdcpp.supported_options(sd_cli):
            raise sdcpp.EngineError("MOSS DMD requires --lora-apply-mode at_runtime. Run update.bat.")
        try:
            dmd_adapter.require()
        except (OSError, ValueError) as exc:
            raise sdcpp.EngineError(str(exc)) from exc
    references = sdcpp._ref_list(ref_image)
    if krea_distill:
        if model.id != "krea2-turbo":
            raise sdcpp.EngineError("The four-step distillation LoRA requires Krea 2 Turbo.")
        if init_image is not None or mask_image is not None or references or hires:
            raise sdcpp.EngineError("The four-step distillation preset is for text-to-image. Clear the input image or choose another preset.")
        if (steps != 4 or cfg_scale != 1 or sampler not in (None, "", "euler")
                or schedule not in (None, "", "auto") or flow_shift):
            raise sdcpp.EngineError("Select the four-step distillation preset to restore its fixed sampling settings.")
        if not use_comfy and not {"--sigmas", "--lora-apply-mode"} <= sdcpp.supported_options(sd_cli):
            raise sdcpp.EngineError("The four-step LoRA needs sd.cpp with --sigmas and --lora-apply-mode. Run update.bat.")
        try:
            krea_adapter.require()
        except (OSError, ValueError) as exc:
            raise sdcpp.EngineError(str(exc)) from exc
    if krea_realism_v2:
        if model.id != "krea2-turbo":
            raise sdcpp.EngineError("Krea 2 Realism V2 LoRA requires Krea 2 Turbo.")
        if not use_comfy and "--lora-apply-mode" not in sdcpp.supported_options(sd_cli):
            raise sdcpp.EngineError("Realism V2 LoRA requires --lora-apply-mode at_runtime. Run update.bat.")
        try:
            krea_rv2_adapter.require()
        except (OSError, ValueError) as exc:
            raise sdcpp.EngineError(str(exc)) from exc
    if h3_image_fidelity:
        if model.id != "minimax-h3-image":
            raise sdcpp.EngineError("H3 Image Reference Fidelity LoRA requires MiniMax H3 Image.")
        if not use_comfy and "--lora-apply-mode" not in sdcpp.supported_options(sd_cli):
            raise sdcpp.EngineError("H3 Image Reference Fidelity LoRA requires --lora-apply-mode at_runtime. Run update.bat.")
        try:
            h3_fidelity_adapter.require()
        except (OSError, ValueError) as exc:
            raise sdcpp.EngineError(str(exc)) from exc
    if h3_image_pdmd:
        if model.id != "minimax-h3-image":
            raise sdcpp.EngineError("H3 Image pDMD 2-step LoRA requires MiniMax H3 Image.")
        if not use_comfy and "--lora-apply-mode" not in sdcpp.supported_options(sd_cli):
            raise sdcpp.EngineError("H3 Image pDMD 2-step LoRA requires --lora-apply-mode at_runtime. Run update.bat.")
        try:
            h3_pdmd_adapter.require()
        except (OSError, ValueError) as exc:
            raise sdcpp.EngineError(str(exc)) from exc
        if not flow_shift:
            flow_shift = h3_pdmd_adapter.FLOW_SHIFT
    reference_limit = model.defaults.get("max_references")
    if reference_limit and len(references) > reference_limit:
        raise sdcpp.EngineError(f"{model.name} supports at most {reference_limit} reference images.")
    if model.defaults.get("requires_reference") and not references:
        raise sdcpp.EngineError(f"{model.name} requires at least one reference image. Use Fibo 2.0 Dev for text-to-image.")
    if model.family.startswith("fibo2"):
        if width <= 0 or height <= 0 or width % 16 or height % 16:
            raise sdcpp.EngineError("Fibo 2.0 dimensions must be positive multiples of 16.")
        if mask_image is not None:
            raise sdcpp.EngineError("Fibo 2.0 native mask preprocessing is not supported by sd.cpp. Use reference-image editing.")
    if model.family == "minimax_h3_image":
        if init_image is not None or mask_image is not None or hires:
            raise sdcpp.EngineError("Use MiniMax H3 Image's reference-image editor for image inputs.")
        if width <= 0 or height <= 0:
            raise sdcpp.EngineError("MiniMax H3 Image dimensions must be positive.")
        multiple = int(model.defaults["size_multiple"])
        target_w, target_h = ((int(size) + multiple - 1) // multiple * multiple for size in (width, height))
        min_area = (int(model.defaults.get("min_generation_area") or 0)
                    if min_generation_area is None else int(min_generation_area or 0))
        width, height = _minimax_h3_canvas(target_w, target_h, multiple, min_area)
        if not use_comfy:
            help_text = sdcpp.binary_help(sd_cli)
            if "--sigmas" not in help_text or "minimax-h3-image" not in help_text:
                raise sdcpp.EngineError(
                    f"{model.name} needs sd.cpp build {model.defaults['min_engine_build']} or newer. "
                    "Run update.bat (or ./update.sh on Linux/Mac).")
        if steps <= 0:
            raise sdcpp.EngineError("MiniMax H3 Image steps must be positive.")
    if not use_comfy:
        _check_qwen_engine(model, preview_path)
    if model.id == "qwen-image-2.1-turbo":
        if not use_comfy and "--sigmas" not in sdcpp.supported_options(sd_cli):
            raise sdcpp.EngineError("Qwen Image 2.1 Turbo needs sd.cpp with --sigmas. Run update.bat.")
        allowed_samplers = {p.get("sampler", "euler") for p in model.presets}
        if (steps != 8 or cfg_scale != 1.0 or sampler not in {None, "", *allowed_samplers}
                or schedule not in (None, "", "auto") or flow_shift):
            raise sdcpp.EngineError("Use a Qwen Turbo preset: 8 steps, CFG 1, a listed sampler, Auto schedule (official sigmas) and no flow shift.")
    files = resolve_model_files(model, diffusion_override, vae_override,
                                encoder_override, want_vision=bool(ref_image),
                                require_vae=tiny_mode != "full")
    if tiny_path:
        files["taesd"] = tiny_path
        if tiny_mode == "full":
            files["vae"] = None
        if log:
            log(f"TAE: {taesd.for_model(model).name}; " +
                ("previews only, original VAE retained for the final image."
                 if tiny_mode == "preview" else "fast encoding and final decoding; fine detail may change."))
    if moss_dmd:
        files["image_adapter"] = dmd_adapter.path()
    if krea_distill:
        files["image_adapter"] = krea_adapter.path()
    model_path, diffusion, vae = (files["model_path"], files["diffusion"],
                                  files["vae"])
    enc, uncond = files["enc"], files["uncond"]
    t5xxl, clip_l, llm_vision = (files["t5xxl"], files["clip_l"],
                                 files["llm_vision"])
    if not use_comfy and model.family == "minimax_h3_image":
        if any(p and "w4a8" in p.name.lower() for p in (diffusion, enc)):
            build = _engine_build_number()
            if build is not None and build < 1110:
                raise sdcpp.EngineError(
                    "MiniMax H3 W4A8 weights need sd.cpp build 1110 or newer "
                    "(asym_w4a8_int8 group_size fix). Run update.bat (or ./update.sh on Linux/Mac).")
    if not use_comfy and model.family == "krea2_realism":
        if diffusion and "w4a8" in diffusion.name.lower():
            build = _engine_build_number()
            if build is not None and build < 1139:
                raise sdcpp.EngineError(
                    "Krea 2 Realism W4A8 needs sd.cpp build 1139 or newer "
                    "(W4A8 INT8 GEMM refactor, PR #2435). Run update.bat (or ./update.sh on Linux/Mac).")
    if model.family == "minimax_h3_image" and log:
        if (width, height) != (target_w, target_h):
            log(f"MiniMax H3 Image: generating at {width}x{height} "
                f"(4 MP minimum canvas) before Lanczos resize to {target_w}x{target_h}.")
        if enc and "q2_k" in enc.name.lower():
            log("⚠️ Text encoder uses Q2_K_M quantization: below-Q4 precision can "
                "distort MiniMax H3 faces and proportions. Upgrade to Q4_K_M, P-H3 4B, "
                "or 32B INT8 in Models.")

    if use_comfy:
        comfy_loras: list[tuple[Path, float]] = []
        for lora_name, weight in (loras or []):
            if not lora_name:
                continue
            lp = _lora_file(lora_name)
            if lp is None:
                raise sdcpp.EngineError(f"LoRA file not found in {settings.LORA_DIR}: {lora_name}")
            comfy_loras.append((lp, float(weight)))
        if moss_dmd:
            prompt = dmd_adapter.strip_tag(prompt)
            comfy_loras.append((dmd_adapter.path(), float(dmd_adapter.STRENGTH)))
        if krea_distill:
            prompt = krea_adapter.strip_tag(prompt)
            comfy_loras.append((krea_adapter.path(), 1.0))
        if krea_realism_v2:
            prompt = krea_rv2_adapter.strip_tag(prompt)
            comfy_loras.append((krea_rv2_adapter.path(), float(krea_rv2_adapter.STRENGTH)))
        if h3_image_fidelity:
            prompt = h3_fidelity_adapter.strip_tag(prompt)
            comfy_loras.append((h3_fidelity_adapter.path(), float(h3_fidelity_adapter.STRENGTH)))
        if h3_image_pdmd:
            prompt = h3_pdmd_adapter.strip_tag(prompt)
            comfy_loras.append((h3_pdmd_adapter.path(), float(h3_pdmd_adapter.STRENGTH)))
        if diffusion is None:
            raise sdcpp.EngineError(f"ComfyUI backend requires a diffusion model file for {model.name}.")
        eff_sampler = sampler or model.defaults.get("sampler", "euler")
        eff_schedule = "" if schedule in (None, "", "auto") else schedule
        paths = comfy_backend.generate(
            model=model,
            diffusion=diffusion,
            vae=vae,
            text_encoder=enc,
            loras=comfy_loras,
            prompt=prompt,
            negative=negative,
            width=int(width),
            height=int(height),
            steps=int(steps),
            cfg_scale=float(cfg_scale),
            sampler=eff_sampler,
            schedule=eff_schedule,
            seed=int(seed),
            batch_count=int(batch_count),
            ref_images=references,
            init_image=init_image,
            strength=float(strength),
            vae_tiling=bool(prefs.get("flags", {}).get("vae_tiling", True)),
            use_pixel_head=bool(prefs.get("comfyui_krea_pixel_head", True)),
            use_strata_ring=bool(prefs.get("comfyui_strata_ring", True)),
            url=prefs.get("comfyui_url"),
            log=log,
        )
        if paths and (target_w, target_h) != (width, height):
            _resize_minimax_outputs(paths, target_w, target_h)
        if save_prompt and paths:
            sidecar_req = GenRequest(
                diffusion_model=diffusion, vae=vae, text_encoder=enc,
                prompt=prompt, negative=negative, steps=int(steps),
                cfg_scale=float(cfg_scale), sampler=eff_sampler,
                schedule=eff_schedule, flow_shift=float(flow_shift or 0.0),
                width=int(width), height=int(height), seed=int(seed),
                batch_count=int(batch_count), init_image=init_image,
                strength=float(strength), ref_image=ref_image,
            )
            _write_prompt_sidecars(paths, sidecar_req, model, int(seed),
                                   output_size=(target_w, target_h))
        return paths

    automatic = prefs_override is None and prefs.get("system_mode") == "auto"
    plan = (system_profile.plan_for_model(
        model, files, prefs, sd_cli, width=int(width), height=int(height),
        has_reference=bool(ref_image or init_image)) if automatic else None)
    flags, gpu_index = ((plan.flags, plan.gpu_index) if plan else
                        _resolved_flags(prefs))
    if model.family == "minimax_h3_image":
        flags = {**flags, "vae_tiling": True}
    # Manual "Automatic (best card)" may leave the saved index empty. Pin
    # the detected card so quantized CUDA attention never lands on CUDA device 0 by chance.
    if (prefs.get("sage_attention") or prefs.get("int8_attention")) and gpu_index is None:
        selected = hardware.auto_profile().gpu
        gpu_index = selected.index if selected else None
    if plan and log:
        log(f"System auto ({model.name}): {plan.placement}; "
            f"{plan.image_gib:.1f} GiB image weights, "
            f"{plan.available_gib:.1f} GiB free VRAM."
            if plan.image_gib is not None and plan.available_gib is not None
            else f"System auto ({model.name}): {plan.placement}.")
    loras = list(loras or [])
    if moss_dmd:
        prompt = dmd_adapter.strip_tag(prompt)
        dmd_name = dmd_adapter.active_lora_name() if hasattr(dmd_adapter, "active_lora_name") else dmd_adapter.LORA_NAME
        known_dmd = (
            dmd_name,
            dmd_name + ".safetensors",
            dmd_adapter.LORA_NAME,
            dmd_adapter.LORA_NAME + ".safetensors",
        )
        loras = [(name, weight) for name, weight in loras if name not in known_dmd]
        loras.append((dmd_name, dmd_adapter.STRENGTH))
        if log:
            log(f"{model.name}: 8 Euler steps, CFG 1, LoRA {dmd_adapter.STRENGTH:g} applied at runtime (unmerged).")
    if krea_distill:
        prompt = krea_adapter.strip_tag(prompt)
        loras = [(name, strength) for name, strength in loras
                 if name not in (krea_adapter.LORA_NAME, krea_adapter.LORA_NAME + ".safetensors")]
        loras.append((krea_adapter.LORA_NAME, 1.0))
        if log:
            log("Krea 2 Turbo distillation: 4 Euler steps, fixed sigmas, CFG 1, LoRA strength 1.")
    if krea_realism_v2:
        prompt = krea_rv2_adapter.strip_tag(prompt)
        loras = [(name, weight) for name, weight in loras
                 if name not in (krea_rv2_adapter.LORA_NAME, krea_rv2_adapter.LORA_NAME + ".safetensors")]
        loras.append((krea_rv2_adapter.LORA_NAME, krea_rv2_adapter.STRENGTH))
        if log:
            log(f"Krea 2 Realism V2 LoRA enabled (strength {krea_rv2_adapter.STRENGTH:g}, applied at runtime).")
    if h3_image_fidelity:
        prompt = h3_fidelity_adapter.strip_tag(prompt)
        loras = [(name, weight) for name, weight in loras
                 if name not in (h3_fidelity_adapter.LORA_NAME, h3_fidelity_adapter.LORA_NAME + ".safetensors")]
        loras.append((h3_fidelity_adapter.LORA_NAME, h3_fidelity_adapter.STRENGTH))
        if log:
            log(f"MiniMax H3 Image Reference Fidelity LoRA enabled (E10, strength {h3_fidelity_adapter.STRENGTH:g}, applied at runtime).")
    if h3_image_pdmd:
        prompt = h3_pdmd_adapter.strip_tag(prompt)
        loras = [(name, weight) for name, weight in loras
                 if name not in (h3_pdmd_adapter.LORA_NAME, h3_pdmd_adapter.LORA_NAME + ".safetensors")]
        loras.append((h3_pdmd_adapter.LORA_NAME, h3_pdmd_adapter.STRENGTH))
        if log:
            log(f"MiniMax H3 Image pDMD 2-step LoRA enabled (strength {h3_pdmd_adapter.STRENGTH:g}, shift {flow_shift:g}, applied at runtime).")

    # Placement. auto-fit laisse sd.cpp planifier la résidence de chaque module
    # (prioritaire) ; sinon split d'encodeur sur un 2e GPU (ex. 1080 Ti). Les
    # deux rendent toutes les cartes visibles (all_gpus) avec l'ordre CUDA par
    # bus PCI — auto-fit parce que la RAM d'une autre carte est l'un de ses
    # paliers, pas parce qu'il calculerait sur plusieurs.
    auto_fit = plan.auto_fit if plan else bool(prefs.get("auto_fit"))
    enc_gpu = None if plan else prefs.get("encoder_gpu_index")
    # La carte d'encodeur est écartée ICI, avant tout le reste : plusieurs
    # branches plus bas re-déduisent le split à partir de `enc_gpu`, et une
    # décision prise en aval leur échapperait. Le banc d'essai, lui, a le droit
    # de mesurer le placement qu'on refuse — c'est sa raison d'être.
    slow_encoder = (not prefs.get("encoder_placement_forced")
                    and encoder_gpu_too_slow(enc_gpu, gpu_index))
    if slow_encoder:
        if log:
            log(_SLOW_ENCODER_GPU)
        enc_gpu = None
    split_gpu = (not auto_fit) and enc_gpu is not None and enc_gpu != gpu_index
    all_gpus = auto_fit or split_gpu
    if auto_fit:
        # Auto-fit gère lui-même la résidence : VRAM si ça tient, puis partage
        # temporel, RAM/disque et découpe des modules si nécessaire. On retire
        # les anciens raccourcis CPU pour ne pas court-circuiter cet arbitrage,
        # et on garde le VAE tiling comme garde-fou au décodage.
        flags = {**flags, "offload_to_cpu": False, "vae_tiling": True}

    # LoRA : via tags <lora:…> dans le prompt + --lora-model-dir (mode sd-cli).
    final_prompt = _apply_loras(prompt, loras)
    lora_dir = settings.LORA_DIR if loras else None

    raw_params_backend = (plan.params_backend if plan else
                          (prefs.get("params_backend") or ""))
    params_backend = "" if auto_fit else raw_params_backend
    if slow_encoder and not auto_fit:
        # La préférence enregistrée dit encore « te=cuda<Pascal> » : sans cette
        # réécriture, sortir l'encodeur du split ne servirait à rien, la
        # résidence l'y renverrait. Ses poids passent en RAM et son calcul
        # revient sur la carte de génération, remappée en cuda0 puisqu'on n'est
        # plus en multi-GPU.
        params_backend = "diffusion=cuda0,vae=cuda0,te=cpu"
    # Si l'utilisateur choisit le split d'encodeur et que le moteur moderne est
    # installé, le placement attendu est la valeur sûre : poids ET calcul sur
    # la même carte. L'ancien mode global RAM reste mesuré par le benchmark.
    if split_gpu and not params_backend:
        # En mono-GPU, CUDA_VISIBLE_DEVICES remappe la carte choisie en cuda0.
        # En split, toutes les cartes restent visibles et gardent leurs index.
        g = (gpu_index if gpu_index is not None else 0) if split_gpu else 0
        params_backend = f"diffusion=cuda{g},vae=cuda{g},te=cuda{enc_gpu}"

    resolved_max_vram = (max_vram if max_vram is not None else
                         (plan.max_vram if plan else sdcpp.max_vram_arg(
                             prefs.get("max_vram") or "")))
    resolved_max_ram = (sdcpp.max_ram_arg(max_ram) if max_ram is not None else
                        sdcpp.max_ram_arg(prefs.get("max_ram") or ""))
    model_args: list[str] = []
    disable_prefetch = False
    flash_attn_mode = ""
    if model.family == "minimax_h3_image":
        (flags, auto_fit, params_backend, resolved_max_vram,
         model_args, disable_prefetch, flash_attn_mode) = _h3_image_memory_guard(
            diffusion=diffusion, vae=vae, width=width, height=height,
            has_reference=bool(ref_image), gpu_index=gpu_index,
            flags=flags, auto_fit=auto_fit, params_backend=params_backend,
            max_vram=resolved_max_vram, sd_cli=sd_cli, log=log,
        )
        if not auto_fit and not params_backend and flags.get("offload_to_cpu"):
            split_gpu = False
            all_gpus = False
            enc_gpu = None

    stream_layers = ((plan.stream_layers if plan else
                      bool(prefs.get("stream_layers")))
                     if stream_layers is None else bool(stream_layers))
    cache_mode = "" if plan else (prefs.get("cache_mode") or "")
    cache_option = "" if plan else (prefs.get("cache_option") or "")
    targeted = ((prefs.get("cache_by_model") or {}).get(model_id) or {}) \
        if not plan else {}
    if not cache_mode and isinstance(targeted, dict):
        cache_mode = targeted.get("mode") or ""
        cache_option = targeted.get("option") or ""

    linear_type = ""
    if prefs.get("auto_optimize", True):
        sel_gpu = next((g for g in hardware.detect_gpus() if g.index == gpu_index), None)
        if sel_gpu is None:
            sel_gpu = hardware.auto_profile().gpu
        if (sel_gpu is None or sel_gpu.tensor_cores) and sdcpp.gguf_supports_linear_i8(
            diffusion, sd_cli, _engine_build_number()
        ):
            linear_type = "dit=i8"

    req = GenRequest(
        diffusion_model=diffusion, vae=vae, model_path=model_path,
        taesd=tiny_path, taesd_preview_only=tiny_mode == "preview",
        text_encoder=enc, tokenizer=files["tokenizer"], llm_vision=llm_vision,
        t5xxl=t5xxl, clip_l=clip_l, uncond_model=uncond,
        extra_flags=list(model.defaults.get("extra_flags", [])) +
                    (["--sigmas", "minimax-h3-image"]
                     if model.family == "minimax_h3_image" and steps == 6 and schedule in (None, "", "auto")
                     else []) +
                    (["--lora-apply-mode", "at_runtime"]
                     if moss_dmd or krea_distill or krea_realism_v2 or h3_image_fidelity or h3_image_pdmd
                     else []) +
                    (["--sigmas", krea_adapter.SIGMAS] if krea_distill else []),
        prompt=final_prompt, negative=negative,
        steps=steps, cfg_scale=cfg_scale,
        sampler=sampler or model.defaults.get("sampler", "euler"),
        schedule="" if schedule in (None, "", "auto") else schedule,
        flow_shift=float(flow_shift or 0.0),
        width=width, height=height, seed=seed, batch_count=batch_count,
        init_image=init_image, strength=strength, mask_image=mask_image,
        ref_image=ref_image,
        lora_dir=lora_dir, preview_path=preview_path,
        # Depuis la build 901, sd.cpp projette aussi les 64 canaux RGBA de
        # Qwen 2.1. La projection légère autorise l'aperçu à CHAQUE pas.
        preview_method="tae" if tiny_path else "proj",
        preview_interval=1,
        sage_attn=(
            False
            if sage_attention.int8_requested(sd_cli, gpu_index, prefs, log, all_gpus=auto_fit)
            else sage_attention.requested(sd_cli, gpu_index, prefs, log, all_gpus=auto_fit)
        ),
        attn_type=(
            "int8"
            if sage_attention.int8_requested(sd_cli, gpu_index, prefs, None, all_gpus=auto_fit)
            else ""
        ),
        flags=flags, gpu_index=gpu_index,
        encoder_gpu_index=enc_gpu if split_gpu else None,
        params_backend=params_backend,
        auto_fit=auto_fit, split_mode=prefs.get("split_mode") or "",
        cache_mode=cache_mode, cache_option=cache_option,
        hires=hires,
        max_vram=resolved_max_vram,
        max_ram=resolved_max_ram,
        stream_layers=stream_layers,
        circular=circular,
        model_args=model_args,
        disable_prefetch=disable_prefetch,
        flash_attn_mode=flash_attn_mode,
        linear_type=linear_type,
    )
    out = sdcpp.unique_output(model.family)
    base_max_vram = req.max_vram

    def _attempt(relief: bool) -> list[Path]:
        nonlocal all_gpus
        if relief and model.family == "minimax_h3_image":
            # Under --offload-to-cpu, sd.cpp already evicts text encoder and VAE
            # from VRAM (0 MB resident) before diffusion starts. Do NOT force
            # --clip-on-cpu / --vae-on-cpu here: running 225 VAE tiles or
            # Qwen3-VL-32B on CPU is ~50x slower and frees 0 MB during DiT.
            # Instead, disable async prefetch + SageAttention workspace copies
            # and tighten --max-vram and the attention chunk budget.
            req.auto_fit = False
            req.params_backend = ""
            req.encoder_gpu_index = None
            req.flags = {**flags, "offload_to_cpu": True, "vae_tiling": True}
            req.disable_prefetch = True
            req.sage_attn = False
            req.attn_type = ""
            req.model_args = ["minimax_h3_attn_chunk_budget=0.03125"]
            req.max_vram = sdcpp.max_vram_arg(sdcpp.MAX_VRAM_AUTO,
                                              spare_gib=_OOM_RELIEF_SPARE_GIB)
            all_gpus = False
            return _run_attempt()
        if relief and auto_fit:
            # Sous auto-fit, `--clip-on-cpu` ne sert à RIEN : le raccourci
            # est effacé par `memory_args` (auto-fit décide seul du
            # placement), et il désactiverait de toute façon auto-fit en
            # amont puisqu'il se traduit par une affectation `--backend`.
            # La reprise relancerait donc la commande qui vient d'échouer.
            #
            # Le levier prévu pour ce cas est le BUDGET. Une valeur négative
            # se lit « mémoire libre moins tant de Gio » : en creusant la
            # réserve, le planificateur descend d'un cran dans sa cascade
            # (VRAM → RAM → autre carte → disque) au lieu de retenter le
            # même placement. On écrase le budget précédent sans état d'âme :
            # il vient de prouver qu'il ne passait pas.
            req.flags = flags
            req.params_backend = params_backend
            req.max_vram = sdcpp.max_vram_arg(sdcpp.MAX_VRAM_AUTO,
                                              spare_gib=_OOM_RELIEF_SPARE_GIB)
            return _run_attempt()
        req.flags = {**flags, "clip_on_cpu": True} if relief else flags
        # Sortir l'encodeur du GPU demande DEUX choses : que son calcul parte
        # sur le CPU (`--clip-on-cpu`) et que ses poids n'y restent pas
        # résidents. Sans la seconde, la résidence explicite le ramène sur la
        # carte et la reprise relance une commande identique à celle qui vient
        # d'échouer — un rechargement complet du modèle pour rater pareil.
        req.params_backend = (_te_on_cpu(params_backend)
                              if relief else params_backend)
        # Et un BUDGET, si l'utilisateur n'en avait pas posé. C'est l'autre
        # moitié du problème, et souvent la seule qui compte : sans
        # `--max-vram`, le moteur découpe son graphe sans cible et découvre au
        # troisième segment qu'il ne tient pas. Sortir l'encodeur ne l'aide
        # pas — l'encodeur a déjà fini de travailler quand la diffusion
        # échoue. On ne touche pas à un budget CHOISI : celui-là est une
        # décision, pas un défaut.
        req.max_vram = (base_max_vram or
                        sdcpp.max_vram_arg(sdcpp.MAX_VRAM_AUTO)) if relief \
            else base_max_vram
        return _run_attempt()

    def _run_attempt() -> list[Path]:
        cmd = sdcpp.build_gen_cmd(sd_cli, req, out)
        sdcpp.run(cmd, log=log, gpu_index=gpu_index, all_gpus=all_gpus)
        return sdcpp.collect_outputs(out, batch_count)

    try:
        # Sous auto-fit la reprise n'est PAS « l'encodeur en RAM » mais un
        # budget plus serré : partir directement en reprise dépenserait ce
        # levier avant même d'avoir essayé le placement demandé.
        paths = _attempt(
            model.family != "minimax_h3_image" and not auto_fit and bool(flags.get("clip_on_cpu"))
        )
    except sdcpp.VramError:
        # L'encodeur revenu sur le GPU de génération peut faire déborder une
        # carte juste. Plutôt que de renvoyer l'utilisateur à ses réglages, on
        # reprend une fois avec l'encodeur en RAM : plus lent que le GPU, mais
        # toujours bien plus rapide qu'une Pascal, et ça ne coûte pas un octet
        # de VRAM.
        if model.family != "minimax_h3_image" and flags.get("clip_on_cpu") and not auto_fit:
            raise
        if log:
            if model.family == "minimax_h3_image":
                log("↻ Not enough GPU memory for MiniMax H3 Image — retrying with RAM "
                    "offload (--offload-to-cpu), no prefetch, Flash Attention only, "
                    f"--max-vram -{_OOM_RELIEF_SPARE_GIB:g}, and smaller attention chunks.")
            elif auto_fit:
                log("↻ Not enough GPU memory — retrying with a tighter budget "
                    f"(--max-vram -{_OOM_RELIEF_SPARE_GIB:g}), so automatic "
                    "placement moves more weights out of the card.")
            elif base_max_vram:
                log("↻ Not enough GPU memory — retrying with the text encoder "
                    "in RAM (--clip-on-cpu).")
            else:
                log("↻ Not enough GPU memory — retrying with a compute budget "
                    "(--max-vram auto) so the engine can cut its graph to "
                    "fit, and with the text encoder in RAM.")
        paths = _attempt(True)

    if paths and (target_w, target_h) != (width, height):
        _resize_minimax_outputs(paths, target_w, target_h)
    if save_prompt and paths:
        _write_prompt_sidecars(paths, req, model, int(seed),
                               output_size=(target_w, target_h))
    return paths


def upscale_image(image, model_name: str, repeats: int = 1,
                  log: Callable[[str], None] | None = None) -> Path:
    """Agrandissement SIMPLE via un upscaler ESRGAN GGUF (sd.cpp --mode upscale).

    Déterministe, 100% GPU, aucun prompt. `repeats` ré-applique le modèle (un
    modèle ×2 appliqué 2 fois = ×4).

    La taille de tuile du réseau est choisie ici, pas laissée au défaut de
    sd.cpp (128 px) : voir `sdcpp.upscale_tile_size`. Si la tuile élargie ne
    passe pas en VRAM, on relance une fois au défaut plutôt que de rendre une
    erreur — l'image sortira comme avant, pas mieux, mais elle sortira.
    """
    from PIL import Image
    prefs = settings.load_prefs()
    sd_cli = settings.find_sd_cli()
    if sd_cli is None:
        raise sdcpp.EngineError(
            "The sd-cli binary was not found. Run the installation (install.bat).")
    model = registry.upscaler_path(model_name)
    if model is None:
        raise sdcpp.EngineError(
            f"Upscaler not found: “{model_name}”. Download the upscalers "
            "from the Toolkit → Enlarge tab.")

    settings.ensure_dirs()
    src = settings.TMP_DIR / "upscale_in.png"
    im = Image.open(image).convert("RGB") if isinstance(image, (str, Path)) \
        else image.convert("RGB")
    im.save(src)
    w, h = im.size

    _, gpu_index = _resolved_flags(prefs)
    prof = hardware.auto_profile(settings.generation_gpu_index(prefs))
    vram = prof.gpu.vram_gb if prof.gpu else None
    tile = sdcpp.upscale_tile_size(w, h, vram)
    out = sdcpp.unique_output("upscale")
    if log:
        log(f"ESRGAN upscale “{model_name}” (×{repeats or 1}) on the GPU…")
        if "--upscale-tile-size" in sdcpp.supported_options(sd_cli):
            log(f"[esrgan] tiles of {tile} px"
                + (" — the whole image in one pass, no seam."
                   if tile >= max(w, h) else
                   f" (instead of {sdcpp.SDCPP_DEFAULT_UPSCALE_TILE} px:"
                   " fewer seams and less aliasing)."))
        else:
            log("[esrgan] sd-cli too old for --upscale-tile-size: tiles of "
                f"{sdcpp.SDCPP_DEFAULT_UPSCALE_TILE} px (seams possible). "
                "Update the engine (update.bat).")

    def _cmd(tile_px: int) -> list[str]:
        return sdcpp.build_upscale_cmd(sd_cli, src, model, out,
                                       repeats=int(repeats or 1),
                                       tile_size=tile_px)

    # Les commandes sont construites AVANT le try : une erreur de construction
    # (fichier manquant) n'a rien à voir avec la VRAM et ne doit pas déclencher
    # une seconde tentative sous un message trompeur.
    first, fallback = _cmd(tile), _cmd(sdcpp.SDCPP_DEFAULT_UPSCALE_TILE)
    try:
        sdcpp.run(first, log=log, gpu_index=gpu_index)
    except sdcpp.EngineError:
        # Annulation utilisateur : ne surtout pas relancer.
        if sdcpp.was_cancelled() or first == fallback:
            raise
        if log:
            log(f"[esrgan] failed with tiles of {tile} px (VRAM ?) → "
                f"retrying at the sd.cpp default "
                f"({sdcpp.SDCPP_DEFAULT_UPSCALE_TILE} px).")
        sdcpp.run(fallback, log=log, gpu_index=gpu_index)
    if out.is_file():
        return out
    found = sorted(out.parent.glob(f"{out.stem}*{out.suffix}"))
    if found:
        return found[0]
    raise sdcpp.EngineError("The upscale produced no image.")


# Alignement des tailles de la passe HD.
#
# On aligne sur 16 px, PAS sur la grille « native » de chaque famille (32 px
# Flux.2, 64 px Krea 2), et vers le HAUT. Deux raisons :
#
#  • 16 est un diviseur commun à toutes ces grilles, donc c'est le pas qui
#    déforme le moins — et surtout il préserve tel quel tout ce que
#    l'application produit elle-même (1184×880, 1152×896, 752…), alors qu'un
#    arrondi à 64 les déplacerait ;
#  • sd.cpp aligne de toute façon LUI-MÊME vers le haut sur son vrai multiple
#    (`vae_scale_factor × diffusion_model_down_factor`) et le journalise. Il est
#    l'autorité sur ce chiffre, pas nous : on lui donne une taille propre et on
#    le laisse compléter s'il lui faut davantage.
#
# Vers le haut, jamais vers le bas : arrondir à la baisse rognerait du cadrage.
HD_ALIGN = 16


def _align_up(v: int, step: int = HD_ALIGN) -> int:
    return max(step, -(-int(v) // step) * step)


# Plafond de côté pour la passe HD. Au-delà, le second débruitage se fait sur
# une image que le modèle n'a jamais vue à cette échelle : il se met à répéter
# des motifs (« doublons »).
HD_MAX_SIDE = 3072

# --------------------------------------------------------------------------- #
#  Budget mémoire de la passe HD.
#
#  Le second débruitage porte sur l'image ENTIÈRE : son tampon de calcul est
#  proportionnel au nombre de pixels, et il s'AJOUTE aux poids du modèle déjà
#  résidents sur la carte. C'est ce cumul qui déborde, pas la taille seule —
#  d'où un budget calculé, et non un plafond fixe en pixels.
#
#  La constante ci-dessous vient d'un OOM réel de sd.cpp : Krea 2 en 2304×1792
#  (4,13 Mpx) a réclamé un tampon de 4961670528 octets, soit ~1200 octets par
#  pixel. C'est un ordre de grandeur, pas une loi — il dépend du modèle et de la
#  version du moteur. Le vrai filet de sécurité est la reprise automatique en
#  plus petit, qui, elle, ne dépend d'aucune estimation.
# --------------------------------------------------------------------------- #
HD_COMPUTE_BYTES_PER_PX = 1200

# Plancher du budget : en dessous, l'agrandissement n'aurait plus d'intérêt et
# c'est à la reprise automatique de constater l'échec, pas à l'estimation de
# proposer une taille absurde.
HD_MIN_PIXELS = 512 * 512

# Fraction de la VRAM qu'on s'autorise (le reste : contexte CUDA, bureau,
# fragmentation).
HD_VRAM_USABLE = 0.90

# Réduction linéaire appliquée à chaque nouvelle tentative après un OOM.
# 0,8 en côté = 0,64 en pixels : assez pour changer le résultat, assez peu pour
# ne pas sacrifier l'agrandissement dès le premier échec.
HD_RETRY_FACTOR = 0.8
HD_MAX_RETRIES = 2

# Débruitage du PREMIER passage (img2img avant l'agrandissement). sd.cpp calcule
# t_enc = pas × force : à 0,15 sur 8 pas ça fait un seul pas, à très bas sigma —
# l'image d'origine est pratiquement recopiée. On ne peut pas le supprimer (la
# passe HD s'accroche derrière une génération), alors on le rend négligeable.
HD_FIRST_PASS_STRENGTH = 0.15


def _weights_bytes(model: registry.BaseModel) -> int:
    """Taille sur disque des poids qui atterrissent sur le GPU.

    Approximation volontairement grossière — mais mesurée, pas devinée : un
    GGUF occupe en VRAM à peu près sa taille de fichier. On ne compte QUE la
    diffusion : l'encodeur de texte est déchargé en RAM, et le VAE est
    négligeable devant le reste.
    """
    for role in ("diffusion", "model"):
        p = _component(model, role)
        if p is not None:
            try:
                return Path(p).stat().st_size
            except OSError:
                pass
    return 0


def hd_pixel_budget(model: registry.BaseModel, vram_gb: float | None,
                    free_gb: float | None = None) -> int:
    """Nombre de pixels que la passe HD peut viser sur cette carte.

    `free_gb` = VRAM réellement libre à l'instant T. Quand on l'a, elle prime :
    budgéter sur la VRAM TOTALE revient à supposer la carte vide, ce qui est
    faux dès qu'un navigateur, un jeu ou une autre application y a pris sa part
    — et c'est alors l'OOM garanti. On garde le total comme repli, et on ne
    dépasse jamais ce que le libre autorise.

    0 = AUCUNE mesure disponible (pas de GPU détecté) : on ne plafonne pas, on
    laisse la reprise automatique faire le travail plutôt que d'inventer une
    limite. À ne pas confondre avec « mesuré, et ça ne rentre pas » : là on
    renvoie le plancher, c'est-à-dire le plafond le plus SERRÉ possible. Rendre
    0 dans ce cas revenait à tenter la pleine taille précisément quand la
    mémoire manquait le plus — soit exactement l'inverse du but.
    """
    usable = None
    for candidate in (free_gb, vram_gb):
        if candidate and candidate > 0:
            v = candidate * (1024 ** 3) * HD_VRAM_USABLE
            usable = v if usable is None else min(usable, v)
    if usable is None:
        return 0
    return max(HD_MIN_PIXELS,
               int((usable - _weights_bytes(model)) / HD_COMPUTE_BYTES_PER_PX))


def hd_upscale(model_id: str, image, scale: float = 2.0,
               upscaler: str = "Lanczos", denoise: float = 0.4,
               prompt: str = "", negative: str = "", steps: int = 0,
               hd_steps: int = 0, seed: int = -1,
               preview_path: Path | None = None,
               log: Callable[[str], None] | None = None) -> list[Path]:
    """Passe **HD** native sd.cpp : agrandir puis re-débruiter l'image ENTIÈRE.

    Ni PyTorch, ni SDXL, ni découpage en tuiles — donc aucune couture possible,
    et c'est le modèle de génération installé (Krea 2, Flux.2) qui redessine le
    détail, dans le style qu'il connaît déjà.

    Déroulé côté sd.cpp, en une seule commande : img2img très léger à la taille
    d'origine → agrandissement (latent, Lanczos ou un ESRGAN) → second
    débruitage à la taille finale. `denoise` règle ce second passage : c'est le
    seul réglage qui compte vraiment ici.
    """
    from PIL import Image
    sd_cli = settings.find_sd_cli()
    if sd_cli is None:
        raise sdcpp.EngineError(
            "The sd-cli binary was not found. Run the installation (install.bat).")
    if not sdcpp.hires_supported(sd_cli):
        raise sdcpp.EngineError(
            "Your sd.cpp engine does not know the HD pass yet (the “--hires” "
            "option).\n→ Run update.bat to fetch a recent version, "
            "then restart the application.")
    prefs = settings.load_prefs()
    model = registry.get_base_model(model_id, prefs)
    if model is None:
        raise sdcpp.EngineError(f"Unknown model: {model_id}")

    settings.ensure_dirs()
    src = settings.TMP_DIR / "hd_in.png"
    im = Image.open(image).convert("RGB") if isinstance(image, (str, Path)) \
        else image.convert("RGB")
    im.save(src)
    ow, oh = im.size

    # Taille de travail : c'est à cette taille que sd.cpp redimensionne l'image
    # d'entrée pour le premier passage.
    bw, bh = _align_up(ow), _align_up(oh)

    # Deux plafonds, et on réduit toujours le FACTEUR plutôt que de rogner :
    # le cadrage demandé doit rester celui qui sort.
    #   1. le côté, au-delà duquel le modèle quitte son échelle d'entraînement ;
    #   2. le nombre de PIXELS que la VRAM peut porter — c'est celui qui mord en
    #      pratique, parce que le tampon du second débruitage s'ajoute aux poids.
    scale = float(scale)
    prof = hardware.auto_profile(settings.generation_gpu_index(prefs))
    vram = prof.gpu.vram_gb if prof.gpu else None
    if max(bw, bh) * scale > HD_MAX_SIDE:
        scale = max(1.25, HD_MAX_SIDE / max(bw, bh))
        if log:
            log(f"[hd] factor lowered to ×{scale:.2f} to stay under "
                f"{HD_MAX_SIDE} px on a side.")
    free = hardware.free_vram_gb(prof.gpu.index if prof.gpu else None)

    # Exécution segmentée : quand le moteur sait DÉCOUPER son graphe pour tenir
    # dans un budget, notre estimation en pixels cesse d'être la contrainte —
    # ce n'est plus « ça rentre d'un bloc ou ça casse ». On l'active ici même si
    # la préférence laisse la génération ordinaire tranquille : c'est la passe HD
    # qui souffre du tout-ou-rien, pas une génération à la taille native.
    #
    # Le budget en pixels est alors ABANDONNÉ plutôt que relâché à moitié :
    # le garder brimerait précisément ce qu'on vient de rendre possible. Le vrai
    # plancher est trouvé par la reprise automatique, qui mesure au lieu d'estimer.
    cut = sdcpp.max_vram_arg(prefs.get("max_vram") or sdcpp.MAX_VRAM_AUTO)
    if cut and not sdcpp.max_vram_supported(sd_cli):
        cut = ""
    if cut:
        if log:
            log(f"[hd] segmented run (--max-vram {cut}): the engine splits "
                "its graph to fit in the free VRAM instead of allocating "
                "in one block.")
    else:
        budget = hd_pixel_budget(model, vram, free)
        if budget and bw * bh * scale * scale > budget:
            scale = max(1.25, (budget / (bw * bh)) ** 0.5)
            if log:
                have = (f"{free:.1f} GB free" if free else
                        f"{vram:.0f} GB of VRAM" if vram else
                        "the available VRAM")
                log(f"[hd] factor lowered to ×{scale:.2f}: past that, the "
                    f"second denoise's buffer does not fit in {have} with "
                    "this model loaded.")
    if log and free and vram and free < vram * 0.75:
        # Utile à savoir AVANT de lancer : de la VRAM est prise ailleurs.
        log(f"[hd] {free:.1f} GB free of {vram:.0f} — another application is "
            "holding the card. Close it to aim higher.")

    d = dict(model.defaults)
    base_steps = int(steps or d.get("steps", 8) or 8)

    def _attempt(sc: float, stream: bool = False) -> list[Path]:
        tw, th = _align_up(bw * sc), _align_up(bh * sc)
        hires = sdcpp.HiresParams(
            scale=sc, upscaler=upscaler or "Lanczos",
            upscalers_dir=registry.upscalers_dir(),
            denoise=float(denoise), steps=int(hd_steps or 0),
            target_width=tw, target_height=th,
            # Ne sert que si l'agrandisseur intermédiaire est un ESRGAN : même
            # correction de tuilage que pour l'agrandissement simple.
            tile_size=sdcpp.upscale_tile_size(tw, th, vram))
        if log:
            log(f"HD “{model.name}”: {ow}×{oh} → {tw}×{th} (×{sc:.2f}), "
                f"enlarger “{hires.upscaler}”, detail {denoise:g}.")
            log("[hd] second denoise over the WHOLE image: no tiles, so no "
                "seam is possible.")
        got = generate(
            model_id=model_id, prompt=prompt, negative=negative,
            steps=base_steps,
            cfg_scale=float(d.get("cfg_scale", 1.0) or 1.0),
            width=bw, height=bh, seed=seed, batch_count=1,
            sampler=d.get("sampler") or "euler",
            schedule=("" if d.get("scheduler") in (None, "", "auto")
                      else d["scheduler"]),
            init_image=src, strength=HD_FIRST_PASS_STRENGTH,
            preview_path=preview_path, hires=hires, max_vram=cut,
            stream_layers=True if stream else None, log=log)
        # Taille RÉELLE : sd.cpp peut avoir arrondi au-dessus de notre demande
        # pour tomber sur son propre multiple. Autant lire le résultat que
        # d'affirmer une taille qu'on n'a pas vérifiée.
        if log and got:
            try:
                with Image.open(got[0]) as res:
                    if res.size != (tw, th):
                        log(f"[hd] actual final size: {res.width}×"
                            f"{res.height} (aligned by sd.cpp).")
            except OSError:
                pass
        return got

    # Reprise automatique sur manque de VRAM. Le budget calculé plus haut n'est
    # qu'une estimation ; ceci est la mesure. Un OOM est le seul échec qui vaille
    # une nouvelle tentative — tout le reste échouerait à l'identique.
    #
    # ORDRE DES REPRISES. Baisser le facteur coûte des pixels, définitivement.
    # Le streaming des couches coûte de la bande passante PCIe, donc du temps —
    # et rend l'image demandée. Entre perdre 20 % de côté et attendre plus
    # longtemps, c'est à l'utilisateur de trancher, mais le défaut raisonnable
    # est de tenter d'abord ce qui ne sacrifie rien du résultat.
    #
    # Le moteur documente cette échelle (docs/performance.md) : « --offload-to-cpu
    # → + --max-vram → + --stream-layers », et annonce des modèles 3 à 4 fois
    # plus gros que la VRAM brute une fois les trois cumulés. On avait déjà les
    # deux premiers barreaux ; celui-ci manquait.
    stream = sdcpp.stream_layers_possible(sd_cli, prefs.get("flags") or {},
                                          prefs.get("params_backend") or "")
    streaming_on = bool(prefs.get("stream_layers"))
    # On compte les BAISSES DE FACTEUR, pas les tentatives : la tentative en
    # streaming ne sacrifie aucun pixel, elle ne doit donc pas consommer un
    # barreau de l'échelle de repli. Sans ça, activer le streaming coûterait
    # une réduction de taille — exactement ce qu'il sert à éviter.
    drops = 0
    while True:
        try:
            return _attempt(scale, stream=streaming_on)
        except sdcpp.VramError:
            last = scale
            if sdcpp.was_cancelled():
                raise
            # 1er recours : garder le facteur, charger les couches depuis la
            # RAM. Une seule fois — si ça n'a pas suffi, insister ne changera
            # rien et il faut vraiment descendre.
            if stream and not streaming_on:
                streaming_on = True
                if log:
                    log(f"[hd] not enough VRAM at ×{last:.2f} → we keep the factor "
                        "and stream the model's layers from RAM as the "
                        "computation goes (--stream-layers). It is slower, "
                        "but the image stays at the size you asked for.")
                continue
            if drops >= HD_MAX_RETRIES:
                raise
            scale = max(1.25, scale * HD_RETRY_FACTOR)
            if scale >= last:
                raise      # plancher atteint : insister ne changerait rien
            drops += 1
            if log:
                log(f"[hd] not enough VRAM at ×{last:.2f} → retrying at "
                    f"×{scale:.2f}.")
