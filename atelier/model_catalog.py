"""One download catalog for image models, Toolkit models and media dependencies."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

from . import (
    addons,
    downloader,
    fastwan,
    h3_image_fidelity,
    h3_image_pdmd,
    krea_distill,
    krea_realism_v2,
    kromoss,
    ltx_video,
    model_store,
    moss_dmd,
    registry,
    settings,
    taesd,
    transfers,
)
from .engine import tools
from .engine.local_jobs import LocalJob

JOB = LocalJob()
CATEGORIES = ["All", "Image generation", "Toolkit", "Video & 3D"]


@dataclass(frozen=True)
class Package:
    id: str
    name: str
    category: str
    note: str
    variants: tuple = ()


def packages(prefs=None):
    images = [
        Package(
            "image:" + m.id,
            f"Vintage restore · {m.name}" if m.defaults.get("restoration_only") else m.name,
            "Toolkit" if m.defaults.get("restoration_only") else "Image generation",
            m.description,
        )
        for m in registry.load_base_models(prefs or settings.load_prefs())
    ]
    toolkit = [
        ("depth", "Depth Anything 3 · Small", "Depth and normals (DA3-SMALL, ~137 MB); one shared installation for all depth tools.", ()),
        ("bg", "BiRefNet HR Matting · 8K foreground cutout",
         "High-resolution background removal & alpha matting (~444 MB, MIT license). "
         "Recommended: BiRefNet HR Matting (2048 px) or Dynamic Matting (aspect-preserving up to 3072 px) "
         "with full-res 8K Guided Filter edge snapping and color decontamination.",
         tuple((spec["label"], key) for key, spec in tools.BG_VARIANTS.items())),
        ("describe", "Image description · Qwen2.5-VL 3B", "Vision-language model for Image → prompt (~7.5 GB).", ()),
        ("sam", "SAM 1 base · legacy", "Legacy click segmentation and masks (~375 MB). SAM 2.1 is also available.", ()),
        ("upscalers", "ESRGAN upscalers · GGUF", "Shared ESRGAN weights for the image engine; no extra image-generation model.", ()),
        ("modern", "Modern upscalers · Spandrel", "Shared modern upscale weights and their runtime (SwinIR / RealPLKSR / DAT).", ()),
    ]
    tiny = [Package("taesd:"+s.key, "TAESD / "+s.name, "Image generation",
                    f"Optional tiny autoencoder ({s.size / 1e6:.2f} MB). One shared file per VAE architecture. "
                    "Preview-only keeps the original final VAE; full encoding/decoding trades detail for speed.")
            for s in taesd.SPECS.values()]
    return images + tiny + [Package("moss:dmd", "MOSS SFT · DMD 8-step adapter", "Image generation",
                            "Optional 1.19 GB LoRA for MOSS-Image SFT. Select DMD fast (8 steps) in Images after downloading. "
                            "Reuses the installed image model, encoder and VAE; no second base checkpoint."),
                           Package("kromoss:dmd2", "Kromoss · DMD2 8-step adapter", "Image generation",
                                   "Optional 1.19 GB LoRA from lodestones/Kromoss. Select DMD2 fast (8 steps) "
                                   "in Images → Kromoss. Strength 1, applied at runtime. Apache-2.0, public weights."),
                           Package("krea:distill", "Krea 2 Turbo · 4-step distillation LoRA", "Image generation",
                                   "Optional 438 MB adapter by lvladikov (checkpoint 133000). Reuses Krea 2 Turbo weights. "
                                   "After installation, select 4 steps + distillation LoRA in Images → Krea 2 Turbo. "
                                   "Krea 2 Community License."),
                           Package("krea:realism-v2", "Krea 2 Turbo · Realism V2 LoRA", "Image generation",
                                   "Optional 1.56 GB realism LoRA by RudySen (Krea2-realism-V2). Reuses Krea 2 Turbo weights. "
                                   "After installation, select Realism V2 LoRA (8 steps) in Images → Krea 2 Turbo."),
                           Package("h3-image:fidelity", "MiniMax H3 Image · Reference Fidelity LoRA", "Image generation",
                                   "Optional 149 MB image-editing LoRA by banyenbkk (Epoch 10 recommended). Preserves faces, "
                                   "clothing, accessories and colors across pose/scene edits. Select Reference Fidelity LoRA "
                                   "(LCM, 6 steps) in Images → MiniMax H3 Image."),
                           Package("h3-image:pdmd-2step", "MiniMax H3 Image · pDMD 2-step LoRA", "Image generation",
                                   "Optional 1.96 GB 2-step distillation LoRA by akhaliq (Apache-2.0, compatible with W4A8 and "
                                   "INT8 ConvRot). Select pDMD fast (Euler, 2 steps) in Images → MiniMax H3 Image.")] + [Package("tool:"+key,name,"Toolkit",note,variants) for key,name,note,variants in toolkit] + [
        Package("addon:sam2","SAM 2.1 small","Toolkit","Click-to-cutout segmentation (~184 MB checkpoint)."),
        Package("addon:kandinsky-sr", "Kandinsky ImageSR 2.0 · 1-step upscaler", "Toolkit",
                "Prompt-free one-step diffusion upscaler & ×1 enhancer by Kandinsky Lab (MIT + Apache-2.0 FLUX.1 VAE). "
                "Recommended: Native sd.cpp GGUF Q8_0 (4.1 GB · 100% VRAM on 11–12 GB GPUs · 43.14 dB PSNR · ×1/×2/×4 · no Torch venv). "
                "Legacy Diffusers BF16 (10.4 GB) remains available as an optional variant.",
                _kandinsky_sr_variants()),
        Package("addon:pbr", "PBR Maps AI · Marigold IID + Normals", "Toolkit",
                "Optional AI PBR decomposition (de-lit Albedo, Roughness, Metallic, Normals) via public "
                "Marigold FP16 pipelines (~4.31 GB deduplicated). Fast analytical PBR works without installing this."),
        Package("addon:unlimited-svg", "Unlimited-SVG · Image to editable SVG", "Toolkit",
                "Baidu ERNIE Multimodal image-to-SVG converter (MIT license, 0.5B active MoE parameters, "
                "2048 × 2048 global view). Redraws CAD, diagrams, logos and illustrations into structured "
                "multi-layer .svg files (~6.68 GB pinned weights in an isolated Transformers 4.46 venv)."),
        Package("addon:comfyui-backend", "ComfyUI backend · local inference server", "Toolkit",
                "Managed isolated ComfyUI + ComfyUI-GGUF runtime for Settings → Generation backend. "
                "Keeps models cached in RAM/VRAM between runs and shares Turbo-Slop's models/ folder."),
        Package(fastwan.PACKAGE, "FastWan 2.2 · 5B FullAttn", "Video & 3D",
                "Tools & 3D → FastWan 2.2 Video. Three-step text or image animation via sd.cpp. "
                "The two versions share UMT5 Q8 and the Wan 2.2 VAE (7.45 GB combined). "
                "The complete pack is about 11.7 GB for Q6 or 12.9 GB for Q8.",
                fastwan.VARIANTS),
        Package("video:minimax-h3", "MiniMax H3 Video & HyperFlow Flash", "Video & 3D",
                "Synchronized 24 fps video + stereo audio via native sd-cli (--mode vid_gen). "
                "HyperFlow H3 Flash Q4_K_M (9.05 GB, 4-8 steps) + Sol-H3-VAE (1.99 GB) + shared H3 encoder "
                "tuned for 11-12 GB GPUs (RTX 2080 Ti / RTX 3060) + 64 GB RAM.",
                _h3_video_variants()),
        Package(ltx_video.PACKAGE, "LTX-2.5 · 22B Video + Audio", "Video & 3D",
                "Tools & 3D → LTX-2.5 Video + Audio. Synchronized 24 fps video + stereo audio via native sd-cli "
                "(100% ungated Unsloth Dynamic 2.0 GGUF + Gemma 4 12B Q4_K_M/Q6_K + Conv VAE + Audio VAE + ×2 Spatial Upscaler). "
                "Distilled runs in 8 + 3 steps (CFG 1.0) tuned for 11–12 GB GPUs + 64 GB RAM.",
                ltx_video.VARIANTS),
        Package("seed:convrot","SeedVR2 · ConvRot","Video & 3D","Installs the native ConvRot runtime and only the selected model. All SeedVR2 variants reuse one VAE.",
                tuple((key,key) for key in addons.SEED_CONVROT_MODELS)),
        Package("seed:classic","SeedVR2 · classic GGUF","Video & 3D","Legacy GGUF runtime, selected model and the same shared SeedVR2 VAE.",tuple((key,key) for key in addons.SEED_MODELS)),
        Package("3d:trellis","TRELLIS.2","Video & 3D","3D engine and selected weight set; decoders/DINO are reused by Pixal3D.",(("Q4","q4"),("Q8","q8"),("F16","f16"))),
        Package("3d:pixal","Pixal3D","Video & 3D","3D engine, selected Pixal3D flows and required TRELLIS shared components.",
                tuple((f"{v.upper()} · {r}",f"{v}:{r}") for v in ("q4","q8","f16") for r in (512,1024))),
    ]


def _h3_video_variants():
    from . import h3_video
    return h3_video.catalog_variants()


def _kandinsky_sr_variants():
    from . import kandinsky_sr
    return kandinsky_sr.CATALOG_VARIANTS


def get(key):
    return next((p for p in packages() if p.id == key), None)


def choices(category="All", query=""):
    query = (query or "").strip().casefold()
    return [(f"{p.name} · {p.category}",p.id) for p in packages()
            if (category == "All" or p.category == category) and query in (p.name+" "+p.note).casefold()]


def _variant(package, variant):
    if package.variants:
        if variant not in {v for _,v in package.variants}:
            raise ValueError("Choose a listed model variant.")
    elif variant not in (None, ""):
        raise ValueError("This package has no weight variant selector.")


def ready(key, variant=None):
    p = get(key)
    if not p:
        return False
    raw_variant = variant
    variant = variant or (p.variants[0][1] if p.variants else None)
    if p.variants and variant not in {v for _,v in package_variants(p)}:
        return False
    if key.startswith("image:"):
        return registry.model_is_ready(registry.get_base_model(key[6:],settings.load_prefs()))
    if key == "moss:dmd":
        return moss_dmd.ready()
    if key == "kromoss:dmd2":
        return kromoss.ready()
    if key == "krea:distill":
        return krea_distill.ready()
    if key == "krea:realism-v2":
        return krea_realism_v2.ready()
    if key == "h3-image:fidelity":
        return h3_image_fidelity.ready()
    if key == "h3-image:pdmd-2step":
        return h3_image_pdmd.ready()
    if key.startswith("taesd:"):
        return taesd.ready(taesd.SPECS[key[6:]])
    if key.startswith("tool:"):
        name=key[5:]
        if name == "bg":
            return tools.bg_is_installed(None if raw_variant is None else variant)
        if name in {"modern","upscalers"}:
            entries = registry.modern_upscaler_files() if name == "modern" else registry.upscaler_config().get("files",[])
            return bool(entries) and all((registry.upscalers_dir() / (e['file'] if isinstance(e,dict) else e)).is_file() for e in entries)
        return bool(getattr(tools,name+"_is_installed")())
    if key == "addon:kandinsky-sr":
        from . import kandinsky_sr
        if raw_variant is None:
            return kandinsky_sr.any_ready()
        if variant == "gguf":
            return kandinsky_sr.gguf_ready()
        if variant == "flash-gguf":
            return kandinsky_sr.flash_ready()
        return kandinsky_sr.ready()
    if key == "addon:pbr":
        from . import pbr
        return pbr.ready()
    if key == "addon:unlimited-svg":
        from . import unlimited_svg
        return unlimited_svg.ready()
    if key == "addon:comfyui-backend":
        from .engine import comfy_backend
        return comfy_backend.is_managed_installed()
    if key == fastwan.PACKAGE:
        return fastwan.ready(variant)
    if key == ltx_video.PACKAGE:
        return ltx_video.ready(variant)
    if key == "video:minimax-h3":
        from . import h3_video
        return h3_video.ready(variant)
    if key.startswith("addon:"):
        return addons.ready(key[6:])
    if key.startswith("seed:"):
        addon = "seedvr2-convrot" if key.endswith("convrot") else "seedvr2"
        filename = (addons.SEED_CONVROT_MODELS if key.endswith("convrot") else addons.SEED_MODELS).get(variant)
        folder=addons.root("seedvr2") / "models"
        return addons.ready(addon) and bool(filename) and all((folder / f).is_file() for f in (filename,"ema_vae_fp16.safetensors"))
    from .engine import trellis
    if key == "3d:trellis":
        return trellis.is_ready() and trellis.models_ready(variant)
    if key == "3d:pixal":
        v,res=variant.split(":")
        return trellis.is_ready() and trellis.pixal_ready(v,int(res))
    return False


def package_variants(p):
    return p.variants


def details(key, variant=None):
    p=get(key)
    if not p:
        return "Choose a model or toolkit package."
    state="Installed" if ready(key,variant) else "Installation / download needed"
    return f"### {p.name}\n**{state}** · {p.category}\n\n{p.note}\n\n" \
           "Existing compatible weights are retained. Runtime packages may need additional disk space."


def component_details(model):
    all_models=registry.load_base_models(settings.load_prefs())
    lines=["| Component | Selected weight | Used by |", "| --- | --- | --- |"]
    for c in model.components:
        users=[m.name for m in all_models if any(x.repo == c.repo and x.base_glob() == c.base_glob() for x in m.components)]
        file=registry.resolve_component_path(c)
        label=(file.name+" · installed") if file else c.requested()
        lines.append(f"| {c.role} | `{label}` | {', '.join(users)} |")
    return "\n".join(lines)


def install(key, variant=None, log=print):
    p=get(key)
    if p is None or key.startswith("image:"):
        raise ValueError("Choose a toolkit/media package; image weights use their dedicated controls.")
    if key == "addon:kandinsky-sr" and variant is None:
        variant = "gguf"
    _variant(p,variant)
    command=None
    with JOB.session(), transfers.cancel_scope(JOB.check):
        if key == "moss:dmd":
            moss_dmd.install(log)
        elif key == "kromoss:dmd2":
            kromoss.install(log)
        elif key == "krea:distill":
            krea_distill.install(log)
        elif key == "krea:realism-v2":
            krea_realism_v2.install(log)
        elif key == "h3-image:fidelity":
            h3_image_fidelity.install(log)
        elif key == "h3-image:pdmd-2step":
            h3_image_pdmd.install(log)
        elif key.startswith("taesd:"):
            taesd.install(key[6:], log)
        elif key == fastwan.PACKAGE:
            fastwan.verified(variant, download=True, check=JOB.check, log=log)
        elif key == ltx_video.PACKAGE:
            ltx_video.verified(variant, include_audio=True, include_upscaler=True,
                               download=True, check=JOB.check, log=log)
        elif key == "video:minimax-h3":
            from . import h3_video
            h3_video.download_pack(diffusion_key=variant, log=log)
        elif key == "addon:kandinsky-sr" and variant == "gguf":
            from . import kandinsky_sr
            kandinsky_sr.download_gguf(log=log)
        elif key.startswith("tool:"):
            name=key[5:]
            if name in {"modern","upscalers"}:
                if name == "modern":
                    JOB.run([sys.executable,"-u",settings.ROOT/"scripts/setup_tools.py","spandrel"],log,
                            env=settings.child_env(settings.generation_gpu_index(settings.load_prefs())))
                for message in (downloader.download_modern_upscalers(log) if name == "modern" else downloader.download_upscalers(log)):
                    JOB.check();log(message)
            else:
                command=["setup_tools.py",name]
                if name == "bg" and variant:
                    command += ["--variant", variant]
        elif key.startswith("addon:"):
            name=key[6:]
            if name == "comfyui-backend":
                from .engine import comfy_backend
                comfy_backend.stop_managed()
            command=["setup_sam2.py", name] if name == "sam2" else ["setup_media.py", name]
            if name == "kandinsky-sr" and variant == "flash-gguf":
                command += ["--variant", "flash-gguf"]
        elif key.startswith("seed:"):
            addon="seedvr2-convrot" if key.endswith("convrot") else "seedvr2"
            command=["setup_media.py",addon]
            if key.endswith("convrot"):
                command += ["--precision", "int8" if variant.endswith("int8") else "w4a8"]
        elif key.startswith("3d:"):
            from .engine import trellis
            if trellis.resident_is_running():
                trellis.resident_stop()
            command=["get_trellis.py","--variant",variant] if key.endswith("trellis") else [
                "get_trellis.py","--pixal3d","--variant",variant.split(":")[0],"--resolution",variant.split(":")[1]]
        if command:
            env=settings.child_env(settings.generation_gpu_index(settings.load_prefs()))
            if command[0] == "setup_media.py" and command[1].startswith("seedvr2"):
                from . import seedvr2_acceleration
                env=seedvr2_acceleration.triton_env(env,addons.root(command[1])/".venv/Lib/site-packages")
                env["PYTHONPATH"]=str(settings.ROOT)
            JOB.run([sys.executable,"-u",settings.ROOT/"scripts"/command[0],*command[1:]],log,
                    env=env)
        if key.startswith("seed:"):
            name=(addons.SEED_CONVROT_MODELS if key.endswith("convrot") else addons.SEED_MODELS)[variant]
            repo="ussoewwin/SeedVR2-ConvRot-INT8-and-w4a8" if key.endswith("convrot") else "AInVFX/SeedVR2_comfyUI"
            for source,filename in ((repo,name),("numz/SeedVR2_comfyUI","ema_vae_fp16.safetensors")):
                JOB.check()
                transfers.hf_hub_download(repo_id=source,filename=filename,local_dir=str(addons.root("seedvr2")/"models"))
        JOB.check()
        if not ready(key,variant):
            raise RuntimeError("The package is incomplete. See the install log and retry to resume missing files.")
    log("Selected package is installed. Refresh the tool page or restart the interface if its controls were already open.")


def consolidate(log=print):
    with JOB.session():
        result=model_store.consolidate(log, JOB.check)
    log(f"Shared {result['linked_files']} identical file(s); released {result['saved_bytes']/1e9:.2f} GB. "
        f"Kept separate: {result['separate_files']} (different volumes or hard links unavailable).")
    return result
