"""Run Kandinsky ImageSR 2.0 offline inside its isolated PyTorch/Diffusers venv."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from PIL import Image, ImageOps


def _add_source(addon_root: Path) -> None:
    src = addon_root / "source" / "src"
    if src.is_dir() and str(src) not in sys.path:
        sys.path.insert(0, str(src))


def _resolve_dtype(torch, requested: str):
    if requested == "bf16":
        return torch.bfloat16
    if requested == "fp16":
        return torch.float16
    if torch.cuda.is_available():
        # PyTorch's is_bf16_supported() defaults to including_emulation=True,
        # which returns True on Turing (RTX 2080 Ti, sm_75) and runs BF16 in
        # slow software emulation. Require native BF16 Tensor Cores (Ampere+, sm_80+).
        major, _ = torch.cuda.get_device_capability(0)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


def _resolve_memory_mode(torch, requested: str) -> str:
    if requested != "auto":
        return requested
    if not torch.cuda.is_available():
        return "gpu"
    total_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if hasattr(torch.cuda, "mem_get_info"):
        free_bytes, _ = torch.cuda.mem_get_info(0)
        total_gib = min(total_gib, free_bytes / (1024 ** 3))
    # 5B transformer is ~10.25 GB: stream transformer blocks on <=14 GB GPUs
    # (RTX 2080 Ti / 3060), stage whole modules on 15-20 GB, keep resident on >=21 GB.
    if total_gib <= 14.5:
        return "sequential"
    if total_gib < 21.0:
        return "model"
    return "gpu"


def _batch_plan(jobs, scale, tile_size, free_gib=0):
    """Reserve the largest padded canvas and choose the number of tiles per pass.

    The pipeline holds RGB and blend weights in FP32 on the GPU (16 B/px).
    Normalization can briefly double this after tile inference finishes.
    """
    pixels = 0
    for job in jobs:
        with Image.open(job["input"]) as source:
            w, h = source.size
        pixels = max(pixels, max(tile_size, w * scale) * max(tile_size, h * scale))
    canvas_gib = pixels * 16 / (1024 ** 3)
    headroom = max(3.0 + canvas_gib, 0.5 + 2 * canvas_gib)
    # Two tiles share a streamed transformer pass. Slice VAE batches to
    # avoid doubling the largest 1024px encode/decode activations on Turing.
    # Leave at least 4 GiB for streamed and resident blocks after the reserve.
    if (pixels > tile_size ** 2 and tile_size == 1024 and free_gib >= 9
            and free_gib >= headroom + 4.75):
        return headroom + 0.75, 2
    return headroom, 1


def _try_attach_strata_ring(
    pipe,
    torch,
    cuda_dev,
    *,
    pure: bool = False,
    vram_headroom_gb: float = 3.0,
) -> str | None:
    transformer = getattr(pipe, "transformer", None)
    blocks = getattr(transformer, "visual_transformer_blocks", None)
    nn_mod = getattr(torch, "nn", None)
    module_list_cls = getattr(nn_mod, "ModuleList", None)
    if module_list_cls is None or not isinstance(blocks, module_list_cls) or len(blocks) < 2:
        return None
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from _strata_ring import StrataRingModuleList

    # Timing creates per-block CUDA events for every tile in the batch.
    # Keep production runs allocation-free on this path.
    ring = StrataRingModuleList(blocks, device=cuda_dev, enable_timing=False)
    transformer.visual_transformer_blocks = ring
    try:
        # Only the small head/tail modules and VAE move before cache sizing.
        transformer.to(cuda_dev)
        if hasattr(pipe, "vae"):
            pipe.vae.to(cuda_dev)
        resident = ring.ensure_gpu_ready(
            device=cuda_dev,
            cache_vram_gb=0.0 if pure else -1.0,
            vram_headroom_gb=vram_headroom_gb,
        )
    except Exception:
        # Restore a usable, complete pipeline before attaching Diffusers hooks.
        transformer.visual_transformer_blocks = blocks
        ring.release_gpu()
        transformer.to("cpu")
        if hasattr(pipe, "vae"):
            pipe.vae.to("cpu")
        raise
    pipe._strata_ring = ring
    kind = "strata_pure" if pure else "strata_hybrid"
    print(
        f"StrataRing ready ({kind}): {resident}/{len(ring)} resident blocks, "
        f"{len(ring) - resident} streamed via 2-slot pinned DMA "
        f"(ring VRAM={ring.active_vram_bytes / (1024 ** 2):.0f} MB, pack={ring.pack_s:.2f}s).",
        flush=True,
    )
    return f"{kind}({resident}/{len(ring)})"


def _configure_memory(pipe, torch, mem_mode: str, device: str, dtype, *,
                      automatic: bool = False, headroom_gib: float = 3.0) -> str:
    if device != "cuda":
        pipe.to("cpu")
        return "cpu"
    # Keep the 167 MB FLUX VAE in float32 when running FP16 on Turing to avoid
    # FP16 VAE overflow/black tiles while costing only ~335 MB of VRAM.
    if dtype == torch.float16 and hasattr(pipe, "vae"):
        pipe.vae.to(dtype=torch.float32)

    cuda_dev = torch.device("cuda")
    if mem_mode in ("strata", "strata_pure") or (automatic and mem_mode != "gpu"):
        try:
            attached = _try_attach_strata_ring(
                pipe,
                torch,
                cuda_dev,
                pure=(mem_mode == "strata_pure"),
                vram_headroom_gb=headroom_gib,
            )
            if attached is not None:
                return attached
        except Exception as exc:
            print(f"StrataRing unavailable ({exc}); falling back to Diffusers offload…", flush=True)

    if mem_mode in ("sequential", "strata", "strata_pure"):
        # Block-level group offload is 5-15x faster than accelerate's leaf-level
        # sequential offload while keeping peak VRAM under ~3.5 GB.
        if hasattr(pipe, "transformer") and hasattr(pipe.transformer, "enable_group_offload"):
            cpu_dev = torch.device("cpu")
            for use_stream in (True, False):
                try:
                    pipe.transformer.enable_group_offload(
                        onload_device=cuda_dev,
                        offload_device=cpu_dev,
                        offload_type="block_level",
                        num_blocks_per_group=1,
                        use_stream=use_stream,
                    )
                    pipe.vae.to(cuda_dev)
                    return "block_stream" if use_stream else "block"
                except Exception as exc:
                    print(f"Group offload (stream={use_stream}) unavailable ({exc}); trying fallback…",
                          flush=True)
        pipe.enable_sequential_cpu_offload()
        return "sequential"
    if mem_mode == "model":
        pipe.enable_model_cpu_offload()
        return "model"
    pipe.to("cuda")
    return "gpu"


def _probe(addon_root: Path) -> None:
    _add_source(addon_root)
    import diffusers
    import torch
    from kandinsky_image_sr import KandinskyImageSRPipeline  # noqa: F401

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        major, minor = torch.cuda.get_device_capability(0)
        bf16_native = major >= 8
        print(f"Kandinsky ImageSR 2.0 probe OK: {name} (sm_{major}{minor}, {vram:.1f} GB VRAM, "
              f"native_bf16={bf16_native}, torch={torch.__version__}, diffusers={diffusers.__version__})",
              flush=True)
    else:
        print(f"Kandinsky ImageSR 2.0 probe OK (CPU mode, torch={torch.__version__}, "
              f"diffusers={diffusers.__version__})", flush=True)


def _upscale_one(pipe, orig_infer, tile_positions, input_path, output_path, args,
                 label: str = "", tile_batch_size: int = 1) -> None:
    with Image.open(input_path) as raw:
        raw = ImageOps.exif_transpose(raw)
        has_alpha = raw.mode in ("RGBA", "LA") or (raw.mode == "P" and "transparency" in raw.info)
        alpha = raw.convert("RGBA").getchannel("A") if has_alpha else None
        rgb = raw.convert("RGB")

    tile_size = int(getattr(pipe.config, "tile_size", 1024))
    lq_tile = tile_size // int(args.upscale)
    stride = max(1, int(lq_tile * (1.0 - float(args.overlap))))
    n_rows = len(tile_positions(max(rgb.height, lq_tile), lq_tile, stride))
    n_cols = len(tile_positions(max(rgb.width, lq_tile), lq_tile, stride))
    total_tiles = n_rows * n_cols
    print(
        f"{label}Upscaling {total_tiles} tile(s) ({n_cols} × {n_rows}, tile={tile_size}px, "
        f"overlap={args.overlap:.2f}, tiles per pass={min(tile_batch_size, total_tiles)})…",
        flush=True,
    )

    t1 = time.monotonic()
    done_tiles = [0]
    if callable(orig_infer):
        def _logged_infer_tiles(pixels, timestep, dev):
            t_tile = time.monotonic()
            out = orig_infer(pixels, timestep, dev)
            done_tiles[0] += int(pixels.shape[0])
            dt = time.monotonic() - t_tile
            elapsed = time.monotonic() - t1
            rem = max(0, total_tiles - done_tiles[0]) * (elapsed / max(1, done_tiles[0]))
            print(
                f"{label}Tile {done_tiles[0]}/{total_tiles} done "
                f"({dt:.1f}s · elapsed {elapsed:.0f}s · ETA {rem:.0f}s)",
                flush=True,
            )
            return out

        pipe._infer_tiles = _logged_infer_tiles

    try:
        result = pipe(
            rgb,
            upscale_factor=args.upscale,
            creativity=args.creativity,
            overlap=args.overlap,
            tile_batch_size=min(tile_batch_size, total_tiles),
        ).images[0]
    finally:
        if callable(orig_infer):
            pipe._infer_tiles = orig_infer

    if alpha is not None:
        alpha_up = alpha.resize(result.size, Image.Resampling.LANCZOS)
        result = result.convert("RGBA")
        result.putalpha(alpha_up)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    result.save(output_path, format="PNG")
    print(
        f"{label}Done: {result.size[0]} × {result.size[1]} saved in {time.monotonic() - t1:.1f}s.",
        flush=True,
    )


def _load_jobs(args, parser: argparse.ArgumentParser) -> list[dict[str, str]]:
    if args.batch_manifest:
        raw = json.loads(Path(args.batch_manifest).read_text(encoding="utf-8"))
        if not isinstance(raw, list) or not raw:
            parser.error("--batch-manifest must contain a non-empty JSON list.")
        jobs = []
        for idx, item in enumerate(raw):
            if not isinstance(item, dict) or not item.get("input") or not item.get("output"):
                parser.error(f"Batch manifest entry #{idx} requires 'input' and 'output'.")
            jobs.append({
                "input": str(item["input"]),
                "output": str(item["output"]),
                "name": str(item.get("name") or Path(item["input"]).name),
            })
        return jobs
    if not args.input or not args.output:
        parser.error("--input and --output (or --batch-manifest) are required unless --probe is set.")
    return [{"input": args.input, "output": args.output, "name": Path(args.input).name}]


def _run_job(torch, ring, upscale, tile_batch_size=1):
    """Retry only this image and keep the smaller batch for subsequent images."""
    try:
        upscale(tile_batch_size)
        return tile_batch_size
    except torch.cuda.OutOfMemoryError:
        if ring is None or (not ring.num_resident_blocks and tile_batch_size == 1):
            raise
    # Leave the exception handler before releasing memory. The traceback
    # holds tensors from the failed forward until it goes out of scope.
    print("VRAM exhausted. Retrying this image with one tile and two streaming slots.", flush=True)
    ring.release_gpu()
    ring.ensure_gpu_ready(cache_vram_gb=0.0)
    upscale(1)
    return 1


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Kandinsky ImageSR 2.0 standalone runner")
    parser.add_argument("--addon-root", required=True)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--input")
    parser.add_argument("--output")
    parser.add_argument("--batch-manifest", help="JSON file listing {input, output, name?} items to upscale in one load")
    parser.add_argument("--upscale", type=int, choices=(2, 4), default=4)
    parser.add_argument("--creativity", type=int, default=4)
    parser.add_argument("--overlap", type=float, default=0.25)
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp16"), default="auto")
    parser.add_argument(
        "--memory-mode",
        choices=("auto", "strata", "strata_pure", "sequential", "model", "gpu"),
        default="auto",
    )
    args = parser.parse_args(argv)

    addon_root = Path(args.addon_root)
    if args.probe:
        _probe(addon_root)
        return

    jobs = _load_jobs(args, parser)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    _add_source(addon_root)

    import torch
    from kandinsky_image_sr import KandinskyImageSRPipeline
    from kandinsky_image_sr.tiling import tile_positions

    model_dir = addon_root / "models"
    dtype = _resolve_dtype(torch, args.dtype)
    mem_mode = _resolve_memory_mode(torch, args.memory_mode)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading Kandinsky ImageSR 2.0 ({dtype}, memory={mem_mode}, device={device})…", flush=True)

    t0 = time.monotonic()
    try:
        pipe = KandinskyImageSRPipeline.from_pretrained(
            str(model_dir),
            dtype=dtype,
            local_files_only=True,
        )
    except TypeError:
        pipe = KandinskyImageSRPipeline.from_pretrained(
            str(model_dir),
            torch_dtype=dtype,
            local_files_only=True,
        )
    headroom, tile_batch_size = 3.0, 1
    if device == "cuda" and mem_mode != "gpu":
        free_gib = 0
        if (args.memory_mode == "auto" and dtype in (torch.float16, torch.bfloat16)
                and callable(getattr(pipe.vae, "enable_slicing", None))):
            free_gib = torch.cuda.mem_get_info(0)[0] / (1024 ** 3)
        headroom, tile_batch_size = _batch_plan(
            jobs, args.upscale, int(getattr(pipe.config, "tile_size", 1024)), free_gib)
    active_mem = _configure_memory(pipe, torch, mem_mode, device, dtype,
                                   automatic=args.memory_mode == "auto", headroom_gib=headroom)
    print(f"Pipeline ready in {time.monotonic() - t0:.1f}s (offload={active_mem}).", flush=True)

    orig_infer = getattr(pipe, "_infer_tiles", None)
    t_batch = time.monotonic()
    total = len(jobs)
    ring = getattr(pipe, "_strata_ring", None)
    if ring is None:
        tile_batch_size = 1
    elif tile_batch_size > 1:
        pipe.vae.enable_slicing()
    try:
        for idx, job in enumerate(jobs, 1):
            label = f"[{idx}/{total}] {job['name']}: " if total > 1 else ""
            with torch.inference_mode():
                tile_batch_size = _run_job(torch, ring, lambda count: _upscale_one(
                    pipe, orig_infer, tile_positions, job["input"], job["output"], args,
                    label=label, tile_batch_size=count), tile_batch_size)

        wall_s = time.monotonic() - t_batch
        if ring is not None:
            stats = ring.get_stats(wall_s)
            print(
                f"StrataRing stats: {stats['resident_blocks']}/{stats['num_layers']} resident, "
                f"ring VRAM {stats['ring_vram_mb']} MB.",
                flush=True,
            )
        if total > 1:
            print(
                f"Batch complete: {total} image(s) upscaled in {wall_s:.1f}s.",
                flush=True,
            )
    finally:
        if ring is not None:
            ring.release_gpu()


if __name__ == "__main__":
    main()
