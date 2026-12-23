"""Optional native sd.cpp quantized CUDA attention (SageAttention & INT8 attention)."""
from __future__ import annotations

import json
from pathlib import Path

from . import hardware, settings


def _compute_cap(gpu):
    if gpu is None or gpu.is_apple:
        return None
    if gpu.compute_cap:
        try:
            major, minor = map(int, gpu.compute_cap.split('.'))
            return (major, minor)
        except (ValueError, TypeError):
            return False
    return None


def gpu_supported(gpu):
    if gpu is None or gpu.is_apple:
        return False
    cap = _compute_cap(gpu)
    if cap is not None:
        return bool(cap) and cap >= (8, 0)
    return gpu.arch in {'ampere', 'ada', 'hopper', 'blackwell'}


def int8_gpu_supported(gpu):
    """sd.cpp PR #2547 CUDA INT8 attention supports Turing (SM75, RTX 20xx) and newer."""
    if gpu is None or gpu.is_apple:
        return False
    cap = _compute_cap(gpu)
    if cap is not None:
        return bool(cap) and cap >= (7, 5)
    return gpu.arch in {'turing', 'ampere', 'ada', 'hopper', 'blackwell'}


def _is_non_cuda_manifest(cli) -> bool:
    # A CPU/Vulkan build can list the common CLI flag without CUDA kernels.
    candidates = {Path(cli).parent / 'engine-manifest.json'}
    if Path(cli).resolve().is_relative_to(settings.BIN_DIR.resolve()):
        candidates.add(settings.BIN_DIR / 'engine-manifest.json')
    for path in candidates:
        try:
            archive = json.loads(path.read_text(encoding='utf-8')).get('archive', '').lower()
        except (OSError, ValueError, AttributeError):
            continue
        if any(part in archive for part in ('vulkan', 'metal', 'opencl', 'rocm', '-cpu', '-avx')):
            return True
    return False


def sol_available(cli, gpu):
    from .engine import sdcpp
    return (gpu_supported(gpu) and cli is not None
            and '--attn-type' in sdcpp.supported_options(cli)
            and not _is_non_cuda_manifest(cli))


def spark_available(cli, gpu):
    """sd.cpp PR #2591 CUDA Spark-Attn (top-20% sparse video attention, SM80+)."""
    from .engine import sdcpp
    return (gpu_supported(gpu) and cli is not None
            and '--attn-type' in sdcpp.supported_options(cli)
            and 'spark' in sdcpp.binary_help(cli).lower()
            and not _is_non_cuda_manifest(cli))


def recommended_sage_version(gpu) -> str | None:
    """Return the highest CUDA SageAttention kernel supported by ``gpu`` (sd.cpp PR #2663)."""
    if not gpu_supported(gpu):
        return None
    cap = _compute_cap(gpu)
    if cap:
        if cap >= (12, 0):
            return 'sage3'
        if cap == (9, 0):
            return 'sage2'
        if cap >= (8, 9):
            return 'sage2++'
        return 'sage1'
    if gpu.arch == 'blackwell':
        return 'sage3'
    if gpu.arch == 'ada':
        return 'sage2++'
    if gpu.arch == 'hopper':
        return 'sage2'
    return 'sage1'


def availability(cli, gpu_index=None, *, all_gpus=False):
    """GPU/CLI eligibility, not a benchmark or proof of compiled CUDA kernels."""
    from .engine import sdcpp
    gpu = hardware.auto_profile(gpu_index).gpu
    if not gpu_supported(gpu):
        name = gpu.name if gpu else 'No NVIDIA GPU detected'
        return False, f'{name}: SageAttention needs NVIDIA compute capability 8.0+ (RTX 30 or newer).'
    if all_gpus and any(not gpu_supported(g) for g in hardware.detect_gpus()):
        return False, 'Mixed-GPU auto-fit: an incompatible visible GPU may run diffusion. Keeping standard attention.'
    if cli is None or '--sage-attn' not in sdcpp.supported_options(cli):
        return False, 'The installed engine does not expose --sage-attn. Run update.bat, then refresh support.'
    if _is_non_cuda_manifest(cli):
        return False, 'SageAttention requires a CUDA engine. Install the CUDA variant and refresh support.'
    ver = recommended_sage_version(gpu)
    ver_note = f' (auto kernel: {ver})' if ver else ''
    return True, (f'{gpu.name}: GPU and CLI support detected{ver_note}. Requires a CUDA build with SageAttention kernels. '
                  'Changes numerical results; compare quality and total generation time at a fixed seed.')


def int8_availability(cli, gpu_index=None, *, all_gpus=False):
    """GPU/CLI eligibility for sd.cpp PR #2547 CUDA INT8 attention (--attn-type diffusion=int8)."""
    from .engine import sdcpp
    gpu = hardware.auto_profile(gpu_index).gpu
    if not int8_gpu_supported(gpu):
        name = gpu.name if gpu else 'No NVIDIA GPU detected'
        return False, f'{name}: CUDA INT8 attention needs NVIDIA compute capability 7.5+ (RTX 20 / Turing or newer).'
    if all_gpus and any(not int8_gpu_supported(g) for g in hardware.detect_gpus()):
        return False, 'Mixed-GPU auto-fit: an incompatible visible GPU may run diffusion. Keeping standard attention.'
    if cli is None or '--attn-type' not in sdcpp.supported_options(cli):
        return False, 'The installed engine does not expose --attn-type (sd.cpp PR #2547+). Run update.bat, then refresh support.'
    if _is_non_cuda_manifest(cli):
        return False, 'CUDA INT8 attention requires a CUDA engine. Install the CUDA variant and refresh support.'
    return True, (f'{gpu.name}: GPU (SM75+) and CLI (--attn-type int8) support detected. '
                  'Requires a CUDA build with INT8 attention kernels; falls back to FlashAttention on unsupported layers. '
                  'Changes numerical results; compare quality and speed at a fixed seed.')


def requested(cli, gpu_index=None, prefs=None, log=None, *, all_gpus=False):
    prefs = settings.load_prefs() if prefs is None else prefs
    if not prefs.get('sage_attention', False):
        return False
    supported, reason = availability(cli, gpu_index, all_gpus=all_gpus)
    if log:
        log('SageAttention: ' + ('enabled (--sage-attn).' if supported else 'inactive. ' + reason))
    return supported


def int8_requested(cli, gpu_index=None, prefs=None, log=None, *, all_gpus=False):
    prefs = settings.load_prefs() if prefs is None else prefs
    if not prefs.get('int8_attention', False):
        return False
    supported, reason = int8_availability(cli, gpu_index, all_gpus=all_gpus)
    if log:
        log('INT8 Attention: ' + ('enabled (--attn-type diffusion=int8).' if supported else 'inactive. ' + reason))
    return supported
