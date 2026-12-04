"""PBR map generator engine for V-Ray for 3ds Max (Metallic / Roughness + Reflection / Specular).

Generates 8 calibrated maps ready for VRayMtl + VRayDisplacementMod:
- Base Color   (`basecolor`, sRGB)          -> VRayMtl Diffuse
- Roughness    (`roughness`, Linear)        -> VRayMtl RGlossiness (BRDF: Use roughness)
- Metalness    (`metalness`, Linear)        -> VRayMtl Metalness
- Normal       (`normal`, Linear, DirectX)  -> VRayNormalMap -> Bump (-Y green down)
- Bump         (`bump`, Linear)             -> VRayMtl Bump / VRayNormalMap Additional bump
- Displacement (`displacement`, Linear)     -> VRayDisplacementMod Texmap (halo-free macro height)
- Reflection   (`reflection`, Linear)       -> VRayMtl Reflect (classic / cavity attenuation)
- Specular     (`specular`, Linear, RGB)    -> F0 specular reflectance color

Supports:
- Fast full-resolution analytical generation (pure NumPy + PIL, 0 downloads, seamless-safe)
- Hybrid AI PBR decomposition via Marigold IID Appearance v1-1 + Marigold Normals v1-1
  fused with native-resolution micro-detail so 2K/4K textures stay razor-sharp.
"""
from __future__ import annotations

import math
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from .. import addons, pbr as artifacts, settings
from .local_jobs import LocalJob

JOB = LocalJob()

MAP_ORDER: tuple[str, ...] = (
    "basecolor",
    "roughness",
    "metalness",
    "normal",
    "bump",
    "displacement",
    "reflection",
    "specular",
)


@dataclass(frozen=True)
class PbrResult:
    output_dir: Path
    zip_path: Path
    paths: dict[str, Path]
    mode: str
    size: tuple[int, int]


def cancel() -> str:
    return JOB.cancel()


# --------------------------------------------------------------------------- #
#  Pure-NumPy image processing helpers (zero SciPy / OpenCV dependency)
# --------------------------------------------------------------------------- #
def _gaussian_kernel_1d(sigma: float) -> np.ndarray:
    sigma = max(float(sigma), 0.1)
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    return k


def _convolve_1d_axis(arr: np.ndarray, kernel: np.ndarray, axis: int, seamless: bool) -> np.ndarray:
    radius = len(kernel) // 2
    if radius == 0:
        return arr.copy()
    pad_mode = "wrap" if seamless else "reflect"
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (radius, radius)
    padded = np.pad(arr, pad_width, mode=pad_mode)
    out = np.zeros_like(arr, dtype=np.float32)
    if axis == 0:
        h = arr.shape[0]
        for idx, weight in enumerate(kernel):
            out += float(weight) * padded[idx : idx + h]
    else:
        w = arr.shape[1]
        for idx, weight in enumerate(kernel):
            out += float(weight) * padded[:, idx : idx + w]
    return out


def _gaussian_blur(arr: np.ndarray, sigma: float, *, seamless: bool = False) -> np.ndarray:
    """Fast 2D Gaussian blur for (H, W) or (H, W, C) float32 arrays.

    Uses exact periodic FFT convolution when ``seamless=True`` and ``sigma > 3.0``
    (zero edge seams, ~20x faster at 2K/4K), and multi-scale separable blur when
    ``seamless=False`` for large radii.
    """
    sigma = float(sigma)
    if sigma <= 0.15:
        return arr.astype(np.float32, copy=True)
    h, w = arr.shape[:2]
    if seamless and sigma > 3.0:
        fy = np.fft.fftfreq(h).astype(np.float32)[:, None]
        fx = np.fft.rfftfreq(w).astype(np.float32)[None, :]
        g = np.exp(-2.0 * (np.pi * sigma) ** 2 * (fx * fx + fy * fy)).astype(np.float32)
        if arr.ndim == 2:
            return np.fft.irfft2(np.fft.rfft2(arr.astype(np.float32, copy=False)) * g, s=(h, w)).astype(np.float32)
        return np.stack([
            np.fft.irfft2(np.fft.rfft2(arr[..., c].astype(np.float32, copy=False)) * g, s=(h, w)).astype(np.float32)
            for c in range(arr.shape[2])
        ], axis=-1)
    if sigma > 4.0 and min(h, w) > 32:
        factor = max(2, int(round(sigma / 2.5)))
        sh = max(8, h // factor)
        sw = max(8, w // factor)
        small = _resize_float(arr, (sw, sh))
        blurred = _gaussian_blur(small, sigma / factor, seamless=seamless)
        return _resize_float(blurred, (w, h))
    k = _gaussian_kernel_1d(sigma)
    tmp = _convolve_1d_axis(arr.astype(np.float32, copy=False), k, axis=1, seamless=seamless)
    return _convolve_1d_axis(tmp, k, axis=0, seamless=seamless)


def _resize_float(arr: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    """Bilinear resize of float32 (H, W) or (H, W, C) array to (width, height)."""
    w, h = size_wh
    if arr.shape[1] == w and arr.shape[0] == h:
        return arr.astype(np.float32, copy=False)
    if arr.ndim == 2:
        img = Image.fromarray(arr.astype(np.float32), mode="F")
        return np.asarray(img.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
    channels = [
        np.asarray(
            Image.fromarray(arr[..., c].astype(np.float32), mode="F").resize(
                (w, h), Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
        for c in range(arr.shape[2])
    ]
    return np.stack(channels, axis=-1)


def _scharr_gradients(height: np.ndarray, *, seamless: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Rotationally accurate 3x3 Scharr derivatives (dx, dy) with optional circular wrap."""
    pad_mode = "wrap" if seamless else "reflect"
    p = np.pad(height.astype(np.float32, copy=False), ((1, 1), (1, 1)), mode=pad_mode)
    dx = (
        3.0 * (p[:-2, 2:] - p[:-2, :-2])
        + 10.0 * (p[1:-1, 2:] - p[1:-1, :-2])
        + 3.0 * (p[2:, 2:] - p[2:, :-2])
    ) / 32.0
    dy = (
        3.0 * (p[2:, :-2] - p[:-2, :-2])
        + 10.0 * (p[2:, 1:-1] - p[:-2, 1:-1])
        + 3.0 * (p[2:, 2:] - p[:-2, 2:])
    ) / 32.0
    return dx, dy


def _robust_normalize(
    arr: np.ndarray,
    low_pct: float = 1.0,
    high_pct: float = 99.0,
    *,
    min_span: float = 0.0,
) -> np.ndarray:
    lo = float(np.percentile(arr, low_pct))
    hi = float(np.percentile(arr, high_pct))
    span = hi - lo
    if span < 1e-6:
        return np.full_like(arr, 0.5, dtype=np.float32)
    if min_span > 0.0 and span < min_span:
        mid = 0.5 * (lo + hi)
        return np.clip((arr - mid) / float(min_span) + 0.5, 0.0, 1.0).astype(np.float32)
    return np.clip((arr - lo) / span, 0.0, 1.0).astype(np.float32)


def _apply_contrast(arr: np.ndarray, contrast: float, pivot: float = 0.5) -> np.ndarray:
    return np.clip((arr - pivot) * float(contrast) + pivot, 0.0, 1.0).astype(np.float32)


def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(rgb, 0.0, 1.0).astype(np.float32)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(rgb, 0.0, 1.0).astype(np.float32)
    return np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * (rgb ** (1.0 / 2.4)) - 0.055).astype(np.float32)


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)


# --------------------------------------------------------------------------- #
#  Core PBR mathematical operators
# --------------------------------------------------------------------------- #
def delight_color(rgb: np.ndarray, strength: float = 0.45, *, seamless: bool = False) -> np.ndarray:
    """Remove low-frequency baked lighting & shadow gradients while preserving texture hue/detail."""
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength <= 1e-4:
        return np.clip(rgb, 0.0, 1.0).astype(np.float32)
    lin = _srgb_to_linear(rgb)
    luma = _luminance(lin)
    eps = 1e-3
    log_luma = np.log(luma + eps)
    min_dim = min(rgb.shape[0], rgb.shape[1])
    # Multi-scale illumination field (broad directional light + medium shadow gradients)
    sigma_large = max(6.0, min_dim * 0.09)
    sigma_mid = max(3.0, min_dim * 0.03)
    illum = 0.65 * _gaussian_blur(log_luma, sigma_large, seamless=seamless) + \
            0.35 * _gaussian_blur(log_luma, sigma_mid, seamless=seamless)
    mean_illum = float(np.mean(illum))
    correction = np.exp(strength * (mean_illum - illum))
    # Clamp gain so deep black crevices don't explode into noise
    correction = np.clip(correction, 0.45, 2.25).astype(np.float32)
    delit_lin = np.clip(lin * correction[..., None], 0.0, 1.0)
    return _linear_to_srgb(delit_lin)


def _guided_filter_gray(
    img: np.ndarray,
    sigma: float,
    eps: float = 0.015,
    *,
    seamless: bool = False,
) -> np.ndarray:
    """Fast O(N) edge-preserving self-guided filter (zero edge-overshoot halos)."""
    src = img.astype(np.float32, copy=False)
    mean_i = _gaussian_blur(src, sigma, seamless=seamless)
    mean_ii = _gaussian_blur(src * src, sigma, seamless=seamless)
    var_i = np.maximum(mean_ii - mean_i * mean_i, 0.0)
    a = var_i / (var_i + float(eps))
    b = mean_i - a * mean_i
    mean_a = _gaussian_blur(a, sigma, seamless=seamless)
    mean_b = _gaussian_blur(b, sigma, seamless=seamless)
    return (mean_a * src + mean_b).astype(np.float32)


def extract_analytical_displacement(
    rgb: np.ndarray,
    *,
    contrast: float = 1.0,
    seamless: bool = False,
) -> np.ndarray:
    """Strictly monotonic, halo-free macro/meso Displacement map for VRayDisplacementMod.

    Uses an exact (non-downsampled, sigma=1.6) edge-preserving guided denoise with ZERO
    unsharp-mask overshoot so sharp panel/brick/tile edges never develop white/dark halos.
    """
    luma = _luminance(np.clip(rgb, 0.0, 1.0))
    # Soft highlight roll-off so specular glints do not create harsh 3D spikes
    luma_soft = np.where(luma > 0.85, 0.85 + 0.5 * (luma - 0.85), luma).astype(np.float32)
    clean = _guided_filter_gray(luma_soft, 1.6, eps=0.004, seamless=seamless)
    disp = _robust_normalize(clean, 0.5, 99.5, min_span=0.18)
    return _apply_contrast(disp, contrast, pivot=0.5)


def extract_analytical_bump(
    rgb: np.ndarray,
    *,
    bump_contrast: float = 1.0,
    seamless: bool = False,
    invert_bump: bool = False,
) -> np.ndarray:
    """Crisp meso + fine surface Bump map centered on mid-grey (0.5) without edge halos.

    Uses exact (sigma <= 4.0) tight-eps self-guided filters so fine grain, pores, mortar
    grooves, and tile relief pop cleanly while sharp macro panel borders stay halo-free.
    """
    luma = _luminance(np.clip(rgb, 0.0, 1.0))
    luma_soft = np.where(luma > 0.85, 0.85 + 0.5 * (luma - 0.85), luma).astype(np.float32)

    fine_base = _guided_filter_gray(luma_soft, 1.5, eps=0.004, seamless=seamless)
    meso_base = _guided_filter_gray(luma_soft, 3.2, eps=0.008, seamless=seamless)
    detail = 0.55 * (luma_soft - fine_base) + 0.45 * (luma_soft - meso_base)
    scale = max(float(np.percentile(np.abs(detail), 99.0)), 0.04)
    micro = 0.5 + 0.45 * np.tanh((detail / scale) * 1.25)

    clean_disp = _robust_normalize(
        _guided_filter_gray(luma_soft, 1.6, eps=0.004, seamless=seamless),
        0.5,
        99.5,
        min_span=0.18,
    )
    bump = np.clip(0.72 * micro + 0.28 * clean_disp, 0.0, 1.0).astype(np.float32)
    if invert_bump:
        bump = 1.0 - bump
    return _apply_contrast(bump, bump_contrast, pivot=0.5)


def _detrend_gradients_linear(p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove global plane tilt (constant) and global parabolic lens/dome bowl (linear) from (p, q)."""
    h, w = p.shape
    x = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    y = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    inv_x2 = 1.0 / max(float(np.mean(x * x)), 1e-6)
    inv_y2 = 1.0 / max(float(np.mean(y * y)), 1e-6)

    def _fit(arr: np.ndarray) -> np.ndarray:
        c0 = float(np.mean(arr))
        cx = float(np.mean(arr * x[None, :])) * inv_x2
        cy = float(np.mean(arr * y[:, None])) * inv_y2
        return (arr - (c0 + cx * x[None, :] + cy * y[:, None])).astype(np.float32)

    return _fit(p), _fit(q)


def integrate_normals_to_height(
    nx: np.ndarray,
    ny: np.ndarray,
    nz: np.ndarray,
    *,
    seamless: bool = False,
    low_freq_damping: float = 0.0,
    max_slope: float | None = None,
) -> np.ndarray:
    """Frankot-Chellappa FFT Poisson integration of a normal vector field into a Height/Displacement map.

    Expects OpenGL-oriented screen-space normals (`+X` right, `+Y` up, `+Z` toward camera).
    Uses periodic FFT directly when `seamless=True`, or mirror-symmetric expansion when
    `seamless=False` to prevent wrap-around artifacts on non-tileable photos.

    When `low_freq_damping > 0`, removes global tilt/bowl curvature and uses cosine-tapered
    external padding with screened-Poisson regularization (`wx^2 + wy^2 + w0^2`) so neither
    perspective ramps nor outer-image border discontinuities create halos.
    """
    nz_floor = 0.25 if max_slope is not None else 0.12
    nz_safe = np.maximum(nz.astype(np.float32), nz_floor)
    # Surface height z(x, y): normal = normalize(-dz/dx, -dz/dy, 1) in image coords (+y down -> +ny up means dz/dy_img = +ny/nz)
    p = (-nx / nz_safe).astype(np.float32)
    q = (ny / nz_safe).astype(np.float32)
    if max_slope is not None and max_slope > 0.0:
        ms = float(max_slope)
        p = (ms * np.tanh(p / ms)).astype(np.float32)
        q = (ms * np.tanh(q / ms)).astype(np.float32)

    h, w = p.shape
    if not seamless and low_freq_damping > 0.0:
        # Remove global tilt/bowl and extend smoothly outside the canvas with a half-cosine taper
        # to zero so the screened-Poisson Green's function sees zero kink on the 4 image borders.
        p, q = _detrend_gradients_linear(p, q)
        pad = max(24, int(round(min(h, w) * 0.20)))
        taper = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, pad, dtype=np.float32)))

        def _taper_pad(arr: np.ndarray) -> np.ndarray:
            top = arr[:1, :] * taper[::-1, None]
            bot = arr[-1:, :] * taper[:, None]
            v = np.concatenate([top, arr, bot], axis=0)
            left = v[:, :1] * taper[None, ::-1]
            right = v[:, -1:] * taper[None, :]
            return np.concatenate([left, v, right], axis=1)

        p_pad, q_pad = _taper_pad(p), _taper_pad(q)
        y0, x0 = pad, pad
    elif not seamless:
        # Mirror-pad to 2H x 2W with odd reflection on respective gradients (Neumann boundary)
        p_pad = np.block([[p, -p[:, ::-1]], [p[::-1, :], -p[::-1, ::-1]]])
        q_pad = np.block([[q, q[:, ::-1]], [-q[::-1, :], -q[::-1, ::-1]]])
        y0, x0 = 0, 0
    else:
        if low_freq_damping > 0.0:
            p = (p - float(np.mean(p))).astype(np.float32)
            q = (q - float(np.mean(q))).astype(np.float32)
        p_pad, q_pad = p, q
        y0, x0 = 0, 0

    ph, pw = p_pad.shape
    wx = 2.0 * np.pi * np.fft.fftfreq(pw).astype(np.float32)[None, :]
    wy = 2.0 * np.pi * np.fft.fftfreq(ph).astype(np.float32)[:, None]
    w0_sq = 0.0
    min_span = 0.0
    if low_freq_damping > 0.0:
        min_dim = max(16.0, float(min(h, w)))
        wavelength = max(8.0, min_dim * (0.18 / float(low_freq_damping)))
        w0 = 2.0 * np.pi / wavelength
        w0_sq = w0 * w0
        # Integrated height z is in pixels and scales linearly with wavelength / (4*pi);
        # scaling min_span by that gain keeps flat-surface noise suppression identical from 128 px to 4K+.
        min_span = 0.45 * (wavelength / (4.0 * np.pi))
    denom = wx ** 2 + wy ** 2 + w0_sq
    denom[0, 0] = 1.0

    P = np.fft.fft2(p_pad)
    Q = np.fft.fft2(q_pad)
    Z = (-1j * wx * P - 1j * wy * Q) / denom
    Z[0, 0] = 0.0
    z = np.fft.ifft2(Z).real.astype(np.float32)
    z = z[y0 : y0 + h, x0 : x0 + w]
    return _robust_normalize(z, 1.0, 99.0, min_span=min_span)


def normals_from_height(
    height: np.ndarray,
    *,
    strength: float = 1.8,
    seamless: bool = False,
    opengl: bool = True,
) -> np.ndarray:
    """Multi-scale tangent-space normal map in [0, 1] RGB from a [0, 1] Height/Bump map."""
    h0 = height.astype(np.float32, copy=False)
    h1 = _gaussian_blur(h0, 1.4, seamless=seamless)
    h2 = _gaussian_blur(h0, 3.6, seamless=seamless)

    dx0, dy0 = _scharr_gradients(h0, seamless=seamless)
    dx1, dy1 = _scharr_gradients(h1, seamless=seamless)
    dx2, dy2 = _scharr_gradients(h2, seamless=seamless)

    dx = 0.55 * dx0 + 0.30 * dx1 + 0.15 * dx2
    dy = 0.55 * dy0 + 0.30 * dy1 + 0.15 * dy2

    scale = float(max(strength, 0.05)) * 4.0
    nx = -dx * scale
    # Image y increases downward: OpenGL (+Y up) has ny = +dy * scale; DirectX (-Y up) flips it.
    ny = (dy * scale) if opengl else (-dy * scale)
    nz = np.ones_like(nx, dtype=np.float32)

    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len
    return np.clip(np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1), 0.0, 1.0).astype(np.float32)


def blend_normals_rnm(
    base_rgb: np.ndarray,
    detail_rgb: np.ndarray,
    detail_weight: float = 0.5,
) -> np.ndarray:
    """Reoriented Normal Mapping (RNM) blending of macro base normal + fine detail normal ([0, 1] RGB)."""
    w = float(np.clip(detail_weight, 0.0, 1.0))
    if w <= 1e-4:
        return np.clip(base_rgb, 0.0, 1.0).astype(np.float32)

    t = base_rgb.astype(np.float32) * 2.0 - 1.0
    u = detail_rgb.astype(np.float32) * 2.0 - 1.0
    # Attenuate detail xy toward flat (0, 0, 1) before RNM
    u_xy = u[..., :2] * w
    u_z = np.sqrt(np.clip(1.0 - np.sum(u_xy * u_xy, axis=-1), 0.05, 1.0))
    u = np.concatenate([u_xy, u_z[..., None]], axis=-1)

    t = np.stack([t[..., 0], t[..., 1], np.maximum(t[..., 2], 0.05) + 1.0], axis=-1)
    u = np.stack([-u[..., 0], -u[..., 1], np.maximum(u[..., 2], 0.05)], axis=-1)
    dot = np.sum(t * u, axis=-1, keepdims=True)
    r = t * (dot / np.maximum(t[..., 2:3], 1e-5)) - u
    inv_len = 1.0 / np.sqrt(np.sum(r * r, axis=-1, keepdims=True) + 1e-8)
    r = r * inv_len
    return np.clip(r * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)


def ambient_occlusion_from_height(height: np.ndarray, *, seamless: bool = False) -> np.ndarray:
    """Multi-scale crevice Ambient Occlusion map in [0, 1] from Height/Bump."""
    h = height.astype(np.float32, copy=False)
    min_dim = min(h.shape[0], h.shape[1])
    cavity = np.zeros_like(h, dtype=np.float32)
    for sigma, weight in ((2.0, 0.35), (6.0, 0.35), (max(12.0, min_dim * 0.025), 0.30)):
        local_mean = _gaussian_blur(h, sigma, seamless=seamless)
        cavity += weight * np.maximum(0.0, local_mean - h)
    ao = 1.0 - np.clip(cavity * 3.2, 0.0, 0.85)
    return np.clip(ao, 0.0, 1.0).astype(np.float32)


def _high_freq_detail(arr: np.ndarray, sigma: float = 2.0, *, seamless: bool = False) -> np.ndarray:
    return arr - _gaussian_blur(arr, sigma, seamless=seamless)


def _micro_grain_map(src: np.ndarray, *, seamless: bool = False) -> np.ndarray:
    """Halo-free fine-scale relative surface grain in [0, 1]."""
    luma_srgb = _luminance(src)
    fine_detail = np.abs(luma_srgb - _gaussian_blur(luma_srgb, 1.0, seamless=seamless))
    rel_grain = fine_detail / (np.maximum(luma_srgb, 0.08) + 0.12)
    return _gaussian_blur(np.tanh(rel_grain * 4.5).astype(np.float32), 1.2, seamless=seamless)


def compute_pbr_maps(
    image: Image.Image,
    *,
    delight_strength: float = 0.45,
    height_contrast: float = 1.0,
    normal_strength: float = 1.8,
    detail_preserve: float = 0.60,
    roughness: float = 0.65,
    roughness_contrast: float = 1.0,
    metalness: float = 0.0,
    reflection_strength: float = 1.0,
    seamless: bool = False,
    normal_format: str = "directx",
    ai_maps: dict[str, np.ndarray] | None = None,
) -> dict[str, Image.Image]:
    """Generate the 8 calibrated V-Ray for 3ds Max PBR maps.

    Returns PIL Images keyed by `basecolor`, `roughness`, `metalness`, `normal`,
    `bump`, `displacement`, `reflection`, and `specular`:
    - `basecolor`    (RGB, sRGB)          -> VRayMtl Diffuse
    - `roughness`    (L, Linear)          -> VRayMtl RGlossiness (BRDF: Use roughness, white = matte)
    - `metalness`    (L, Linear)          -> VRayMtl Metalness (white = metal, black = non-metal)
    - `normal`       (RGB, Linear, DX -Y) -> VRayNormalMap -> Bump (Red = right, Green = down)
    - `bump`         (L, Linear)          -> VRayMtl Bump / VRayNormalMap Additional bump (mid-grey micro-relief)
    - `displacement` (L, Linear)          -> VRayDisplacementMod Texmap (halo-free macro elevation, white = raised)
    - `reflection`   (L, Linear)          -> VRayMtl Reflect (classic / cavity reflection)
    - `specular`     (RGB, Linear)        -> F0 specular reflectance color
    """
    rgb_img = image.convert("RGB")
    w, h = rgb_img.size
    src = np.asarray(rgb_img, dtype=np.float32) / 255.0
    opengl = (normal_format or "directx").lower() == "opengl"
    m_target = float(np.clip(metalness, 0.0, 1.0))

    analytical_disp_base = extract_analytical_displacement(
        src,
        contrast=1.0,
        seamless=seamless,
    )
    analytical_bump_base = extract_analytical_bump(
        src,
        bump_contrast=1.0,
        seamless=seamless,
        invert_bump=False,
    )
    micro_grain = _micro_grain_map(src, seamless=seamless)

    if ai_maps:
        # 1. Base Color (Diffuse / Albedo): Marigold IID de-lit Albedo + native high-frequency detail
        ai_albedo = _resize_float(ai_maps["albedo"], (w, h))
        src_detail = _high_freq_detail(src, sigma=2.2, seamless=seamless)
        basecolor = np.clip(ai_albedo + float(detail_preserve) * 0.75 * src_detail, 0.0, 1.0).astype(np.float32)
        if delight_strength < 0.99:
            delit_src = delight_color(src, strength=delight_strength, seamless=seamless)
            ai_weight = float(np.clip(0.35 + 0.65 * delight_strength, 0.0, 1.0))
            basecolor = np.clip(ai_weight * basecolor + (1.0 - ai_weight) * delit_src, 0.0, 1.0).astype(np.float32)

        # 2. Displacement, Bump & Normal: Marigold Normals -> detrended cosine-tapered Displacement + native Bump
        ai_norm_rgb = _resize_float(ai_maps["normals"], (w, h))
        ai_vec = ai_norm_rgb * 2.0 - 1.0
        vlen = np.sqrt(np.sum(ai_vec * ai_vec, axis=-1, keepdims=True) + 1e-8)
        ai_vec = ai_vec / vlen
        # Marigold normals are OpenGL-oriented (+X right, +Y up, +Z toward viewer).
        # Attenuate near-perpendicular grazing 3D scene planes (floors/ceilings/jambs, nz < 0.65)
        # and apply detrended cosine-tapered screened-Poisson integration so neither perspective
        # ramps nor outer-image borders turn into dark/bright halos.
        ai_nx, ai_ny, ai_nz = ai_vec[..., 0], ai_vec[..., 1], ai_vec[..., 2]
        grazing_w = np.clip((ai_nz - 0.55) / 0.25, 0.0, 1.0).astype(np.float32)
        grazing_w = grazing_w * grazing_w * (3.0 - 2.0 * grazing_w)
        eff_nx = ai_nx * grazing_w
        eff_ny = ai_ny * grazing_w
        macro_height = integrate_normals_to_height(
            eff_nx,
            eff_ny,
            np.maximum(ai_nz, 0.55),
            seamless=seamless,
            low_freq_damping=0.65,
            max_slope=0.85,
        )
        # Measure genuine local relief energy after removing any constant global normal tilt,
        # and gate sub-0.04 Marigold flat-surface diffusion noise so smooth plaster/concrete
        # textures never blow up into cloudy black/white displacement blobs.
        nx_ac = eff_nx - float(np.mean(eff_nx))
        ny_ac = eff_ny - float(np.mean(eff_ny))
        normal_energy = float(np.sqrt(np.mean(nx_ac * nx_ac + ny_ac * ny_ac)))
        macro_conf = float(np.clip((normal_energy - 0.04) / 0.12, 0.0, 1.0))
        dp = float(np.clip(detail_preserve, 0.0, 1.0))
        w_macro = (1.0 - 0.65 * dp) * macro_conf
        w_ana = 1.0 - w_macro
        displacement = np.clip(w_macro * macro_height + w_ana * analytical_disp_base, 0.0, 1.0).astype(np.float32)
        displacement = _apply_contrast(displacement, height_contrast, pivot=0.5)
        bump = _apply_contrast(analytical_bump_base, height_contrast, pivot=0.5)

        # DirectX (-Y, Green = Down) for V-Ray 3ds Max: flip Y from Marigold's OpenGL (+Y) output.
        slope_gain = float(max(normal_strength, 0.1)) / 1.8
        n_xy = ai_vec[..., :2] * slope_gain
        if not opengl:
            n_xy = np.stack([n_xy[..., 0], -n_xy[..., 1]], axis=-1)
        n_z = np.maximum(ai_vec[..., 2], 0.08)
        n_len = np.sqrt(n_xy[..., 0] ** 2 + n_xy[..., 1] ** 2 + n_z ** 2 + 1e-8)
        macro_norm = np.clip(
            np.stack([n_xy[..., 0] / n_len, n_xy[..., 1] / n_len, n_z / n_len], axis=-1) * 0.5 + 0.5,
            0.0,
            1.0,
        ).astype(np.float32)
        detail_surface = np.clip(0.55 * analytical_disp_base + 0.45 * analytical_bump_base, 0.0, 1.0)
        detail_norm = normals_from_height(
            detail_surface, strength=normal_strength, seamless=seamless, opengl=opengl
        )
        normal = blend_normals_rnm(macro_norm, detail_norm, detail_weight=dp * 0.65)

        # 3. Roughness & Metalness from Marigold IID
        ai_rough = _resize_float(ai_maps["roughness"], (w, h))
        ai_metal = _resize_float(ai_maps["metallic"], (w, h))
        grain_delta = micro_grain - float(np.median(micro_grain))
        roughness_map = np.clip(
            ai_rough + (float(roughness) - 0.65) * 0.75 + dp * 0.14 * grain_delta,
            0.04,
            0.98,
        ).astype(np.float32)
        roughness_map = _apply_contrast(roughness_map, roughness_contrast, pivot=float(np.mean(roughness_map)))

        # Gate tiny diffusion noise floor (<0.08) to pure 0.0 so dielectrics render cleanly in V-Ray.
        ai_metal_clean = np.clip((ai_metal - 0.08) / 0.92, 0.0, 1.0).astype(np.float32)
        if m_target <= 0.01:
            metalness_map = ai_metal_clean
        else:
            metalness_map = np.clip(ai_metal_clean + m_target * (1.0 - ai_metal_clean), 0.0, 1.0).astype(np.float32)
    else:
        # Pure analytical full-resolution path
        basecolor = delight_color(src, strength=delight_strength, seamless=seamless)
        displacement = _apply_contrast(analytical_disp_base, height_contrast, pivot=0.5)
        bump = _apply_contrast(analytical_bump_base, height_contrast, pivot=0.5)
        normal_surface = np.clip(0.65 * displacement + 0.35 * bump, 0.0, 1.0)
        normal = normals_from_height(normal_surface, strength=normal_strength, seamless=seamless, opengl=opengl)

        # Halo-free PBR Roughness (white = rough/matte, black = smooth/shiny)
        luma_srgb = _luminance(src)
        crevice_rough = 1.0 - displacement
        tonal_rough = 1.0 - np.clip(luma_srgb, 0.0, 1.0)
        raw_rough = 0.45 * tonal_rough + 0.35 * crevice_rough + 0.20 * micro_grain
        centered = raw_rough - float(np.median(raw_rough))
        roughness_map = np.clip(float(roughness) + centered * float(roughness_contrast), 0.04, 0.98).astype(np.float32)

        # Physically clean PBR Metalness (0 = pure dielectric black, 1 = bare metal white)
        if m_target <= 0.01:
            metalness_map = np.zeros((h, w), dtype=np.float32)
        elif m_target >= 0.99:
            metalness_map = np.clip(0.95 + 0.05 * (1.0 - roughness_map), 0.0, 1.0).astype(np.float32)
        else:
            score = 0.55 * (1.0 - roughness_map) + 0.45 * displacement
            threshold = 1.0 - m_target
            t = np.clip((score - (threshold - 0.12)) / 0.24, 0.0, 1.0).astype(np.float32)
            smooth_mask = t * t * (3.0 - 2.0 * t)
            metalness_map = np.clip(smooth_mask * min(1.0, m_target * 1.18), 0.0, 1.0).astype(np.float32)

    # 4. Reflection map (grayscale reflectance for classic V-Ray Reflect slot / cavity attenuation)
    smoothness = np.clip(1.0 - roughness_map, 0.0, 1.0)
    refl_gain = float(max(reflection_strength, 0.0))
    base_refl = (smoothness ** 1.35) * (0.65 + 0.35 * metalness_map) + 0.28 * metalness_map
    reflection = np.clip(base_refl * refl_gain, 0.0, 1.0).astype(np.float32)

    # 5. Specular map (F0 reflectance color: neutral dielectric F0 -> metallic tinted by Base Color)
    dielectric_f0 = 0.32 + 0.28 * smoothness
    dielectric_rgb = np.repeat(dielectric_f0[..., None], 3, axis=-1)
    specular = np.clip(
        ((1.0 - metalness_map[..., None]) * dielectric_rgb + metalness_map[..., None] * basecolor) * refl_gain,
        0.0,
        1.0,
    ).astype(np.float32)

    def _to_rgb_img(arr: np.ndarray) -> Image.Image:
        u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
        return Image.fromarray(u8, mode="RGB")

    def _to_gray_img(arr: np.ndarray) -> Image.Image:
        u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
        return Image.fromarray(u8, mode="L")

    return {
        "basecolor": _to_rgb_img(basecolor),
        "roughness": _to_gray_img(roughness_map),
        "metalness": _to_gray_img(metalness_map),
        "normal": _to_rgb_img(normal),
        "bump": _to_gray_img(bump),
        "displacement": _to_gray_img(displacement),
        "reflection": _to_gray_img(reflection),
        "specular": _to_rgb_img(specular),
    }


# --------------------------------------------------------------------------- #
#  Optional AI PBR runner dispatch (Marigold IID Appearance + Normals)
# --------------------------------------------------------------------------- #
def _run_ai_decomposition(
    image: Image.Image,
    *,
    steps: int = artifacts.DEFAULT_AI_STEPS,
    processing_res: int = artifacts.DEFAULT_AI_RESOLUTION,
    seamless: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, np.ndarray]:
    if not artifacts.ready():
        raise RuntimeError(
            "AI PBR (Marigold IID + Normals) is not installed yet. "
            "Click 'Install / repair AI PBR' or switch mode to Fast analytical."
        )
    py = addons.python("pbr")
    runner = settings.ROOT / "scripts" / "tools" / "run_pbr.py"
    with tempfile.TemporaryDirectory(prefix="pbr-ai-", dir=str(settings.TMP_DIR)) as tmp:
        stage = Path(tmp)
        src_path = stage / "input.png"
        out_dir = stage / "ai_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        image.convert("RGB").save(src_path)

        cmd = [
            str(py), "-u", str(runner),
            "--addon-root", str(artifacts.addon_root()),
            "--input", str(src_path),
            "--output-dir", str(out_dir),
            "--steps", str(max(1, int(steps))),
            "--processing-res", str(max(256, int(processing_res))),
        ]
        if seamless:
            cmd.append("--seamless")
        env = settings.child_env(settings.generation_gpu_index(settings.load_prefs()))
        with JOB.session():
            JOB.run(cmd, log, env=env)

        albedo = np.asarray(Image.open(out_dir / "albedo.png").convert("RGB"), dtype=np.float32) / 255.0
        roughness = np.asarray(Image.open(out_dir / "roughness.png").convert("L"), dtype=np.float32) / 255.0
        metallic = np.asarray(Image.open(out_dir / "metallic.png").convert("L"), dtype=np.float32) / 255.0
        normals = np.asarray(Image.open(out_dir / "normals.png").convert("RGB"), dtype=np.float32) / 255.0
        return {
            "albedo": albedo,
            "roughness": roughness,
            "metallic": metallic,
            "normals": normals,
        }


def generate_pbr(
    image: Image.Image | str | Path,
    *,
    mode: str = "analytical",
    delight_strength: float = 0.45,
    height_contrast: float = 1.0,
    normal_strength: float = 1.8,
    detail_preserve: float = 0.60,
    roughness: float = 0.65,
    roughness_contrast: float = 1.0,
    metalness: float = 0.0,
    reflection_strength: float = 1.0,
    seamless: bool = False,
    normal_format: str = "directx",
    ai_steps: int = artifacts.DEFAULT_AI_STEPS,
    ai_resolution: int = artifacts.DEFAULT_AI_RESOLUTION,
    name_prefix: str = "texture",
    log: Callable[[str], None] = print,
) -> PbrResult:
    """Run V-Ray PBR extraction, save 8 PNGs, and bundle a ZIP archive."""
    if image is None:
        raise ValueError("Load a source texture image first.")
    settings.ensure_dirs()
    if isinstance(image, (str, Path)):
        src_path = Path(image)
        if not name_prefix or name_prefix == "texture":
            name_prefix = src_path.stem or "texture"
        pil_img = Image.open(src_path).convert("RGB")
    else:
        orig_name = getattr(image, "filename", "") or ""
        if orig_name and (not name_prefix or name_prefix == "texture"):
            name_prefix = Path(orig_name).stem or "texture"
        pil_img = image.convert("RGB")

    safe_prefix = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in (name_prefix or "texture")).strip("_") or "texture"
    w, h = pil_img.size
    t0 = time.monotonic()
    ai_maps = None
    actual_mode = "ai" if str(mode).lower() == "ai" else "analytical"

    log(f"V-Ray PBR Maps ({actual_mode}): {w} × {h} px · seamless={seamless} · DirectX (-Y) normals…")
    if actual_mode == "ai":
        ai_maps = _run_ai_decomposition(
            pil_img,
            steps=ai_steps,
            processing_res=ai_resolution,
            seamless=seamless,
            log=log,
        )
        log("AI decomposition complete. Fusing with native-resolution micro-detail…")

    maps = compute_pbr_maps(
        pil_img,
        delight_strength=delight_strength,
        height_contrast=height_contrast,
        normal_strength=normal_strength,
        detail_preserve=detail_preserve,
        roughness=roughness,
        roughness_contrast=roughness_contrast,
        metalness=metalness,
        reflection_strength=reflection_strength,
        seamless=seamless,
        normal_format=normal_format,
        ai_maps=ai_maps,
    )

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = settings.OUTPUT_DIR / f"pbr-{safe_prefix}-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    saved: dict[str, Path] = {}
    for key in MAP_ORDER:
        dest = out_dir / f"{safe_prefix}_{key}.png"
        maps[key].save(dest, format="PNG")
        saved[key] = dest

    zip_path = out_dir / f"{safe_prefix}_pbr_{stamp}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for key in MAP_ORDER:
            zf.write(saved[key], arcname=saved[key].name)

    elapsed = time.monotonic() - t0
    log(f"Done in {elapsed:.1f}s — saved {len(MAP_ORDER)} V-Ray PBR maps + ZIP pack to {out_dir}.")
    return PbrResult(output_dir=out_dir, zip_path=zip_path, paths=saved, mode=actual_mode, size=(w, h))
