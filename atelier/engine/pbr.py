"""PBR map generator engine (Color, Normal, Bump, Roughness, Specular, Reflection, Metallic, AO).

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
    "color",
    "normal",
    "bump",
    "roughness",
    "specular",
    "reflection",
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


def extract_analytical_bump(
    rgb: np.ndarray,
    *,
    bump_contrast: float = 1.0,
    seamless: bool = False,
    invert_bump: bool = False,
) -> np.ndarray:
    """Halo-free multi-scale bump/height map using edge-preserving guided filtering.

    Avoids wide-Gaussian unsharp subtraction (which causes bright/dark halos next to
    high-contrast edges such as dark recesses or moldings) while cleanly enhancing
    meso and micro surface relief (grain, tiles, mortar, pores).
    """
    luma = _luminance(np.clip(rgb, 0.0, 1.0))
    # Soft highlight roll-off so specular glints do not create harsh bump spikes
    luma_soft = np.where(luma > 0.85, 0.85 + 0.5 * (luma - 0.85), luma).astype(np.float32)
    min_dim = min(rgb.shape[0], rgb.shape[1])

    meso_base = _guided_filter_gray(luma_soft, max(2.5, min_dim * 0.015), eps=0.015, seamless=seamless)
    fine_base = _guided_filter_gray(luma_soft, 1.8, eps=0.008, seamless=seamless)
    meso_detail = luma_soft - meso_base
    fine_detail = luma_soft - fine_base

    relief = luma_soft + 0.50 * meso_detail + 0.35 * fine_detail
    height = _robust_normalize(relief, 0.5, 99.5, min_span=0.18)
    if invert_bump:
        height = 1.0 - height
    return _apply_contrast(height, bump_contrast, pivot=0.5)


def integrate_normals_to_height(
    nx: np.ndarray,
    ny: np.ndarray,
    nz: np.ndarray,
    *,
    seamless: bool = False,
    low_freq_damping: float = 0.0,
    max_slope: float | None = None,
) -> np.ndarray:
    """Frankot-Chellappa FFT Poisson integration of a normal vector field into a Height/Bump map.

    Expects OpenGL-oriented screen-space normals (`+X` right, `+Y` up, `+Z` toward camera).
    Uses periodic FFT directly when `seamless=True`, or mirror-symmetric expansion when
    `seamless=False` to prevent wrap-around artifacts on non-tileable photos.

    When `low_freq_damping > 0`, applies screened-Poisson regularization
    (`wx^2 + wy^2 + w0^2`, whose Green's function is strictly positive and halo-free)
    to suppress giant macro 3D camera/perspective ramps (e.g. floor/ceiling planes in
    neural normals) so the full dynamic range goes to surface bump relief.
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
    if not seamless:
        # Mirror-pad to 2H x 2W with odd reflection on respective gradients (Neumann boundary)
        p_pad = np.block([[p, -p[:, ::-1]], [p[::-1, :], -p[::-1, ::-1]]])
        q_pad = np.block([[q, q[:, ::-1]], [-q[::-1, :], -q[::-1, ::-1]]])
    else:
        p_pad, q_pad = p, q

    ph, pw = p_pad.shape
    wx = 2.0 * np.pi * np.fft.fftfreq(pw).astype(np.float32)[None, :]
    wy = 2.0 * np.pi * np.fft.fftfreq(ph).astype(np.float32)[:, None]
    w0_sq = 0.0
    if low_freq_damping > 0.0:
        min_dim = max(16.0, float(min(h, w)))
        wavelength = max(8.0, min_dim * (0.18 / float(low_freq_damping)))
        w0 = 2.0 * np.pi / wavelength
        w0_sq = w0 * w0
    denom = wx ** 2 + wy ** 2 + w0_sq
    denom[0, 0] = 1.0

    P = np.fft.fft2(p_pad)
    Q = np.fft.fft2(q_pad)
    Z = (-1j * wx * P - 1j * wy * Q) / denom
    Z[0, 0] = 0.0
    z = np.fft.ifft2(Z).real.astype(np.float32)
    z = z[:h, :w]
    return _robust_normalize(z, 1.0, 99.0)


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


def compute_pbr_maps(
    image: Image.Image,
    *,
    delight_strength: float = 0.45,
    bump_contrast: float = 1.0,
    normal_strength: float = 1.8,
    detail_preserve: float = 0.60,
    roughness_bias: float = 0.55,
    roughness_contrast: float = 1.0,
    metallic_bias: float = 0.10,
    specular_strength: float = 1.0,
    reflection_strength: float = 1.0,
    seamless: bool = False,
    normal_format: str = "directx",
    invert_bump: bool = False,
    invert_roughness: bool = False,
    ai_maps: dict[str, np.ndarray] | None = None,
) -> dict[str, Image.Image]:
    """Generate the 6 calibrated PBR maps (3ds Max / V-Ray ready) from a single RGB texture.

    Returns PIL Images keyed by `color`, `normal`, `bump`, `roughness`,
    `specular`, and `reflection` (no AO map).
    """
    rgb_img = image.convert("RGB")
    w, h = rgb_img.size
    src = np.asarray(rgb_img, dtype=np.float32) / 255.0
    opengl = (normal_format or "directx").lower() == "opengl"

    analytical_bump_base = extract_analytical_bump(
        src,
        bump_contrast=1.0,
        seamless=seamless,
        invert_bump=invert_bump,
    )

    if ai_maps:
        # 1. Color (Diffuse / Albedo): Marigold IID de-lit Albedo + native high-frequency detail transfer
        ai_albedo = _resize_float(ai_maps["albedo"], (w, h))
        src_detail = _high_freq_detail(src, sigma=2.2, seamless=seamless)
        color = np.clip(ai_albedo + float(detail_preserve) * 0.75 * src_detail, 0.0, 1.0).astype(np.float32)
        if delight_strength < 0.99:
            delit_src = delight_color(src, strength=delight_strength, seamless=seamless)
            ai_weight = float(np.clip(0.35 + 0.65 * delight_strength, 0.0, 1.0))
            color = np.clip(ai_weight * color + (1.0 - ai_weight) * delit_src, 0.0, 1.0).astype(np.float32)

        # 2. Normals & Bump: Marigold Normals -> screened-Poisson Height + native halo-free relief
        ai_norm_rgb = _resize_float(ai_maps["normals"], (w, h))
        ai_vec = ai_norm_rgb * 2.0 - 1.0
        vlen = np.sqrt(np.sum(ai_vec * ai_vec, axis=-1, keepdims=True) + 1e-8)
        ai_vec = ai_vec / vlen
        # Marigold normals are OpenGL-oriented (+X right, +Y up, +Z toward viewer).
        # Attenuate near-perpendicular grazing 3D scene planes (floors/ceilings/jambs, nz < 0.65)
        # and apply gentle screened-Poisson damping so perspective ramps never turn into giant
        # white/black halos, while preserving 100% of genuine surface relief normals (nz >= 0.80).
        ai_nx, ai_ny, ai_nz = ai_vec[..., 0], ai_vec[..., 1], ai_vec[..., 2]
        grazing_w = np.clip((ai_nz - 0.55) / 0.25, 0.0, 1.0).astype(np.float32)
        grazing_w = grazing_w * grazing_w * (3.0 - 2.0 * grazing_w)
        eff_nx = ai_nx * grazing_w
        eff_ny = ai_ny * grazing_w
        macro_bump = integrate_normals_to_height(
            eff_nx,
            eff_ny,
            np.maximum(ai_nz, 0.55),
            seamless=seamless,
            low_freq_damping=0.65,
            max_slope=0.85,
        )
        if invert_bump:
            macro_bump = 1.0 - macro_bump
        normal_energy = float(np.sqrt(np.mean(eff_nx * eff_nx + eff_ny * eff_ny)))
        macro_conf = float(np.clip(normal_energy / 0.08, 0.0, 1.0))
        dp = float(np.clip(detail_preserve, 0.0, 1.0))
        w_macro = (1.0 - 0.65 * dp) * macro_conf
        w_ana = 1.0 - w_macro
        bump = _robust_normalize(w_macro * macro_bump + w_ana * analytical_bump_base, 0.5, 99.5, min_span=0.18)
        bump = _apply_contrast(bump, bump_contrast, pivot=0.5)

        # Scale AI normal slope by normal_strength / 1.8 (1.8 is neutral default)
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
        detail_norm = normals_from_height(
            analytical_bump_base, strength=normal_strength, seamless=seamless, opengl=opengl
        )
        normal = blend_normals_rnm(macro_norm, detail_norm, detail_weight=float(detail_preserve) * 0.65)

        # 3. Roughness & Metallic from Marigold IID
        ai_rough = _resize_float(ai_maps["roughness"], (w, h))
        ai_metal = _resize_float(ai_maps["metallic"], (w, h))
        micro_var = np.abs(_high_freq_detail(_luminance(src), sigma=1.6, seamless=seamless))
        micro_var_norm = _robust_normalize(micro_var, 5.0, 95.0)
        roughness = np.clip(
            ai_rough + (float(roughness_bias) - 0.55) * 0.6 + float(detail_preserve) * 0.12 * (micro_var_norm - 0.5),
            0.0,
            1.0,
        ).astype(np.float32)
        roughness = _apply_contrast(roughness, roughness_contrast, pivot=float(np.mean(roughness)))
        metallic = np.clip(ai_metal + (float(metallic_bias) - 0.10) * 0.5, 0.0, 1.0).astype(np.float32)
    else:
        # Pure analytical full-resolution path
        color = delight_color(src, strength=delight_strength, seamless=seamless)
        bump = _apply_contrast(analytical_bump_base, bump_contrast, pivot=0.5)
        normal = normals_from_height(bump, strength=normal_strength, seamless=seamless, opengl=opengl)

        # Halo-free analytical roughness:
        # 1. Fine-scale relative grain only (sigma=1.0), soft-clamped via tanh so
        #    macro step-edges never create bright white halos that invert flat surfaces.
        luma_srgb = _luminance(src)
        fine_detail = np.abs(luma_srgb - _gaussian_blur(luma_srgb, 1.0, seamless=seamless))
        rel_grain = fine_detail / (np.maximum(luma_srgb, 0.08) + 0.12)
        micro_grain = _gaussian_blur(np.tanh(rel_grain * 4.5).astype(np.float32), 1.2, seamless=seamless)
        # 2. Tonal + crevice roughness: dark/recessed/matte -> high roughness (bright);
        #    bright/smooth/raised -> lower roughness (dark).
        crevice_rough = 1.0 - bump
        tonal_rough = 1.0 - np.clip(luma_srgb, 0.0, 1.0)
        raw_rough = 0.45 * tonal_rough + 0.35 * crevice_rough + 0.20 * micro_grain
        centered = raw_rough - float(np.median(raw_rough))
        roughness = np.clip(float(roughness_bias) + centered * float(roughness_contrast), 0.04, 0.98).astype(np.float32)

        # Analytical metallic prior used internally to calibrate Reflection & Specular F0
        smoothness_est = 1.0 - roughness
        sat = np.max(color, axis=-1) - np.min(color, axis=-1)
        metal_score = np.clip(0.55 * smoothness_est + 0.30 * _luminance(color) + 0.15 * sat, 0.0, 1.0)
        mb = float(np.clip(metallic_bias, 0.0, 1.0))
        if mb <= 0.01:
            metallic = np.zeros((h, w), dtype=np.float32)
        else:
            metallic = np.clip((metal_score - (0.65 - 0.55 * mb)) * 2.2 * mb + 0.25 * mb * metal_score, 0.0, 1.0).astype(np.float32)

    roughness_out = (1.0 - roughness) if invert_roughness else roughness

    # 4. Reflection map (V-Ray VRayMtl Reflect slot: clean smoothness/metallic reflectance, no baked AO)
    smoothness = np.clip(1.0 - roughness, 0.0, 1.0)
    base_refl = (smoothness ** 1.35) * (0.65 + 0.35 * metallic) + 0.28 * metallic
    reflection = np.clip(base_refl * float(reflection_strength), 0.0, 1.0).astype(np.float32)

    # 5. Specular map (PBR F0 color map: dielectric achromatic F0 -> metallic tinted by Color, no baked AO)
    dielectric_f0 = 0.32 + 0.28 * smoothness
    dielectric_rgb = np.repeat(dielectric_f0[..., None], 3, axis=-1)
    specular = np.clip(
        ((1.0 - metallic[..., None]) * dielectric_rgb + metallic[..., None] * color) * float(specular_strength),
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
        "color": _to_rgb_img(color),
        "normal": _to_rgb_img(normal),
        "bump": _to_gray_img(bump),
        "roughness": _to_gray_img(roughness_out),
        "specular": _to_rgb_img(specular),
        "reflection": _to_gray_img(reflection),
    }


# --------------------------------------------------------------------------- #
#  Optional AI PBR runner dispatch (Marigold IID Appearance + Normals)
# --------------------------------------------------------------------------- #
def _run_ai_decomposition(
    image: Image.Image,
    *,
    steps: int = artifacts.DEFAULT_AI_STEPS,
    processing_res: int = artifacts.DEFAULT_AI_RESOLUTION,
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
    bump_contrast: float = 1.0,
    normal_strength: float = 1.8,
    detail_preserve: float = 0.60,
    roughness_bias: float = 0.55,
    roughness_contrast: float = 1.0,
    metallic_bias: float = 0.10,
    specular_strength: float = 1.0,
    reflection_strength: float = 1.0,
    seamless: bool = False,
    normal_format: str = "directx",
    invert_bump: bool = False,
    invert_roughness: bool = False,
    ai_steps: int = artifacts.DEFAULT_AI_STEPS,
    ai_resolution: int = artifacts.DEFAULT_AI_RESOLUTION,
    name_prefix: str = "texture",
    log: Callable[[str], None] = print,
) -> PbrResult:
    """Run PBR extraction (analytical or AI-hybrid), save 6 PNGs, and bundle a ZIP archive."""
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

    log(f"PBR Maps ({actual_mode}): {w} × {h} px · seamless={seamless} · normal={normal_format}…")
    if actual_mode == "ai":
        ai_maps = _run_ai_decomposition(
            pil_img,
            steps=ai_steps,
            processing_res=ai_resolution,
            log=log,
        )
        log("AI decomposition complete. Fusing with native-resolution micro-detail…")

    maps = compute_pbr_maps(
        pil_img,
        delight_strength=delight_strength,
        bump_contrast=bump_contrast,
        normal_strength=normal_strength,
        detail_preserve=detail_preserve,
        roughness_bias=roughness_bias,
        roughness_contrast=roughness_contrast,
        metallic_bias=metallic_bias,
        specular_strength=specular_strength,
        reflection_strength=reflection_strength,
        seamless=seamless,
        normal_format=normal_format,
        invert_bump=invert_bump,
        invert_roughness=invert_roughness,
        ai_maps=ai_maps,
    )

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = settings.OUTPUT_DIR / f"pbr-{safe_prefix}-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    saved: dict[str, Path] = {}
    for key in MAP_ORDER:
        file_suffix = "glossiness" if (key == "roughness" and invert_roughness) else key
        dest = out_dir / f"{safe_prefix}_{file_suffix}.png"
        maps[key].save(dest, format="PNG")
        saved[key] = dest

    zip_path = out_dir / f"{safe_prefix}_pbr_{stamp}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for key in MAP_ORDER:
            zf.write(saved[key], arcname=saved[key].name)

    elapsed = time.monotonic() - t0
    log(f"Done in {elapsed:.1f}s — saved {len(MAP_ORDER)} PBR maps + ZIP pack to {out_dir}.")
    return PbrResult(output_dir=out_dir, zip_path=zip_path, paths=saved, mode=actual_mode, size=(w, h))
