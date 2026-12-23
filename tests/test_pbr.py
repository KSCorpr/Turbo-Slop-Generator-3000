"""Tests for the V-Ray for 3ds Max PBR Material Map Generator (Metallic / Roughness + DirectX Normals)."""
from __future__ import annotations

import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import numpy as np
from PIL import Image

from atelier import addons, inventory, model_catalog, pbr as pbr_artifacts, settings
from atelier.engine import pbr as pbr_engine
from atelier.ui import pbr_tab
from scripts import maintenance


def _synthetic_tileable_texture(size: int = 128) -> Image.Image:
    """Periodic brick/wave texture with both macro relief and fine grain."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    u = 2.0 * np.pi * x / size
    v = 2.0 * np.pi * y / size
    base = 0.5 + 0.25 * np.sin(2 * u) * np.cos(2 * v) + 0.12 * np.sin(7 * u + 5 * v)
    r = np.clip(base * 0.95 + 0.08 * np.cos(3 * u), 0.0, 1.0)
    g = np.clip(base * 0.72 + 0.05 * np.sin(4 * v), 0.0, 1.0)
    b = np.clip(base * 0.58, 0.0, 1.0)
    arr = np.rint(np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _raised_dome_image(size: int = 128) -> tuple[Image.Image, np.ndarray]:
    """Smooth raised bump dome in center (bright peak, dark outer rim) + OpenGL normal ground truth."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = (size - 1) * 0.5
    dx = (x - cx) / (size * 0.30)
    dy = (y - cy) / (size * 0.30)
    r2 = dx * dx + dy * dy
    h = np.exp(-1.5 * r2).astype(np.float32)
    rgb = np.repeat(np.rint(h * 220.0 + 20.0).astype(np.uint8)[..., None], 3, axis=-1)

    # Analytical OpenGL normal (+X right, +Y up, +Z out) for the raised dome:
    # Right side (x > cx) faces +X (red); top side (y < cy) faces +Y (green in OpenGL, dark green in DirectX).
    gx, gy = pbr_engine._scharr_gradients(h, seamless=False)
    nx = -gx * 8.0
    ny = gy * 8.0
    nz = np.ones_like(nx)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    opengl_norm_rgb = np.clip(np.stack([nx * inv, ny * inv, nz * inv], axis=-1) * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)
    return Image.fromarray(rgb, mode="RGB"), opengl_norm_rgb


class PbrMathAndEngineTests(unittest.TestCase):
    def test_analytical_generates_exact_eight_vray_pbr_maps(self):
        tex = _synthetic_tileable_texture(128)
        maps = pbr_engine.compute_pbr_maps(tex, seamless=True)
        self.assertEqual(
            set(maps.keys()),
            {"basecolor", "roughness", "metalness", "normal", "bump", "displacement", "reflection", "specular"},
        )
        for key, img in maps.items():
            self.assertEqual(img.size, (128, 128), key)
        for rgb_key in ("basecolor", "normal", "specular"):
            self.assertEqual(maps[rgb_key].mode, "RGB", rgb_key)
        for gray_key in ("roughness", "metalness", "bump", "displacement", "reflection"):
            self.assertEqual(maps[gray_key].mode, "L", gray_key)
        # Tangent-space normal map Z channel must point outward (> 127)
        norm_arr = np.asarray(maps["normal"], dtype=np.float32)
        self.assertGreater(float(norm_arr[..., 2].mean()), 180.0)
        # Default balanced preset is dielectric -> pure black metalness
        self.assertEqual(int(np.asarray(maps["metalness"]).max()), 0)

    def test_directx_normal_convention_red_right_green_down_for_raised_bump_analytical_and_ai(self):
        # V-Ray for 3ds Max uses DirectX normals (-Y):
        # On a raised bump, Right slope -> R > 128, Left slope -> R < 128,
        # Bottom slope -> G > 128 (green DOWN), Top slope -> G < 128.
        dome_img, opengl_norm = _raised_dome_image(128)
        ana_norm = np.asarray(pbr_engine.compute_pbr_maps(dome_img)["normal"], dtype=np.float32)

        ai_maps = {
            "albedo": np.asarray(dome_img, dtype=np.float32) / 255.0,
            "roughness": np.full((128, 128), 0.5, dtype=np.float32),
            "metallic": np.zeros((128, 128), dtype=np.float32),
            "normals": opengl_norm,
        }
        ai_norm = np.asarray(pbr_engine.compute_pbr_maps(dome_img, ai_maps=ai_maps)["normal"], dtype=np.float32)

        for label, norm in (("analytical", ana_norm), ("ai", ai_norm)):
            right_r = float(norm[60:68, 76:92, 0].mean())
            left_r = float(norm[60:68, 36:52, 0].mean())
            bottom_g = float(norm[76:92, 60:68, 1].mean())
            top_g = float(norm[36:52, 60:68, 1].mean())
            self.assertGreater(right_r, 140.0, label)
            self.assertLess(left_r, 115.0, label)
            self.assertGreater(bottom_g, 140.0, label)
            self.assertLess(top_g, 115.0, label)

    def test_opengl_and_directx_flip_only_green_channel_and_directx_is_default(self):
        tex = _synthetic_tileable_texture(96)
        default_norm = np.asarray(pbr_engine.compute_pbr_maps(tex)["normal"], dtype=np.int16)
        gl = np.asarray(pbr_engine.compute_pbr_maps(tex, normal_format="opengl")["normal"], dtype=np.int16)
        dx = np.asarray(pbr_engine.compute_pbr_maps(tex, normal_format="directx")["normal"], dtype=np.int16)
        self.assertTrue(np.array_equal(default_norm, dx))
        self.assertTrue(np.array_equal(gl[..., 0], dx[..., 0]))
        self.assertTrue(np.array_equal(gl[..., 2], dx[..., 2]))
        # Green channel flips around 127.5 (gl_g + dx_g == 255 +/- 1 rounding)
        self.assertLessEqual(int(np.max(np.abs((gl[..., 1] + dx[..., 1]) - 255))), 1)
        self.assertGreater(float(np.abs(gl[..., 1] - dx[..., 1]).mean()), 5.0)

    def test_seamless_mode_keeps_periodic_texture_edges_continuous(self):
        tex = _synthetic_tileable_texture(128)
        maps = pbr_engine.compute_pbr_maps(tex, seamless=True)
        for key in ("bump", "displacement"):
            arr = np.asarray(maps[key], dtype=np.float32)
            seam_x = float(np.abs(arr[:, 0] - arr[:, -1]).mean())
            interior_x = float(np.abs(arr[:, 0] - arr[:, 1]).mean())
            seam_y = float(np.abs(arr[0, :] - arr[-1, :]).mean())
            interior_y = float(np.abs(arr[0, :] - arr[1, :]).mean())
            self.assertLess(abs(seam_x - interior_x), 2.0, key)
            self.assertLess(abs(seam_y - interior_y), 2.0, key)

    def test_frankot_chellappa_recovers_height_from_normals(self):
        size = 64
        y, x = np.mgrid[0:size, 0:size].astype(np.float32)
        u = 2.0 * np.pi * x / size
        v = 2.0 * np.pi * y / size
        z_true = 0.5 + 0.35 * np.sin(u) * np.sin(v)
        dx, dy = pbr_engine._scharr_gradients(z_true, seamless=True)
        nx = -dx * 4.0
        ny = dy * 4.0
        nz = np.ones_like(nx)
        inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
        z_rec = pbr_engine.integrate_normals_to_height(nx * inv, ny * inv, nz * inv, seamless=True)
        corr = float(np.corrcoef(z_true.ravel(), z_rec.ravel())[0, 1])
        self.assertGreater(corr, 0.97)

    def test_rnm_blending_produces_unit_normals(self):
        tex = _synthetic_tileable_texture(64)
        base = np.asarray(pbr_engine.compute_pbr_maps(tex, normal_strength=1.5)["normal"], dtype=np.float32) / 255.0
        detail = np.asarray(pbr_engine.compute_pbr_maps(tex, normal_strength=2.5)["normal"], dtype=np.float32) / 255.0
        blended = pbr_engine.blend_normals_rnm(base, detail, detail_weight=0.6)
        vec = blended * 2.0 - 1.0
        lengths = np.sqrt(np.sum(vec * vec, axis=-1))
        self.assertTrue(np.allclose(lengths, 1.0, atol=0.03))

    def test_delight_reduces_low_frequency_lighting_gradient(self):
        size = 128
        x = np.linspace(0.35, 1.0, size, dtype=np.float32)[None, :]
        lit = np.repeat(np.repeat(x, size, axis=0)[..., None], 3, axis=-1) * 0.7
        delit = pbr_engine.delight_color(lit, strength=0.8, seamless=False)
        self.assertLess(float(delit[..., 0].std()), float(lit[..., 0].std()) * 0.75)

    def test_analytical_roughness_polarity_matches_vray_use_roughness_without_edge_halos(self):
        # Bright smooth surface on left vs dark matte textured surface on right, with a sharp boundary.
        h, w = 128, 128
        rng = np.random.default_rng(7)
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        arr[:, :64] = 220  # bright smooth surface
        arr[:, 64:] = np.clip(45 + rng.integers(-15, 16, (h, 64, 3)), 0, 255)  # dark rough matte surface
        img = Image.fromarray(arr, mode="RGB")

        maps = pbr_engine.compute_pbr_maps(img, roughness=0.65)
        r = np.asarray(maps["roughness"], dtype=np.float32) / 255.0
        # Roughness (VRayMtl Use roughness): dark rough surface MUST be brighter than bright smooth surface
        self.assertGreater(float(r[:, 72:].mean()), float(r[:, :56].mean()) + 0.15)
        self.assertGreater(float(r[:, 72:].mean()), 0.70)

    def test_analytical_displacement_has_zero_edge_overshoot_halo_at_high_resolution(self):
        # Sharp high-contrast recess at 512x512 (where large-sigma downsampled blurs previously bled halos).
        size = 512
        arr = np.full((size, size, 3), 175, dtype=np.uint8)
        arr[128:384, 128:384] = 35
        img = Image.fromarray(arr, mode="RGB")

        disp = np.asarray(pbr_engine.compute_pbr_maps(img, seamless=False)["displacement"], dtype=np.float32) / 255.0
        wall_far = float(disp[16:48, 160:352].mean())
        wall_near_max = float(disp[116:128, 160:352].max())
        recess_center = float(disp[192:320, 192:320].mean())
        recess_near_min = float(disp[128:140, 160:352].min())
        # Strictly monotonic: no white overshoot rim on the bright side, no dark undershoot rim inside
        self.assertLess(wall_near_max - wall_far, 0.015)
        self.assertLess(recess_center - recess_near_min, 0.015)
        self.assertLess(recess_center, wall_far - 0.50)

    def test_bump_is_distinct_mid_grey_micro_relief_from_displacement(self):
        # Textured surface with both macro panels and fine surface grain
        size = 192
        rng = np.random.default_rng(42)
        arr = np.full((size, size, 3), 165, dtype=np.float32)
        arr[48:144, 48:144] = 90.0
        grain = rng.normal(0.0, 14.0, (size, size, 1)).astype(np.float32)
        arr = np.clip(arr + grain, 0.0, 255.0).astype(np.uint8)
        img = Image.fromarray(arr, mode="RGB")

        maps = pbr_engine.compute_pbr_maps(img, seamless=False)
        bump = np.asarray(maps["bump"], dtype=np.float32) / 255.0
        disp = np.asarray(maps["displacement"], dtype=np.float32) / 255.0
        # Bump is centered near mid-grey and distinct from macro displacement
        self.assertGreater(float(bump.mean()), 0.35)
        self.assertLess(float(bump.mean()), 0.65)
        self.assertGreater(float(np.abs(bump - disp).mean()), 0.08)
        # Bump carries stronger fine micro-grain variance inside a uniform panel than smooth displacement
        bump_grain_std = float(bump[8:40, 8:184].std())
        disp_grain_std = float(disp[8:40, 8:184].std())
        self.assertGreater(bump_grain_std, disp_grain_std * 1.4)

    def test_screened_poisson_and_ai_displacement_have_no_border_or_perspective_halos(self):
        size = 128
        y, x = np.mgrid[0:size, 0:size].astype(np.float32)
        u = 2.0 * np.pi * x / size
        v = 2.0 * np.pi * y / size
        z_tiles = 0.20 * np.sin(8 * u) * np.sin(8 * v)
        z_ramp = 0.80 * (y / size)
        dx, dy = pbr_engine._scharr_gradients(z_tiles + z_ramp, seamless=False)
        nx, ny, nz = -dx * 4.0, dy * 4.0, np.ones_like(dx)
        inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
        z_rec = pbr_engine.integrate_normals_to_height(
            nx * inv, ny * inv, nz * inv, seamless=False, low_freq_damping=1.0, max_slope=1.0
        )
        self.assertGreater(float(np.corrcoef(z_tiles.ravel(), z_rec.ravel())[0, 1]), 0.95)
        self.assertLess(abs(float(np.corrcoef(z_ramp.ravel(), z_rec.ravel())[0, 1])), 0.15)

        # Mild lens/dome normal curvature (nx/ny tilting smoothly toward image edges) must NOT
        # create a dark/bright outer border frame around the displacement map.
        cx = cy = (size - 1) * 0.5
        lens_nx = 0.25 * (x - cx) / cx
        lens_ny = -0.25 * (y - cy) / cy
        lens_nz = np.sqrt(np.maximum(1.0 - lens_nx * lens_nx - lens_ny * lens_ny, 0.25)).astype(np.float32)
        z_lens = pbr_engine.integrate_normals_to_height(
            lens_nx, lens_ny, lens_nz, seamless=False, low_freq_damping=0.65, max_slope=0.85
        )
        center_val = float(z_lens[40:88, 40:88].mean())
        border_val = float(np.concatenate([z_lens[:4, :].ravel(), z_lens[-4:, :].ravel(), z_lens[:, :4].ravel(), z_lens[:, -4:].ravel()]).mean())
        self.assertLess(abs(border_val - center_val), 0.10)

        arr = np.full((size, size, 3), 165, dtype=np.uint8)
        arr[28:92, 32:96] = 35
        arr[92:120, 32:96] = 185
        img = Image.fromarray(arr, mode="RGB")
        anx = np.zeros((size, size), dtype=np.float32)
        any_ = np.zeros((size, size), dtype=np.float32)
        anz = np.ones((size, size), dtype=np.float32)
        any_[18:28, 32:96] = -0.88
        anz[18:28, 32:96] = 0.47
        any_[92:120, 32:96] = 0.85
        anz[92:120, 32:96] = 0.52
        norm = np.stack([anx, any_, anz], axis=-1)
        norm /= np.sqrt(np.sum(norm * norm, axis=-1, keepdims=True) + 1e-8)
        ai_maps = {
            "albedo": arr.astype(np.float32) / 255.0,
            "roughness": np.full((size, size), 0.6, dtype=np.float32),
            "metallic": np.full((size, size), 0.04, dtype=np.float32),
            "normals": norm * 0.5 + 0.5,
        }
        ai_out = pbr_engine.compute_pbr_maps(img, seamless=False, ai_maps=ai_maps)
        ai_disp = np.asarray(ai_out["displacement"], dtype=np.float32) / 255.0
        self.assertLess(abs(float(ai_disp[2:10, 40:88].mean()) - float(ai_disp[40:80, 4:16].mean())), 0.08)
        self.assertLess(float(ai_disp[40:80, 44:84].mean()), float(ai_disp[40:80, 4:16].mean()) - 0.45)
        # AI diffusion floor noise (<0.08) is gated to pure black for dielectric surfaces
        self.assertEqual(int(np.asarray(ai_out["metalness"]).max()), 0)

    def test_metal_preset_is_metallic_and_more_reflective_than_stone(self):
        tex = _synthetic_tileable_texture(96)
        stone = pbr_artifacts.PRESETS["stone"]
        metal = pbr_artifacts.PRESETS["metal"]
        stone_maps = pbr_engine.compute_pbr_maps(
            tex,
            roughness=stone.roughness,
            roughness_contrast=stone.roughness_contrast,
            metalness=stone.metalness,
            reflection_strength=stone.reflection_strength,
        )
        metal_maps = pbr_engine.compute_pbr_maps(
            tex,
            roughness=metal.roughness,
            roughness_contrast=metal.roughness_contrast,
            metalness=metal.metalness,
            reflection_strength=metal.reflection_strength,
        )
        self.assertLess(
            float(np.asarray(metal_maps["roughness"]).mean()),
            float(np.asarray(stone_maps["roughness"]).mean()),
        )
        self.assertEqual(int(np.asarray(stone_maps["metalness"]).max()), 0)
        self.assertGreater(float(np.asarray(metal_maps["metalness"]).mean()), 180.0)
        self.assertGreater(
            float(np.asarray(metal_maps["reflection"]).mean()),
            float(np.asarray(stone_maps["reflection"]).mean()),
        )
        self.assertGreater(
            float(np.asarray(metal_maps["specular"]).mean()),
            float(np.asarray(stone_maps["specular"]).mean()),
        )

    def test_ai_hybrid_fusion_combines_ai_maps_with_native_resolution(self):
        tex = _synthetic_tileable_texture(128)
        ai_maps = {
            "albedo": np.full((64, 64, 3), [0.6, 0.4, 0.3], dtype=np.float32),
            "roughness": np.full((64, 64), 0.35, dtype=np.float32),
            "metallic": np.full((64, 64), 0.85, dtype=np.float32),
            "normals": np.full((64, 64, 3), [0.5, 0.5, 1.0], dtype=np.float32),
        }
        maps = pbr_engine.compute_pbr_maps(tex, ai_maps=ai_maps, detail_preserve=0.6)
        self.assertEqual(maps["basecolor"].size, (128, 128))
        self.assertEqual(maps["normal"].size, (128, 128))
        self.assertEqual(maps["bump"].size, (128, 128))
        self.assertEqual(maps["displacement"].size, (128, 128))
        self.assertGreater(float(np.asarray(maps["metalness"]).mean()), 190.0)
        self.assertGreater(float(np.asarray(maps["reflection"]).mean()), 120.0)
        self.assertGreater(float(np.asarray(maps["basecolor"], dtype=np.float32).std()), 2.0)

    def test_generate_pbr_writes_eight_vray_pngs_and_zip_pack(self):
        tex = _synthetic_tileable_texture(64)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "outputs"
            tmp_dir = Path(tmp) / "tmp"
            with patch.object(settings, "OUTPUT_DIR", out_dir), \
                 patch.object(settings, "TMP_DIR", tmp_dir), \
                 patch.object(settings, "ensure_dirs", lambda: (out_dir.mkdir(parents=True, exist_ok=True), tmp_dir.mkdir(parents=True, exist_ok=True))):
                res = pbr_engine.generate_pbr(tex, mode="analytical", name_prefix="brick wall", log=lambda _: None)
                self.assertEqual(res.size, (64, 64))
                self.assertEqual(res.mode, "analytical")
                self.assertTrue(res.zip_path.is_file())
                for key in pbr_engine.MAP_ORDER:
                    self.assertTrue(res.paths[key].is_file(), key)
                with zipfile.ZipFile(res.zip_path) as zf:
                    names = set(zf.namelist())
                    self.assertEqual(
                        names,
                        {
                            "brick_wall_basecolor.png",
                            "brick_wall_roughness.png",
                            "brick_wall_metalness.png",
                            "brick_wall_normal.png",
                            "brick_wall_bump.png",
                            "brick_wall_displacement.png",
                            "brick_wall_reflection.png",
                            "brick_wall_specular.png",
                        },
                    )

    def test_ai_mode_raises_helpful_error_when_not_installed(self):
        tex = _synthetic_tileable_texture(32)
        with patch.object(pbr_artifacts, "ready", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "Install / repair AI PBR"):
                pbr_engine.generate_pbr(tex, mode="ai", log=lambda _: None)

    def test_ai_runner_seamless_wrap_pad_and_fold_removes_border_artifacts_and_guarantees_tiling(self):
        from scripts.tools import run_pbr

        tex = _synthetic_tileable_texture(128)
        padded_img, pad_meta, eff_res = run_pbr.pad_image_for_ai(tex, seamless=True, processing_res=768)
        work_h, work_w, py, px = pad_meta
        self.assertEqual((work_h, work_w), (128, 128))
        self.assertEqual(padded_img.size, (work_w + 2 * px, work_h + 2 * py))
        self.assertGreaterEqual(eff_res, 768)

        # Simulate a Marigold prediction with:
        # 1) Severe VAE/Conv2d zero-padding artifact on the outer 4% left/top/bottom borders
        # 2) Slow non-periodic stochastic diffusion drift across the padded canvas
        ph, pw = work_h + 2 * py, work_w + 2 * px
        yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
        drift = 25.0 * np.sin(0.9 * np.pi * xx / pw) + 18.0 * np.cos(0.7 * np.pi * yy / ph)
        pred = 150.0 + drift
        pred[:, : max(2, px // 3)] = 10.0  # dark left-edge VAE artifact
        pred[: max(2, py // 3), :] = 10.0  # dark top-edge VAE artifact

        folded = run_pbr.unpad_ai_prediction(pred, pad_meta, seamless=True)
        self.assertEqual(folded.shape, (128, 128))
        # Outer VAE artifact must be 100% gone (min value stays near 125+, never drops to 10)
        self.assertGreater(float(folded.min()), 100.0)
        # Opposite edges must wrap continuously (seam jump matches interior 1-px step)
        seam_x = float(np.abs(folded[:, 0] - folded[:, -1]).mean())
        interior_x = float(np.abs(folded[:, 0] - folded[:, 1]).mean())
        seam_y = float(np.abs(folded[0, :] - folded[-1, :]).mean())
        interior_y = float(np.abs(folded[0, :] - folded[1, :]).mean())
        self.assertLess(abs(seam_x - interior_x), 1.5)
        self.assertLess(abs(seam_y - interior_y), 1.5)

        # Normal vectors remain unit-length and seamless after folding
        norm_pred = np.zeros((ph, pw, 3), dtype=np.float32)
        norm_pred[..., 0] = 0.2 * np.sin(0.8 * np.pi * xx / pw)
        norm_pred[..., 1] = 0.2 * np.cos(0.8 * np.pi * yy / ph)
        norm_pred[..., 2] = 0.95
        norm_pred[:, : max(2, px // 3)] = np.array([-0.9, 0.0, 0.43], dtype=np.float32)
        folded_n = run_pbr.unpad_ai_prediction(norm_pred, pad_meta, seamless=True, is_normal=True)
        lengths = np.sqrt(np.sum(folded_n * folded_n, axis=-1))
        self.assertTrue(np.allclose(lengths, 1.0, atol=1e-4))
        self.assertLess(float(np.abs(folded_n[:, 0] - folded_n[:, -1]).mean()), 0.02)

        # Non-seamless reflect-padding also strips Marigold's outer left-edge artifact
        padded_ns, meta_ns, _ = run_pbr.pad_image_for_ai(tex, seamless=False, processing_res=768)
        nh, nw, npy, npx = meta_ns
        pred_ns = np.full((nh + 2 * npy, nw + 2 * npx), 180.0, dtype=np.float32)
        pred_ns[:, : max(1, npx // 2)] = 15.0
        cropped_ns = run_pbr.unpad_ai_prediction(pred_ns, meta_ns, seamless=False)
        self.assertEqual(cropped_ns.shape, (128, 128))
        self.assertGreater(float(cropped_ns.min()), 175.0)

    def test_ai_seamless_flat_plaster_at_high_res_has_no_border_cliff_or_cloudy_blowup(self):
        # Smooth beige plaster texture at 1024x1024 with subtle grain + tiny Marigold normal wobble & tilt bias
        size = 1024
        rng = np.random.default_rng(12)
        plaster = np.full((size, size, 3), [220.0, 212.0, 195.0], dtype=np.float32)
        plaster += rng.normal(0.0, 2.5, (size, size, 1)).astype(np.float32)
        img = Image.fromarray(np.clip(plaster, 0, 255).astype(np.uint8), mode="RGB")

        # Periodic low-frequency Marigold flat-surface noise (0.025 std) + global 0.04 tilt bias
        small_nx = pbr_engine._gaussian_blur(rng.normal(0, 0.2, (128, 128)).astype(np.float32), 4.0, seamless=True)
        small_nx = small_nx / max(float(small_nx.std()), 1e-6) * 0.025 + 0.04
        small_ny = pbr_engine._gaussian_blur(rng.normal(0, 0.2, (128, 128)).astype(np.float32), 4.0, seamless=True)
        small_ny = small_ny / max(float(small_ny.std()), 1e-6) * 0.025 - 0.03
        small_nz = np.sqrt(np.maximum(1.0 - small_nx * small_nx - small_ny * small_ny, 0.25)).astype(np.float32)
        ai_normals = np.stack([small_nx, small_ny, small_nz], axis=-1) * 0.5 + 0.5
        ai_maps = {
            "albedo": np.full((128, 128, 3), [0.86, 0.83, 0.76], dtype=np.float32),
            "roughness": np.full((128, 128), 0.60, dtype=np.float32),
            "metallic": np.zeros((128, 128), dtype=np.float32),
            "normals": ai_normals.astype(np.float32),
        }

        maps = pbr_engine.compute_pbr_maps(img, seamless=True, ai_maps=ai_maps)
        disp = np.asarray(maps["displacement"], dtype=np.float32) / 255.0
        # Must NOT blow up into full black/white clouds on smooth plaster
        self.assertLess(float(disp.std()), 0.12)
        # Must NOT create dark/bright border cliffs on any edge
        interior = float(disp[64:-64, 64:-64].mean())
        for border in (disp[:, :16], disp[:, -16:], disp[:16, :], disp[-16:, :]):
            self.assertLess(abs(float(border.mean()) - interior), 0.03)

    def test_run_ai_decomposition_forwards_seamless_flag_to_runner(self):
        tex = _synthetic_tileable_texture(32)
        seen_cmds: list[list[str]] = []

        def _fake_run(cmd, log, env=None):
            seen_cmds.append(list(cmd))
            out_dir = Path(cmd[cmd.index("--output-dir") + 1])
            Image.new("RGB", (32, 32), (128, 128, 128)).save(out_dir / "albedo.png")
            Image.new("L", (32, 32), 128).save(out_dir / "roughness.png")
            Image.new("L", (32, 32), 0).save(out_dir / "metallic.png")
            Image.new("RGB", (32, 32), (128, 128, 255)).save(out_dir / "normals.png")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with patch.object(pbr_artifacts, "ready", return_value=True), \
                 patch.object(settings, "TMP_DIR", tmp_dir), \
                 patch.object(pbr_engine.JOB, "run", side_effect=_fake_run):
                pbr_engine._run_ai_decomposition(tex, seamless=True, log=lambda _: None)
                pbr_engine._run_ai_decomposition(tex, seamless=False, log=lambda _: None)

        self.assertIn("--seamless", seen_cmds[0])
        self.assertNotIn("--seamless", seen_cmds[1])


class PbrIntegrationTests(unittest.TestCase):
    def test_addon_catalog_inventory_and_maintenance_register_pbr(self):
        self.assertIn("pbr", addons.ADDON_NAMES)
        self.assertIn("pbr", maintenance._known_addon_dirs())
        pkg = model_catalog.get("addon:pbr")
        self.assertIsNotNone(pkg)
        self.assertEqual(pkg.category, "Toolkit")
        self.assertEqual([v for _, v in pkg.variants], ["tatami", "marigold"])
        inv_keys = {item.key for item in inventory.items()}
        self.assertIn("engine_pbr", inv_keys)
        self.assertIn("pbr_models", inv_keys)
        self.assertIn("pbr_tatami_models", inv_keys)
        expected_dirs = maintenance._expected_model_dirs()
        self.assertIn(settings.model_repo_dir(pbr_artifacts.TATAMI_REPO).name, expected_dirs)
        self.assertIn(settings.model_repo_dir(pbr_artifacts.TATAMI_BASE_REPO).name, expected_dirs)

    def test_comfy_tatami_native_dgl_script_catalog_and_end_to_end(self):
        from atelier import hardware, transfers
        from atelier.engine import sdcpp

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_dir = root / "models"
            out_dir = root / "outputs"
            tmp_dir = root / "tmp"
            bin_dir = root / "bin"
            for d in (models_dir, out_dir, tmp_dir, bin_dir):
                d.mkdir(parents=True, exist_ok=True)
            src = root / "brick_wall.png"
            _synthetic_tileable_texture(64).save(src)
            sd_cli = bin_dir / "sd-cli"
            sd_cli.touch()

            def _fake_download(repo_id, filename, revision=None, local_dir=None, **_):
                dest = Path(local_dir) / filename
                dest.parent.mkdir(parents=True, exist_ok=True)
                size = (
                    pbr_artifacts.TATAMI_BASE_SIZE
                    if repo_id == pbr_artifacts.TATAMI_BASE_REPO
                    else pbr_artifacts.TATAMI_FILES[filename]
                )
                with open(dest, "wb") as fh:
                    fh.truncate(size)
                return str(dest)

            with patch.object(settings, "MODELS_DIR", models_dir), \
                 patch.object(settings, "OUTPUT_DIR", out_dir), \
                 patch.object(settings, "TMP_DIR", tmp_dir), \
                 patch.object(settings, "BIN_DIR", bin_dir), \
                 patch.object(settings, "ensure_dirs", lambda: None), \
                 patch.object(transfers, "hf_hub_download", side_effect=_fake_download):
                self.assertFalse(pbr_artifacts.tatami_ready())
                model_catalog.install("addon:pbr", variant="tatami", log=lambda _: None)
                self.assertTrue(pbr_artifacts.tatami_ready())
                self.assertTrue(model_catalog.ready("addon:pbr", "tatami"))
                self.assertTrue(model_catalog.ready("addon:pbr"))

                # DGL script covers circular wrap vs direct pass + float32 height.npy export.
                script_wrap = pbr_engine.build_tatami_dgl_script(
                    model_path=pbr_artifacts.tatami_base_path(),
                    tatami_dir=pbr_artifacts.tatami_dir(),
                    input_path=src,
                    out_dir=tmp_dir,
                    wrap=64,
                )
                self.assertIn("wrap_axis(wrap_axis(pixels", script_wrap)
                self.assertIn("tensor::save(height_npy_path, height)", script_wrap)
                self.assertIn('params_backend = "cpu"', script_wrap)

                script_nowrap = pbr_engine.build_tatami_dgl_script(
                    model_path=pbr_artifacts.tatami_base_path(),
                    tatami_dir=pbr_artifacts.tatami_dir(),
                    input_path=src,
                    out_dir=tmp_dir,
                    wrap=0,
                )
                self.assertNotIn("wrap_axis(wrap_axis(pixels", script_nowrap)

                # Build number guard rejects builds older than PR #2656 (1274).
                help_txt = "--script --auto-fit on|off --max-vram --max-ram --disable-prefetch --segmented-compute"
                with patch.object(settings, "find_sd_cli", return_value=sd_cli), \
                     patch.object(sdcpp, "binary_help", return_value=help_txt), \
                     patch.object(sdcpp, "engine_build_number", return_value=1273):
                    with self.assertRaisesRegex(sdcpp.EngineError, "1274"):
                        pbr_engine.generate_pbr(src, mode="tatami", log=lambda _: None)

                # End-to-end execution with VRAM retry (--max-vram 6 + --disable-prefetch), float32 height.npy, and bonus AO.
                ampere = hardware.Gpu(0, "RTX 3060", 12, "ampere", True, "8.6")
                seen_cmds: list[list[str]] = []

                def _fake_sdcpp_run(cmd, log=None, gpu_index=None, all_gpus=False):
                    seen_cmds.append(list(cmd))
                    if len(seen_cmds) == 1:
                        raise sdcpp.VramError("CUDA out of memory")
                    script_p = Path(cmd[cmd.index("--script") + 1])
                    dgl_out = script_p.parent / "tatami_out"
                    Image.new("RGB", (64, 64), (160, 120, 90)).save(dgl_out / "basecolor.png")
                    Image.new("RGB", (64, 64), (140, 140, 140)).save(dgl_out / "roughness.png")
                    Image.new("RGB", (64, 64), (210, 210, 210)).save(dgl_out / "ao.png")
                    Image.new("RGB", (64, 64), (128, 128, 128)).save(dgl_out / "height.png")
                    Image.new("RGB", (64, 64), (128, 128, 255)).save(dgl_out / "normal.png")
                    h_arr = np.linspace(0.1, 0.9, 64 * 64, dtype=np.float32).reshape(64, 64)
                    np.save(dgl_out / "height.npy", h_arr)

                with patch.object(settings, "find_sd_cli", return_value=sd_cli), \
                     patch.object(sdcpp, "binary_help", return_value=help_txt), \
                     patch.object(sdcpp, "engine_build_number", return_value=1294), \
                     patch.object(hardware, "detect_gpus", return_value=(ampere,)), \
                     patch.object(sdcpp, "run", side_effect=_fake_sdcpp_run):
                    result = pbr_engine.generate_pbr(src, mode="tatami", seamless=True, log=lambda _: None)

                self.assertEqual(len(seen_cmds), 2)
                self.assertIn("--max-vram", seen_cmds[1])
                self.assertEqual(seen_cmds[1][seen_cmds[1].index("--max-vram") + 1], "6")
                self.assertIn("--disable-prefetch", seen_cmds[1])
                self.assertIn("ao", result.paths)
                with zipfile.ZipFile(result.zip_path) as zf:
                    names = set(zf.namelist())
                    self.assertIn("brick_wall_basecolor.png", names)
                    self.assertIn("brick_wall_displacement.png", names)
                    self.assertIn("brick_wall_ao.png", names)
                    self.assertEqual(len(names), 9)

    def test_pbr_tab_is_pragmatic_vray_ui_with_zero_accordions_and_no_confusing_toggles(self):
        with gr.Blocks() as demo:
            pbr_tab.build_pbr_tab()
        accordions = [b for b in demo.blocks.values() if isinstance(b, gr.Accordion)]
        self.assertEqual(accordions, [])
        by_id = {getattr(b, "elem_id", None): b for b in demo.blocks.values()}
        self.assertFalse(by_id["pbr-seamless"].value)
        for expected_id in (
            "pbr-mode",
            "pbr-install-tatami",
            "pbr-source",
            "pbr-preset",
            "pbr-seamless",
            "pbr-out-basecolor",
            "pbr-out-roughness",
            "pbr-out-metalness",
            "pbr-out-normal",
            "pbr-out-bump",
            "pbr-out-displacement",
            "pbr-out-reflection",
            "pbr-out-specular",
            "pbr-zip",
        ):
            self.assertIn(expected_id, by_id)
        # Confusing / double-negation toggles must stay removed
        for removed_id in (
            "pbr-invert-roughness",
            "pbr-invert-bump",
            "pbr-normal-format",
        ):
            self.assertNotIn(removed_id, by_id)

    def test_generate_pbr_stream_returns_eight_prefixed_vray_maps_and_zip(self):
        tex = _synthetic_tileable_texture(64)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "terracotta_roof.png"
            tex.save(src)
            out_dir = root / "outputs"
            tmp_dir = root / "tmp"
            with patch.object(settings, "OUTPUT_DIR", out_dir), \
                 patch.object(settings, "TMP_DIR", tmp_dir), \
                 patch.object(settings, "ensure_dirs", lambda: (out_dir.mkdir(parents=True, exist_ok=True), tmp_dir.mkdir(parents=True, exist_ok=True))):
                updates = list(
                    pbr_tab.generate_pbr_stream(
                        str(src),
                        "analytical",
                        0.45,
                        0.60,
                        1.8,
                        1.0,
                        0.65,
                        1.0,
                        0.0,
                        1.0,
                        False,
                    )
                )
            self.assertTrue(updates)
            final = updates[-1]
            status_text, bc_path, r_path, m_path, n_path, b_path, d_path, refl_path, spec_path, z_path, log_text = final
            self.assertEqual(status_text, "Completed.")
            self.assertIn("Done in", log_text)
            for suffix, path_str in (
                ("basecolor", bc_path),
                ("roughness", r_path),
                ("metalness", m_path),
                ("normal", n_path),
                ("bump", b_path),
                ("displacement", d_path),
                ("reflection", refl_path),
                ("specular", spec_path),
            ):
                p = Path(path_str)
                self.assertTrue(p.is_file(), suffix)
                self.assertEqual(p.name, f"terracotta_roof_{suffix}.png")
            zp = Path(z_path)
            self.assertTrue(zp.is_file())
            self.assertTrue(zp.name.startswith("terracotta_roof_pbr_"))
            with zipfile.ZipFile(zp) as zf:
                self.assertEqual(
                    set(zf.namelist()),
                    {
                        "terracotta_roof_basecolor.png",
                        "terracotta_roof_roughness.png",
                        "terracotta_roof_metalness.png",
                        "terracotta_roof_normal.png",
                        "terracotta_roof_bump.png",
                        "terracotta_roof_displacement.png",
                        "terracotta_roof_reflection.png",
                        "terracotta_roof_specular.png",
                    },
                )


if __name__ == "__main__":
    unittest.main()
