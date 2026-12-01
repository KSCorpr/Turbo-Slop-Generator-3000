"""Tests for the PBR Material Map Generator (analytical + AI-hybrid Marigold)."""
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


class PbrMathAndEngineTests(unittest.TestCase):
    def test_analytical_generates_exact_six_vray_maps_at_native_resolution(self):
        tex = _synthetic_tileable_texture(128)
        maps = pbr_engine.compute_pbr_maps(tex, seamless=True)
        self.assertEqual(set(maps.keys()), {"color", "normal", "bump", "roughness", "specular", "reflection"})
        self.assertNotIn("ao", maps)
        for key, img in maps.items():
            self.assertEqual(img.size, (128, 128), key)
        for rgb_key in ("color", "normal", "specular"):
            self.assertEqual(maps[rgb_key].mode, "RGB", rgb_key)
        for gray_key in ("bump", "roughness", "reflection"):
            self.assertEqual(maps[gray_key].mode, "L", gray_key)
        # Tangent-space normal map Z channel must point outward (> 127)
        norm_arr = np.asarray(maps["normal"], dtype=np.float32)
        self.assertGreater(float(norm_arr[..., 2].mean()), 180.0)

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
        bump = np.asarray(maps["bump"], dtype=np.float32)
        # Opposite borders on a periodic input should match closely
        self.assertLess(float(np.abs(bump[:, 0] - bump[:, -1]).mean()), 12.0)
        self.assertLess(float(np.abs(bump[0, :] - bump[-1, :]).mean()), 12.0)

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

    def test_analytical_roughness_polarity_matches_pbr_roughness_without_edge_halos(self):
        # Bright smooth surface on left vs dark matte textured surface on right, with a sharp boundary.
        h, w = 128, 128
        rng = np.random.default_rng(7)
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        arr[:, :64] = 220  # bright smooth surface
        arr[:, 64:] = np.clip(45 + rng.integers(-15, 16, (h, 64, 3)), 0, 255)  # dark rough matte surface
        img = Image.fromarray(arr, mode="RGB")

        rough_maps = pbr_engine.compute_pbr_maps(img, roughness_bias=0.65, invert_roughness=False)
        gloss_maps = pbr_engine.compute_pbr_maps(img, roughness_bias=0.65, invert_roughness=True)
        r = np.asarray(rough_maps["roughness"], dtype=np.float32) / 255.0
        g = np.asarray(gloss_maps["roughness"], dtype=np.float32) / 255.0

        # Roughness: dark rough surface MUST be brighter (higher roughness) than bright smooth surface
        self.assertGreater(float(r[:, 72:].mean()), float(r[:, :56].mean()) + 0.15)
        self.assertGreater(float(r[:, 72:].mean()), 0.70)
        # Glossiness (invert_roughness=True): exact complement, bright smooth > dark rough
        self.assertGreater(float(g[:, :56].mean()), float(g[:, 72:].mean()) + 0.15)
        self.assertLess(float(np.abs((r + g) - 1.0).max()), 0.02)

    def test_analytical_bump_has_no_edge_halo_around_dark_recess(self):
        # Uniform mid-bright wall with a sharp dark recessed doorway in the center.
        # Wide-Gaussian subtraction would create a huge white halo on the wall right next to the recess.
        size = 128
        arr = np.full((size, size, 3), 170, dtype=np.uint8)
        arr[32:96, 32:96] = 35
        img = Image.fromarray(arr, mode="RGB")

        bump = np.asarray(pbr_engine.compute_pbr_maps(img, seamless=False)["bump"], dtype=np.float32) / 255.0
        wall_near_recess = float(bump[22:30, 40:88].mean())
        wall_far = float(bump[4:12, 40:88].mean())
        recess_center = float(bump[48:80, 48:80].mean())
        # Wall right next to dark recess must NOT glow brighter than the rest of the uniform wall
        self.assertLess(abs(wall_near_recess - wall_far), 0.06)
        # Dark recess stays cleanly recessed below the surrounding wall
        self.assertLess(recess_center, wall_far - 0.50)

    def test_screened_poisson_and_ai_bump_suppress_perspective_ramps_without_halos(self):
        # 1. Screened-Poisson suppresses a giant linear perspective ramp while keeping surface tiles crisp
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

        # 2. AI-hybrid bump on an architectural doorway with grazing floor/soffit normals must stay halo-free
        arr = np.full((size, size, 3), 165, dtype=np.uint8)
        arr[28:92, 32:96] = 35  # dark door
        arr[92:120, 32:96] = 185  # bright floor threshold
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
            "metallic": np.full((size, size), 0.05, dtype=np.float32),
            "normals": norm * 0.5 + 0.5,
        }
        ai_bump = np.asarray(pbr_engine.compute_pbr_maps(img, seamless=False, ai_maps=ai_maps)["bump"], dtype=np.float32) / 255.0
        # Top edge must not glow white above wall baseline, and recessed door must stay dark
        self.assertLess(abs(float(ai_bump[2:10, 40:88].mean()) - float(ai_bump[40:80, 4:16].mean())), 0.08)
        self.assertLess(float(ai_bump[40:80, 44:84].mean()), float(ai_bump[40:80, 4:16].mean()) - 0.45)

    def test_metal_preset_is_more_reflective_and_less_rough_than_stone(self):
        tex = _synthetic_tileable_texture(96)
        stone = pbr_artifacts.PRESETS["stone"]
        metal = pbr_artifacts.PRESETS["metal"]
        stone_maps = pbr_engine.compute_pbr_maps(
            tex,
            roughness_bias=stone.roughness_bias,
            metallic_bias=stone.metallic_bias,
            specular_strength=stone.specular_strength,
            reflection_strength=stone.reflection_strength,
        )
        metal_maps = pbr_engine.compute_pbr_maps(
            tex,
            roughness_bias=metal.roughness_bias,
            metallic_bias=metal.metallic_bias,
            specular_strength=metal.specular_strength,
            reflection_strength=metal.reflection_strength,
        )
        self.assertLess(
            float(np.asarray(metal_maps["roughness"]).mean()),
            float(np.asarray(stone_maps["roughness"]).mean()),
        )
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
            "metallic": np.full((64, 64), 0.80, dtype=np.float32),
            "normals": np.full((64, 64, 3), [0.5, 0.5, 1.0], dtype=np.float32),
        }
        maps = pbr_engine.compute_pbr_maps(tex, ai_maps=ai_maps, detail_preserve=0.6)
        self.assertEqual(maps["color"].size, (128, 128))
        self.assertEqual(maps["normal"].size, (128, 128))
        self.assertGreater(float(np.asarray(maps["reflection"]).mean()), 120.0)
        # High-frequency detail must survive fusion (non-uniform output)
        self.assertGreater(float(np.asarray(maps["color"], dtype=np.float32).std()), 2.0)

    def test_generate_pbr_writes_six_pngs_and_zip_pack_without_ao(self):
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
                    self.assertEqual(len(names), 6)
                    for key in pbr_engine.MAP_ORDER:
                        self.assertIn(f"brick_wall_{key}.png", names)
                    self.assertNotIn("brick_wall_ao.png", names)

    def test_ai_mode_raises_helpful_error_when_not_installed(self):
        tex = _synthetic_tileable_texture(32)
        with patch.object(pbr_artifacts, "ready", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "Install / repair AI PBR"):
                pbr_engine.generate_pbr(tex, mode="ai", log=lambda _: None)


class PbrIntegrationTests(unittest.TestCase):
    def test_addon_catalog_inventory_and_maintenance_register_pbr(self):
        self.assertIn("pbr", addons.ADDON_NAMES)
        self.assertIn("pbr", maintenance._known_addon_dirs())
        pkg = model_catalog.get("addon:pbr")
        self.assertIsNotNone(pkg)
        self.assertEqual(pkg.category, "Toolkit")
        inv_keys = {item.key for item in inventory.items()}
        self.assertIn("engine_pbr", inv_keys)
        self.assertIn("pbr_models", inv_keys)

    def test_pbr_tab_builds_cleanly_with_zero_accordions_and_directx_default(self):
        with gr.Blocks() as demo:
            pbr_tab.build_pbr_tab()
        accordions = [b for b in demo.blocks.values() if isinstance(b, gr.Accordion)]
        self.assertEqual(accordions, [])
        by_id = {getattr(b, "elem_id", None): b for b in demo.blocks.values()}
        self.assertEqual(by_id["pbr-normal-format"].value, "directx")
        self.assertFalse(by_id["pbr-seamless"].value)
        for expected_id in (
            "pbr-mode",
            "pbr-source",
            "pbr-out-color",
            "pbr-out-normal",
            "pbr-out-bump",
            "pbr-out-roughness",
            "pbr-out-specular",
            "pbr-out-reflection",
            "pbr-zip",
        ):
            self.assertIn(expected_id, by_id)

    def test_generate_pbr_stream_returns_paths_with_original_filename_prefix_and_glossiness(self):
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
                        1.0,
                        1.8,
                        0.60,
                        0.55,
                        1.0,
                        0.10,
                        1.0,
                        1.0,
                        True,
                        "directx",
                        False,
                        True,
                    )
                )
            self.assertTrue(updates)
            final = updates[-1]
            status_text, c_path, n_path, b_path, r_path, s_path, refl_path, z_path, log_text = final
            self.assertEqual(status_text, "Completed.")
            self.assertIn("Done in", log_text)
            for suffix, path_str in (
                ("color", c_path),
                ("normal", n_path),
                ("bump", b_path),
                ("glossiness", r_path),
                ("specular", s_path),
                ("reflection", refl_path),
            ):
                p = Path(path_str)
                self.assertTrue(p.is_file(), suffix)
                self.assertEqual(p.name, f"terracotta_roof_{suffix}.png")
            zp = Path(z_path)
            self.assertTrue(zp.is_file())
            self.assertTrue(zp.name.startswith("terracotta_roof_pbr_"))
            with zipfile.ZipFile(zp) as zf:
                names = set(zf.namelist())
                self.assertEqual(len(names), 6)
                self.assertIn("terracotta_roof_color.png", names)
                self.assertIn("terracotta_roof_glossiness.png", names)
                self.assertNotIn("terracotta_roof_ao.png", names)


if __name__ == "__main__":
    unittest.main()
