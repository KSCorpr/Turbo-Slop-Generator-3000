"""Tests for the 1950s Saul Bass Poster Studio tab (native image-editing models only)."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
from PIL import Image

from atelier import h3_image_fidelity, registry, settings
from atelier.engine import generate as gen_engine, saul_bass_poster as engine
from atelier.ui import saul_bass_poster_tab


class SaulBassPosterTests(unittest.TestCase):
    def test_only_native_full_image_editing_models_are_listed(self):
        models = engine.available_edit_models(settings.DEFAULT_PREFS)
        ids = [m.id for m in models]
        self.assertEqual(
            ids,
            [
                "qwen-image-2.1-turbo",
                "minimax-h3-image",
                "ideogram-4.6-dev",
                "flux2-klein-9b",
                "fibo2-edit-turbo",
                "fibo2-dev",
            ],
        )
        # Every listed model must be a native full-edit model
        for m in models:
            edit_kind = m.defaults.get("edit") or ("full" if m.family == "flux2" else "")
            self.assertEqual(edit_kind, "full", m.id)
        # Non-editing / optional-edit models must be excluded
        for excluded in ("moss-image-sft", "moss-image-kromoss", "moss-image-juggernaut-turbo", "krea2-turbo", "krea2-realism"):
            self.assertNotIn(excluded, ids)

    def test_each_editing_model_has_a_distinct_tailored_saul_bass_prompt_and_palettes(self):
        prompts_vermilion = {}
        for mid in engine.EDIT_MODEL_IDS:
            p_v, neg_v = engine.ideal_prompt(mid, "vermilion")
            p_g, _ = engine.ideal_prompt(mid, "golden_arm")
            p_c, _ = engine.ideal_prompt(mid, "cobalt_tangerine")
            self.assertIn("Saul Bass", p_v, mid)
            self.assertIn("1950s", p_v, mid)
            self.assertNotEqual(p_v, p_g, mid)
            self.assertNotEqual(p_v, p_c, mid)
            prompts_vermilion[mid] = p_v
            if engine.RECIPES[mid].supports_negative:
                self.assertTrue(neg_v.strip(), mid)
            else:
                self.assertEqual(neg_v, "", mid)
        # Every single model gets its own architecture-tailored prompt
        self.assertEqual(len(set(prompts_vermilion.values())), len(engine.EDIT_MODEL_IDS))

    def test_target_dimensions_preserve_vertical_poster_aspect_ratio_and_alignment(self):
        # Classic 2:3 vertical cinema poster (1000x1500)
        for mid, mult in (("qwen-image-2.1-turbo", 16), ("ideogram-4.6-dev", 16), ("flux2-klein-9b", 16), ("fibo2-edit-turbo", 16), ("fibo2-dev", 16)):
            w, h = engine.target_dimensions((1000, 1500), mid, aspect_mode="match_poster")
            self.assertEqual(w % mult, 0, mid)
            self.assertEqual(h % mult, 0, mid)
            self.assertLess(w, h, mid)
            self.assertAlmostEqual(w / h, 2.0 / 3.0, delta=0.05)
            self.assertLessEqual(w * h, engine.RECIPES[mid].max_pixels, mid)

        # MiniMax H3 Image aligns to x32 near ~4 MP
        hw, hh = engine.target_dimensions((1000, 1500), "minimax-h3-image", aspect_mode="match_poster")
        self.assertEqual(hw % 32, 0)
        self.assertEqual(hh % 32, 0)
        self.assertLess(hw, hh)
        self.assertGreaterEqual(hw * hh, 3_800_000)

    def test_transform_poster_passes_reference_and_model_tailored_settings(self):
        poster = Image.new("RGB", (800, 1200), (40, 60, 90))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_file = root / "saul_bass_out.png"
            poster.save(out_file)
            with patch.object(settings, "TMP_DIR", root), \
                 patch.object(settings, "ensure_dirs", return_value=None), \
                 patch.object(registry, "model_is_ready", return_value=True), \
                 patch.object(h3_image_fidelity, "ready", return_value=True), \
                 patch.object(gen_engine, "generate", return_value=[out_file]) as gen_mock:
                res_path, used_seed, size = engine.transform_poster(
                    poster,
                    model_id="minimax-h3-image",
                    palette_key="golden_arm",
                    seed=1234,
                    use_h3_fidelity_lora=True,
                    log=lambda _: None,
                )
            self.assertEqual(res_path, out_file)
            self.assertEqual(used_seed, 1234)
            self.assertLess(size[0], size[1])
            kw = gen_mock.call_args.kwargs
            self.assertEqual(kw["model_id"], "minimax-h3-image")
            self.assertEqual(kw["steps"], 6)
            self.assertEqual(kw["sampler"], "lcm")
            self.assertEqual(kw["cfg_scale"], 1.0)
            self.assertEqual(kw["negative"], "")
            self.assertTrue(kw["h3_image_fidelity"])
            self.assertEqual(len(kw["ref_image"]), 1)
            self.assertIn("ochre gold", kw["prompt"])

            # Fibo 2.0 Edit Turbo forwards negative prompt at CFG 1.3
            with patch.object(settings, "TMP_DIR", root), \
                 patch.object(settings, "ensure_dirs", return_value=None), \
                 patch.object(registry, "model_is_ready", return_value=True), \
                 patch.object(gen_engine, "generate", return_value=[out_file]) as gen_mock2:
                engine.transform_poster(
                    poster,
                    model_id="fibo2-edit-turbo",
                    palette_key="vermilion",
                    seed=7,
                    log=lambda _: None,
                )
            kw2 = gen_mock2.call_args.kwargs
            self.assertEqual(kw2["model_id"], "fibo2-edit-turbo")
            self.assertAlmostEqual(kw2["cfg_scale"], 1.3)
            self.assertIn("photorealistic", kw2["negative"])

    def test_saul_bass_tab_is_flat_zero_accordion_and_lists_only_edit_models(self):
        with gr.Blocks() as demo:
            saul_bass_poster_tab.build_saul_bass_poster_tab()
        accordions = [b for b in demo.blocks.values() if isinstance(b, gr.Accordion)]
        self.assertEqual(accordions, [])
        by_id = {getattr(b, "elem_id", None): b for b in demo.blocks.values()}
        for expected_id in (
            "saul-bass-source",
            "saul-bass-model",
            "saul-bass-palette",
            "saul-bass-aspect",
            "saul-bass-prompt",
            "saul-bass-negative",
            "saul-bass-reset-prompt",
            "saul-bass-run",
            "saul-bass-result",
        ):
            self.assertIn(expected_id, by_id)
        dd = by_id["saul-bass-model"]
        choice_values = [v for _, v in dd.choices]
        self.assertEqual(choice_values, list(engine.EDIT_MODEL_IDS))


if __name__ == "__main__":
    unittest.main()
