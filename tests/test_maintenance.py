"""La maintenance ne doit pas supprimer du code vivant.

Ce test existe à cause d'un incident précis : `atelier/engine/sdserver.py`
était déclaré dans REMOVED_FEATURES (ancien backend serveur, retiré), un
nouveau module du même nom est arrivé des mois plus tard, et chaque passage de
la maintenance l'effaçait. L'application ne démarrait plus, avec un ImportError
que rien ne rattachait à la maintenance.

Une table de noms de fichiers ne peut pas savoir qu'un nom a été repris. Le
code actuel, lui, le sait.
"""
import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

_PATH = Path(__file__).resolve().parent.parent / "scripts" / "maintenance.py"
_SPEC = importlib.util.spec_from_file_location("maintenance_test", _PATH)
M = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(M)


def _fake_project(root: Path, engine_init: str) -> None:
    """Un projet minuscule mais de la même FORME que le vrai."""
    (root / "atelier" / "engine").mkdir(parents=True)
    (root / "scripts").mkdir()
    (root / "app.py").write_text("from atelier import engine\n", encoding="utf-8")
    (root / "atelier" / "__init__.py").write_text("", encoding="utf-8")
    (root / "atelier" / "engine" / "__init__.py").write_text(
        engine_init, encoding="utf-8")
    (root / "atelier" / "engine" / "sdserver.py").write_text(
        "SERVER = 1\n", encoding="utf-8")


class RemovedFeatureGuardTests(unittest.TestCase):
    def setUp(self):
        M._REACHABLE = None
        self._problems = M._problems

    def tearDown(self):
        M._REACHABLE = None
        M._problems = self._problems

    def _clean(self, root, engine_init):
        _fake_project(root, engine_init)
        table = [{"name": "Ancien backend serveur",
                  "files": ["atelier/engine/sdserver.py"], "dirs": []}]
        with patch.object(M, "ROOT", root), \
             patch.object(M, "REMOVED_FEATURES", table):
            M.clean_removed_features(purge=False)
        return (root / "atelier" / "engine" / "sdserver.py").exists()

    def test_a_module_the_code_imports_survives_the_table(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            # L'import est PARESSEUX, à l'intérieur d'une fonction : c'est
            # exactement la forme qu'a le vrai code, et celle qu'une analyse
            # trop naïve rate.
            init = ("def resident_engine():\n"
                    "    from . import sdserver\n"
                    "    return sdserver\n")
            self.assertTrue(self._clean(Path(tmp), init),
                            "un module importé a été supprimé")

    def test_a_module_nobody_imports_is_still_removed(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(self._clean(Path(tmp), "# rien\n"),
                             "le nettoyage ne fait plus son travail")


class RelativeImportTests(unittest.TestCase):
    """« from . import x » dans un __init__.py désigne le paquet lui-même."""

    def setUp(self):
        M._REACHABLE = None

    def tearDown(self):
        M._REACHABLE = None

    def test_a_package_init_resolves_its_own_package(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_project(root, "def f():\n    from . import sdserver\n")
            with patch.object(M, "ROOT", root):
                found = M._imports_of(root / "atelier" / "engine" / "__init__.py")
        self.assertIn("atelier.engine.sdserver", found)
        # Le paquet du dessus n'a rien à voir : c'était le bug.
        self.assertNotIn("atelier.sdserver", found)

    def test_a_plain_module_resolves_its_parent(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_project(root, "")
            (root / "atelier" / "engine" / "generate.py").write_text(
                "from . import sdcpp\n", encoding="utf-8")
            with patch.object(M, "ROOT", root):
                found = M._imports_of(root / "atelier" / "engine" / "generate.py")
        self.assertIn("atelier.engine.sdcpp", found)


class RealProjectTests(unittest.TestCase):
    """Sur le vrai dépôt, aucune entrée de la table ne vise du code vivant."""

    def setUp(self):
        M._REACHABLE = None

    def tearDown(self):
        M._REACHABLE = None

    def test_no_declared_removal_targets_a_living_module(self):
        living = [rel for feat in M.REMOVED_FEATURES for rel in feat["files"]
                  if M._still_in_service(rel)]
        self.assertEqual(living, [], "REMOVED_FEATURES vise du code vivant")

    def test_live_media_runtimes_and_shared_seed_models_are_never_orphans(self):
        self.assertTrue({"seedvr2", "seedvr2-convrot", "kandinsky-sr", "pbr"}.issubset(M._known_addon_dirs()))
        self.assertTrue({"vosr", "vsr2", "steppe", "splat", "image-splats"}.isdisjoint(M._known_addon_dirs()))
        self.assertNotIn("VAST-AI__TripoSplat", M._expected_model_dirs())
        retired_dirs = {rel for feature in M.REMOVED_FEATURES for rel in feature["dirs"]}
        self.assertNotIn("tools_repo/seedvr2", retired_dirs)
        self.assertNotIn("tools_repo/seedvr2-convrot", retired_dirs)

    def test_every_engine_module_is_reachable(self):
        """Aucun module du paquet moteur ne doit passer pour orphelin.

        C'est le garde-fou qui manquait le jour où `atelier/engine/sdserver.py`
        — importé paresseusement depuis un `__init__.py` — a été jugé mort puis
        supprimé par la maintenance. Le module n'existe plus, le piège si.
        """
        reachable = M._reachable_modules()
        engine = sorted(
            "atelier.engine." + p.stem
            for p in (M.ROOT / "atelier" / "engine").glob("*.py")
            if p.stem != "__init__")
        missing = [m for m in engine if m not in reachable]
        self.assertEqual(missing, [], f"modules jugés orphelins : {missing}")


if __name__ == "__main__":
    unittest.main()


class MenuTests(unittest.TestCase):
    """Ce qui décide qu'on supprime — et si on le demande d'abord.

    Le menu et `--ask-purge` mènent au même endroit par deux chemins : l'un
    est un choix tapé devant l'écran, l'autre est `update.bat` qui enchaîne.
    Dans les deux cas plusieurs gigaoctets peuvent partir, dont certains ne se
    retéléchargent qu'à travers une acceptation de licence. Ce sont ces tests
    qui gardent la porte, pas la relecture du code.
    """

    def test_a_typed_purge_deletes_straight_away(self):
        """Celui qui a écrit `--purge` a déjà décidé : on ne redemande pas."""
        plan = M.parse_args(["maintenance.py", "--purge"])
        self.assertEqual((plan.purge, plan.prune_models, plan.deferred),
                         (True, True, False))
        self.assertFalse(plan.update_engine)

    def test_all_does_both_engines_without_asking(self):
        plan = M.parse_args(["maintenance.py", "--all"])
        self.assertTrue(plan.purge)
        self.assertTrue(plan.update_engine)
        self.assertTrue(plan.update_trellis)
        self.assertFalse(plan.deferred)

    def test_each_engine_can_be_asked_for_on_its_own(self):
        """`update.bat --engine` et `--trellis` reposent là-dessus."""
        sd = M.parse_args(["maintenance.py", "--update-engine"])
        self.assertTrue(sd.update_engine)
        self.assertFalse(sd.update_trellis)
        three_d = M.parse_args(["maintenance.py", "--update-trellis"])
        self.assertFalse(three_d.update_engine)
        self.assertTrue(three_d.update_trellis)

    def test_engine_update_checks_release_even_when_all_options_exist(self):
        from atelier import settings
        from atelier.engine import sdcpp

        options = frozenset(f["option"] for f in M.ENGINE_FEATURES)
        with patch.object(settings, "find_sd_cli", return_value=Path("sd-cli")), \
             patch.object(sdcpp, "supported_options", return_value=options), \
             patch.object(M, "_run_get_sdcpp", return_value=True) as downloader:
            self.assertFalse(M.check_engine(update=True))
            downloader.assert_called_once_with(update=True)

    def test_an_unresponsive_engine_is_reinstalled_when_updating(self):
        from atelier import settings
        from atelier.engine import sdcpp

        with patch.object(settings, "find_sd_cli", return_value=Path("sd-cli")), \
             patch.object(sdcpp, "supported_options", return_value=frozenset()), \
             patch.object(M, "_run_get_sdcpp", return_value=True) as downloader:
            self.assertFalse(M.check_engine(update=True))
            downloader.assert_called_once_with(force=True)

    def test_a_missing_engine_option_forces_repair(self):
        from atelier import settings
        from atelier.engine import sdcpp

        with patch.object(settings, "find_sd_cli", return_value=Path("sd-cli")), \
             patch.object(sdcpp, "supported_options",
                          return_value=frozenset({"--mode"})), \
             patch.object(M, "_run_get_sdcpp", return_value=True) as downloader:
            self.assertFalse(M.check_engine(update=True))
            downloader.assert_called_once_with(force=True)

    def test_ask_purge_measures_first_and_deletes_nothing_yet(self):
        """La première passe ne doit RIEN supprimer : elle chiffre.

        C'est ce qui rend le total affichable avant la question. Un `purge`
        laissé à True ici, et le message « voici ce qu'on peut libérer »
        arriverait après la suppression.
        """
        plan = M.parse_args(
            ["maintenance.py", "--update-engine", "--ask-purge"])
        self.assertTrue(plan.deferred)
        self.assertTrue(plan.update_engine)
        self.assertFalse(plan.purge, "la passe de mesure supprime déjà")
        self.assertFalse(plan.prune_models, "la passe de mesure supprime déjà")

    def test_the_menu_is_never_shown_when_arguments_were_given(self):
        """Un appel automatisé ne doit jamais rester bloqué sur une question."""
        def boom():
            raise AssertionError("le menu a été affiché malgré un argument")
        M.parse_args(["maintenance.py", "--purge"], ask=boom)

    def test_the_menu_is_not_shown_without_a_terminal(self):
        """`ask=None` est ce que passe `main` quand stdin n'est pas un tty."""
        plan = M.parse_args(["maintenance.py"], ask=None)
        self.assertEqual(list(plan), [False] * len(plan))

    def test_the_menu_update_choice_covers_both_engines(self):
        """« 1 Update » au menu ne peut pas vouloir dire « un des deux ».

        Distinguer les deux moteurs poserait une question de plus à quelqu'un
        qui, la plupart du temps, n'a même pas installé le second.
        """
        plan = M.parse_args(["maintenance.py"], ask=lambda: (False, True))
        self.assertTrue(plan.update_engine)
        self.assertTrue(plan.update_trellis)

    def test_the_menu_choices_mean_what_the_menu_says(self):
        for answer, expected in (("1", (False, True)), ("2", (True, False)),
                                 ("3", (True, True))):
            self.assertEqual(M.ask_choice(read=lambda: answer), expected,
                             f"choix {answer}")

    def test_anything_unexpected_falls_back_to_just_checking(self):
        """Taper au hasard, ou fermer la fenêtre, ne doit rien effacer."""
        for answer in ("", "oui", "42", "y"):
            self.assertEqual(M.ask_choice(read=lambda: answer), (False, False),
                             f"« {answer} » n'est pas neutre")

    def test_closing_the_window_on_the_menu_is_a_no(self):
        def eof():
            raise EOFError
        self.assertEqual(M.ask_choice(read=eof), (False, False))

    def test_the_confirmation_defaults_to_no(self):
        self.assertFalse(M.confirm_purge(5_000_000_000, read=lambda p: ""))

    def test_the_confirmation_accepts_both_languages(self):
        for answer in ("y", "yes", "o", "oui", "OUI"):
            self.assertTrue(M.confirm_purge(5_000_000_000,
                                            read=lambda p: answer), answer)

    def test_no_terminal_answers_no_rather_than_crashing(self):
        """Sortie redirigée, tâche planifiée : `input()` lève EOFError.

        C'est le cas d'`update.bat` lancé autrement qu'au double-clic. La bonne
        réponse est « on ne supprime pas », pas une trace d'exception au milieu
        d'une mise à jour qui s'est bien passée.
        """
        def eof(prompt):
            raise EOFError
        self.assertFalse(M.confirm_purge(5_000_000_000, read=eof))

    def test_nothing_to_reclaim_asks_nothing(self):
        def boom(prompt):
            raise AssertionError("question posée pour zéro octet")
        self.assertFalse(M.confirm_purge(0, read=boom))


class ObsoleteCleanupTests(unittest.TestCase):
    """Automatic leftover cleanup + measured purge of obsolete weights/downloads."""

    def test_live_h3_video_pixelhead_and_test_fixtures_are_protected(self):
        expected = M._expected_model_dirs()
        for folder in (
            "VideoRebirthAI__hyperflow-h3-flash",
            "Kijai__MiniMax-H3-experimental",
            "LBH-123-AI__Minimax_h3_latent_Upscaler",
            "pocis__Krea-2-PixelHead",
        ):
            self.assertIn(folder, expected)
        retired_dirs = {rel for feature in M.REMOVED_FEATURES for rel in feature["dirs"]}
        self.assertNotIn("tests/fixtures", retired_dirs)

    def test_clean_obsolete_artifacts_removes_junk_and_preserves_rollback_and_custom(self):
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Engine leftovers: broken/swap/stage go away; .engine-previous stays!
            for d in (".engine-broken", ".engine-swap", ".engine-stage-abc", ".engine-previous"):
                (root / d).mkdir()
                (root / d / "sd-cli.exe").write_bytes(b"bin")
            # Interrupted staging files
            (root / "atelier").mkdir()
            (root / "atelier" / "old.py.new").write_text("partial", encoding="utf-8")
            (root / "atelier" / "empty_sub").mkdir()
            (root / "userdata").mkdir()
            (root / "userdata" / ".prefs.json.123.tmp").write_text("tmp", encoding="utf-8")
            # Multiple ZIP backups: keep newest only
            for stamp in ("20260101-000001", "20260102-000002", "20260103-000003"):
                (root / ".update-backup" / stamp).mkdir(parents=True)
                (root / ".update-backup" / stamp / "app.py").write_text(stamp, encoding="utf-8")
            # Empty dirs in models/: remove empty repo dir, preserve models/custom
            (root / "models" / "custom").mkdir(parents=True)
            (root / "models" / "empty__repo").mkdir(parents=True)
            live_weight = root / "models" / "live__repo" / "model.safetensors"
            live_weight.parent.mkdir(parents=True)
            live_weight.write_bytes(b"weights")
            dead_weight = root / "models" / "gone__repo" / "gone.safetensors"
            # JSON indexes with one live and one dead entry each
            (root / "userdata" / "model-downloads.json").write_text(
                json.dumps({
                    str(live_weight): {"repo": "live/repo"},
                    str(dead_weight): {"repo": "gone/repo"},
                }),
                encoding="utf-8",
            )
            (root / "userdata" / "shared-weights.json").write_text(
                json.dumps({
                    "a" * 64: {str(live_weight): [7, 1, 1, 1], str(dead_weight): [1, 1, 1, 1]},
                    "b" * 64: {str(dead_weight): [1, 1, 1, 1]},
                }),
                encoding="utf-8",
            )

            cleaned = M.clean_obsolete_artifacts(root=root)
            self.assertGreater(cleaned, 0)
            self.assertFalse((root / ".engine-broken").exists())
            self.assertFalse((root / ".engine-swap").exists())
            self.assertFalse((root / ".engine-stage-abc").exists())
            self.assertTrue((root / ".engine-previous" / "sd-cli.exe").is_file())
            self.assertFalse((root / "atelier" / "old.py.new").exists())
            self.assertFalse((root / "atelier" / "empty_sub").exists())
            self.assertFalse((root / "userdata" / ".prefs.json.123.tmp").exists())
            self.assertFalse((root / ".update-backup" / "20260101-000001").exists())
            self.assertFalse((root / ".update-backup" / "20260102-000002").exists())
            self.assertTrue((root / ".update-backup" / "20260103-000003" / "app.py").is_file())
            self.assertTrue((root / "models" / "custom").is_dir())
            self.assertFalse((root / "models" / "empty__repo").exists())
            self.assertTrue(live_weight.is_file())

            dl_idx = json.loads((root / "userdata" / "model-downloads.json").read_text(encoding="utf-8"))
            self.assertEqual(list(dl_idx.keys()), [str(live_weight)])
            sh_idx = json.loads((root / "userdata" / "shared-weights.json").read_text(encoding="utf-8"))
            self.assertEqual(list(sh_idx.keys()), ["a" * 64])
            self.assertEqual(list(sh_idx["a" * 64].keys()), [str(live_weight)])

    def test_report_obsolete_files_handles_replaced_toolkit_kromoss_and_partials(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Legacy RMBG-1.4 (no BiRefNet yet)
            bg = root / "tools_repo" / "bg" / "model"
            bg.mkdir(parents=True)
            (bg / "briarmbg.py").write_text("# old", encoding="utf-8")
            (bg / "model.safetensors").write_bytes(b"12345")

            # 2. Depth Anything 3 installed + leftover V2 preprocessor_config.json
            depth = root / "tools_repo" / "depth"
            (depth / "source").mkdir(parents=True)
            (depth / "model").mkdir(parents=True)
            (depth / "model" / "model.safetensors").write_bytes(b"da3")
            (depth / "model" / "preprocessor_config.json").write_text("{}", encoding="utf-8")

            # 3. Legacy Kromoss LoRA WITHOUT OPD-priming -> must NOT be flagged
            k_lora = root / "loras" / "kromoss-dmd2"
            k_lora.mkdir(parents=True)
            old_lora = k_lora / "8-steps-dmd2-lora.safetensors"
            old_lora.write_bytes(b"oldlora")

            # 4. Incomplete download + HF metadata (metadata must survive!)
            hf_dl = root / "models" / "some__repo" / ".cache" / "huggingface" / "download"
            hf_dl.mkdir(parents=True)
            inc = hf_dl / "blob.incomplete"
            inc.write_bytes(b"half")
            meta = hf_dl / "model.safetensors.metadata"
            meta.write_text("commit\netag\n", encoding="utf-8")
            part = root / "models" / "some__repo" / "weights.gguf.part"
            part.write_bytes(b"part")

            items = M._collect_obsolete_files(root=root)
            paths = {p for p, _ in items}
            self.assertIn(bg, paths)
            self.assertIn(depth / "model" / "preprocessor_config.json", paths)
            self.assertNotIn(depth / "model" / "model.safetensors", paths)
            self.assertNotIn(old_lora, paths)
            self.assertIn(inc, paths)
            self.assertIn(part, paths)
            self.assertNotIn(meta, paths)

            # Once OPD-priming LoRA is installed, the legacy LoRA becomes reclaimable.
            new_lora = k_lora / "experimental" / "opd-priming-8-steps-dmd2-lora_cfg-static.safetensors"
            new_lora.parent.mkdir(parents=True)
            new_lora.write_bytes(b"newlora")
            items = M._collect_obsolete_files(root=root)
            self.assertIn(old_lora, {p for p, _ in items})

            # Dry-run measures without deleting
            reclaimable = M.report_obsolete_files(purge=False, root=root)
            self.assertGreater(reclaimable, 0)
            self.assertTrue(old_lora.is_file())
            self.assertTrue(inc.is_file())

            # Purge deletes only obsolete items and keeps live weights + HF metadata
            self.assertEqual(M.report_obsolete_files(purge=True, root=root), 0)
            self.assertFalse(bg.exists())
            self.assertFalse((depth / "model" / "preprocessor_config.json").exists())
            self.assertTrue((depth / "model" / "model.safetensors").is_file())
            self.assertFalse(old_lora.exists())
            self.assertTrue(new_lora.is_file())
            self.assertFalse(inc.exists())
            self.assertFalse(part.exists())
            self.assertTrue(meta.is_file())

