"""Mise à jour de l'application : ce qu'elle écrit, et surtout ce qu'elle ne
touche pas.

Un updater qui se trompe ne coûte pas un bug : il coûte des modèles de plusieurs
gigaoctets, des images générées, des réglages. Tout ce qui suit vérifie donc
d'abord les refus — dossiers de données, archive douteuse, chemin qui remonte —
avant de vérifier qu'il fait bien son travail.
"""
import importlib.util
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

_PATH = Path(__file__).resolve().parent.parent / "scripts" / "update_app.py"
_SPEC = importlib.util.spec_from_file_location("update_app_test", _PATH)
U = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(U)


def archive(files: dict) -> bytes:
    """Une archive GitHub : tout est sous un dossier racine unique."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, content in files.items():
            zf.writestr(f"Turbo-Slop-Generator-3000-main/{name}", content)
    return buf.getvalue()


SANE = {"app.py": "print('v2')\n",
        "atelier/__init__.py": "",
        "atelier/ui/tab.py": "X = 2\n"}


class ArchiveTests(unittest.TestCase):
    def test_preview_channel_is_explicit_and_validated(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(U, "ROOT", Path(directory)):
            config = Path(directory) / "config" / "update-channel.json"
            config.parent.mkdir()
            config.write_text(json.dumps({"branch": "codex/studio-performance-release"}))
            self.assertTrue(U.archive_url().endswith("/refs/heads/codex/studio-performance-release"))
            self.assertTrue(U.commits_url().endswith("/commits/codex/studio-performance-release"))
            for value in ("../../bad", "branch?token=x", "branch\nmain", "//host", None):
                config.write_text(json.dumps({"branch": value}))
                self.assertEqual(U.update_branch(), "main")

    def test_zip_updater_never_overwrites_a_git_checkout(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(U, "ROOT", Path(directory)), \
             patch.object(U, "_fetch") as fetch:
            (Path(directory) / ".git").mkdir()
            self.assertEqual(U.update(), 1)
            fetch.assert_not_called()

    def test_a_normal_archive_is_read_without_its_root_folder(self):
        files = U._archive_files(archive(SANE))
        self.assertEqual(set(files), set(SANE))

    def test_an_html_page_is_refused(self):
        # Un proxy d'entreprise répond une page HTML : l'écrire par-dessus
        # l'installation serait bien pire que de ne rien faire.
        with self.assertRaisesRegex(RuntimeError, "ZIP"):
            U._archive_files(b"<html>Access denied</html>")

    def test_an_archive_without_the_application_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "no app.py"):
            U._archive_files(archive({"LISEZMOI.txt": "rien"}))

    def test_a_path_that_climbs_out_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "unsafe path"):
            U._archive_files(archive({**SANE, "../evade.py": "bad"}))

    def test_user_data_inside_the_archive_is_ignored(self):
        files = U._archive_files(archive({**SANE, "models/gros.gguf": "X" * 10,
                                          "userdata/prefs.json": "{}",
                                          ".github/workflows/ci.yml": "on: push"}))
        self.assertEqual(set(files), set(SANE))

    def test_old_manifest_branch_cannot_redirect_the_update(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(U, "ROOT", Path(tmp)), \
             patch.object(U, "_load_manifest",
                          return_value={"branch": "Test7000", "files": []}), \
             patch.object(U, "_latest_commit", return_value={}), \
             patch.object(U, "missing_files", return_value=[]), \
             patch.object(U, "_fetch", return_value=archive(SANE)) as fetch:
            self.assertEqual(U.update(check_only=True), 0)
            fetch.assert_called_once_with(U.archive_url())
        self.assertIn("/refs/heads/main", fetch.call_args.args[0])

    def test_a_noop_update_replaces_legacy_branch_but_check_changes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, content in SANE.items():
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content.encode("utf-8"))
            manifest = root / "userdata" / "app-update.json"
            with patch.object(U, "ROOT", root), \
                 patch.object(U, "MANIFEST", manifest), \
                 patch.object(U, "_load_manifest", return_value={
                     "branch": "Test7000", "files": sorted(SANE),
                 }), \
                 patch.object(U, "_latest_commit", return_value={}), \
                 patch.object(U, "missing_files", return_value=[]), \
                 patch.object(U, "_fetch", return_value=archive(SANE)):
                self.assertEqual(U.update(check_only=True), 0)
                self.assertFalse(manifest.exists())
                self.assertEqual(U.update(), 0)
            self.assertEqual(json.loads(manifest.read_text())["branch"], "main")


class PlanTests(unittest.TestCase):
    def _root(self, tmp, local: dict):
        root = Path(tmp)
        for rel, content in local.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            # Le ZIP simulé contient des octets LF sous tous les OS. Écrire le
            # témoin avec write_text() crée des CRLF sous Windows et fabrique
            # une différence que ce test veut justement exclure.
            p.write_bytes(content.encode("utf-8"))
        return root

    def test_only_real_differences_are_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp, {"app.py": "print('v2')\n",   # identique
                                    "atelier/ui/tab.py": "X = 1\n"})  # différent
            with patch.object(U, "ROOT", root):
                added, updated, removed = U._plan(
                    {k: v.encode() for k, v in SANE.items()}, {})
        self.assertEqual(added, ["atelier/__init__.py"])
        self.assertEqual(updated, ["atelier/ui/tab.py"])
        self.assertEqual(removed, [])

    def test_only_files_we_installed_ourselves_are_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._root(tmp, {"atelier/vieux.py": "reste d'avant\n",
                                    "atelier/a_moi.py": "écrit par l'utilisateur\n"})
            manifest = {"files": ["atelier/vieux.py"]}
            with patch.object(U, "ROOT", root):
                _, _, removed = U._plan({k: v.encode() for k, v in SANE.items()},
                                        manifest)
        # Le fichier connu du manifeste part ; celui qu'on n'a jamais posé reste.
        self.assertEqual(removed, ["atelier/vieux.py"])


class UpdateTests(unittest.TestCase):
    """Le cycle complet, sur un dossier jetable et sans réseau."""

    def _run(self, tmp, blob, local=None, manifest=None, **kwargs):
        root = Path(tmp)
        for rel, content in (local or {}).items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        man = root / "userdata" / "app-update.json"
        if manifest is not None:
            man.parent.mkdir(parents=True, exist_ok=True)
            man.write_text(json.dumps(manifest), encoding="utf-8")
        with patch.object(U, "ROOT", root), \
             patch.object(U, "MANIFEST", man), \
             patch.object(U, "BACKUP_DIR", root / ".update-backup"), \
             patch.object(U, "_fetch", return_value=blob), \
             patch.object(U, "_latest_commit", return_value={}):
            code = U.update(**kwargs)
        return code, root

    def test_it_writes_the_new_code_and_records_a_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, root = self._run(tmp, archive(SANE),
                                   local={"app.py": "print('v1')\n"})
            self.assertEqual(code, 0)
            self.assertEqual((root / "app.py").read_text(), "print('v2')\n")
            self.assertEqual((root / "atelier" / "ui" / "tab.py").read_text(),
                             "X = 2\n")
            manifest = json.loads((root / "userdata" / "app-update.json")
                                  .read_text(encoding="utf-8"))
            self.assertIn("app.py", manifest["files"])

    def test_check_only_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, root = self._run(tmp, archive(SANE),
                                   local={"app.py": "print('v1')\n"},
                                   check_only=True)
            self.assertEqual(code, 0)
            self.assertEqual((root / "app.py").read_text(), "print('v1')\n")
            self.assertFalse((root / "atelier").exists())

    def test_user_data_survives_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = {"models/krea2.gguf": "des gigaoctets",
                    "outputs/image.png": "ma création",
                    "loras/style.safetensors": "à moi",
                    "userdata/prefs.json": '{"lang": "fr"}'}
            code, root = self._run(tmp, archive(SANE),
                                   local={"app.py": "print('v1')\n", **data})
            self.assertEqual(code, 0)
            for rel, content in data.items():
                self.assertEqual((root / rel).read_text(), content, rel)

    def test_code_that_does_not_compile_is_rolled_back(self):
        broken = {**SANE, "atelier/ui/tab.py": "def cassé(:\n"}
        with tempfile.TemporaryDirectory() as tmp:
            code, root = self._run(tmp, archive(broken),
                                   local={"app.py": "print('v1')\n",
                                          "atelier/ui/tab.py": "X = 1\n"})
            self.assertEqual(code, 1)
            # Tout est revenu : le fichier modifié comme le fichier ajouté.
            self.assertEqual((root / "app.py").read_text(), "print('v1')\n")
            self.assertEqual((root / "atelier" / "ui" / "tab.py").read_text(),
                             "X = 1\n")
            self.assertFalse((root / "atelier" / "__init__.py").exists())

    def test_a_second_run_finds_nothing_to_do(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, root = self._run(tmp, archive(SANE),
                                   local={"app.py": "print('v1')\n"})
            self.assertEqual(code, 0)
            man = json.loads((root / "userdata" / "app-update.json").read_text())
            with patch.object(U, "ROOT", root), \
                 patch.object(U, "MANIFEST", root / "userdata" / "app-update.json"), \
                 patch.object(U, "BACKUP_DIR", root / ".update-backup"), \
                 patch.object(U, "_fetch", return_value=archive(SANE)), \
                 patch.object(U, "_latest_commit", return_value={}):
                added, updated, removed = U._plan(
                    {k: v.encode() for k, v in SANE.items()}, man)
        self.assertEqual((added, updated, removed), ([], [], []))

    def test_rollback_restores_the_previous_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, root = self._run(tmp, archive(SANE),
                                   local={"app.py": "print('v1')\n"})
            self.assertEqual(code, 0)
            with patch.object(U, "ROOT", root), \
                 patch.object(U, "BACKUP_DIR", root / ".update-backup"):
                self.assertEqual(U._rollback(), 0)
            self.assertEqual((root / "app.py").read_text(), "print('v1')\n")
            self.assertFalse((root / "atelier" / "ui" / "tab.py").exists())


class MissingFilesTests(unittest.TestCase):
    def test_it_names_the_file_that_disappeared(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            man = root / "userdata" / "app-update.json"
            man.parent.mkdir(parents=True)
            man.write_text(json.dumps(
                {"files": ["app.py", "atelier/engine/sdserver.py"]}),
                encoding="utf-8")
            (root / "app.py").write_text("ok", encoding="utf-8")
            with patch.object(U, "ROOT", root), patch.object(U, "MANIFEST", man):
                self.assertEqual(U.missing_files(),
                                 ["atelier/engine/sdserver.py"])


if __name__ == "__main__":
    unittest.main()


class OneButtonTests(unittest.TestCase):
    """Quatre boutons sont devenus un, et l'ordre est le sujet.

    Mettre à jour le code n'a jamais suffi. Il restait `update-engine.bat`
    parce que le nouveau code attend une option que l'ancien moteur n'a pas,
    `update-trellis.bat` pour le moteur 3D, et `maintenance.bat` pour effacer
    ce qu'une fonction retirée laisse derrière elle. Trois de ces quatre
    boutons étaient systématiquement oubliés — donc un moteur en retard, un
    dossier qui grossit, et des pannes dont la cause était une mise à jour
    faite à moitié des semaines plus tôt.
    """

    def _main(self, argv, code=0):
        """Lance main() en neutralisant update() et le sous-processus."""
        calls = {}

        def fake_update(**kwargs):
            calls["update"] = kwargs
            return code

        def fake_call(cmd, **kwargs):
            calls.setdefault("subprocess", []).append(list(cmd))
            return 0

        import subprocess as sp
        with patch.object(U, "update", fake_update), \
             patch.object(U.sys, "argv", ["update_app.py", *argv]), \
             patch.object(sp, "call", fake_call):
            calls["exit"] = U.main()
        return calls

    def test_a_plain_update_does_all_four_steps(self):
        calls = self._main([])
        self.assertIn("update", calls, "le code n'a pas été mis à jour")
        cmd = calls["subprocess"][0]
        self.assertIn("maintenance.py", cmd[1].replace("\\", "/"))
        for flag in ("--update-engine", "--update-trellis", "--ask-purge"):
            self.assertIn(flag, cmd, flag)

    def test_the_three_tail_steps_share_one_process(self):
        """Un appel, pas trois.

        `maintenance.py` fait déjà le ménage d'abord et les moteurs en
        dernier. Le découper ici rejouerait ses vérifications trois fois et
        ferait dépendre leur ordre de celui-ci.
        """
        self.assertEqual(len(self._main([])["subprocess"]), 1)

    def test_each_step_can_be_asked_for_alone(self):
        """Ce qui remplace les trois lanceurs supprimés."""
        self.assertIsNone(self._main(["--code"]).get("subprocess"))

        clean = self._main(["--clean"])
        self.assertNotIn("update", clean, "--clean a aussi mis à jour le code")
        self.assertIn("--ask-purge", clean["subprocess"][0])
        self.assertNotIn("--update-engine", clean["subprocess"][0])

        engine = self._main(["--engine"])
        self.assertIn("--update-engine", engine["subprocess"][0])
        self.assertNotIn("--ask-purge", engine["subprocess"][0])

        trellis = self._main(["--trellis"])
        self.assertIn("--update-trellis", trellis["subprocess"][0])
        self.assertNotIn("--update-engine", trellis["subprocess"][0])

    def test_asking_for_two_steps_runs_exactly_those_two(self):
        cmd = self._main(["--engine", "--trellis"])["subprocess"][0]
        self.assertIn("--update-engine", cmd)
        self.assertIn("--update-trellis", cmd)
        self.assertNotIn("--ask-purge", cmd)

    def test_the_tail_runs_in_a_fresh_process_not_an_import(self):
        """Ce n'est PAS un détail de style.

        `update_app.py` vient de réécrire `maintenance.py` sur le disque. Un
        import exécuterait le code chargé AVANT la mise à jour : l'ancienne
        table des fonctions retirées, l'ancienne liste des capacités attendues
        du moteur — c'est-à-dire précisément la version dont on vient de se
        débarrasser. Seul un processus neuf relit le disque.
        """
        calls = self._main([])
        self.assertEqual(calls["subprocess"][0][0], U.sys.executable)
        # Et l'inverse, lu dans l'arbre plutôt que dans sys.modules : un autre
        # test du même fichier peut très bien avoir importé `maintenance` de
        # son côté, ce qui rendrait la vérification dépendante de l'ordre.
        import ast
        import inspect
        tree = ast.parse(inspect.getsource(U.run_rest))
        imported = {a.name for n in ast.walk(tree)
                    if isinstance(n, (ast.Import, ast.ImportFrom))
                    for a in n.names}
        imported |= {n.module for n in ast.walk(tree)
                     if isinstance(n, ast.ImportFrom) and n.module}
        self.assertNotIn("maintenance", imported)
        self.assertIn("subprocess", imported)

    def test_the_code_comes_first(self):
        """Tout ce qui suit doit tourner sur le code neuf."""
        import inspect
        src = inspect.getsource(U.main)
        self.assertLess(src.index("update("), src.index("run_rest("))

    def test_the_declared_order_is_the_one_that_is_documented(self):
        """`STEPS` est ce que la doc et les messages décrivent."""
        self.assertEqual(U.STEPS, ("code", "clean", "engine", "trellis", "models"))

    def test_check_mode_chains_nothing(self):
        """`--check` promet de ne rien écrire. Mettre à jour un moteur
        derrière serait exactement ce qu'il promet de ne pas faire."""
        self.assertEqual(self._main(["--check"]).get("subprocess"), None)

    def test_a_failed_update_does_not_start_the_rest(self):
        """Après un retour en arrière automatique, il n'y a rien à ranger —
        et lancer la suite n'ajouterait que du bruit sous l'erreur."""
        calls = self._main([], code=1)
        self.assertIsNone(calls.get("subprocess"))
        self.assertEqual(calls["exit"], 1)

    def test_purge_flag_runs_cleanup_without_prompting(self):
        calls = self._main(["--purge"])
        self.assertNotIn("update", calls)
        cmd = calls["subprocess"][0]
        self.assertIn("--purge", cmd)
        self.assertNotIn("--ask-purge", cmd)
        self.assertNotIn("--update-engine", cmd)

    def test_a_missing_maintenance_script_is_said_not_crashed(self):
        """Une extraction partielle laisse un dossier incomplet. Le code, lui,
        est posé : l'utilisateur doit l'apprendre, pas voir une trace."""
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(U, "ROOT", Path(tmp)):
                self.assertEqual(
                    U.run_rest(engine=True, trellis=True, clean=True), 1)

    def test_zip_update_prunes_empty_dirs_left_by_removed_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            obsolete = root / "atelier" / "legacy_sub" / "dead.py"
            obsolete.parent.mkdir(parents=True)
            obsolete.write_text("X = 0\n", encoding="utf-8")
            (root / "app.py").write_text("print('v1')\n", encoding="utf-8")
            man = root / "userdata" / "app-update.json"
            man.parent.mkdir(parents=True)
            man.write_text(json.dumps({"files": ["app.py", "atelier/legacy_sub/dead.py"]}),
                           encoding="utf-8")
            with patch.object(U, "ROOT", root), \
                 patch.object(U, "MANIFEST", man), \
                 patch.object(U, "BACKUP_DIR", root / ".update-backup"), \
                 patch.object(U, "_fetch", return_value=archive(SANE)), \
                 patch.object(U, "_latest_commit", return_value={}):
                self.assertEqual(U.update(), 0)
            self.assertFalse(obsolete.exists())
            self.assertFalse((root / "atelier" / "legacy_sub").exists())

