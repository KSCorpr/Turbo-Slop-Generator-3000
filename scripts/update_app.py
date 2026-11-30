#!/usr/bin/env python3
"""Met à jour l'APPLICATION (le code) depuis GitHub, sans rien retélécharger
à la main et sans jamais toucher à vos données.

Jusqu'ici, mettre à jour voulait dire : retélécharger l'archive complète du
dépôt, la dézipper par-dessus le dossier, et espérer. Deux défauts, tous deux
rencontrés en vrai :
  • une extraction par-dessus n'EFFACE jamais ce qui a été retiré en amont, et
    laisse traîner du code mort qui finit par s'exécuter ;
  • une extraction partielle (application ouverte, antivirus, copie coupée)
    laisse un dossier où un fichier manque, et l'application ne démarre plus
    sans qu'on sache lequel.

Ce script fait les deux correctement :
  • il télécharge l'archive du dépôt, la vérifie AVANT de toucher à quoi que
    ce soit, et n'écrit que les fichiers réellement différents ;
  • il tient un MANIFESTE de ce qu'il a posé, donc il sait supprimer ce qui a
    disparu du projet — et lui seul ;
  • il sauvegarde tout fichier qu'il remplace, et `--rollback` revient en
    arrière ;
  • si le code posé ne compile pas, il revient en arrière tout seul.

Ce qu'il ne touche JAMAIS : models/, loras/, outputs/, userdata/, tools_repo/,
bin/, python/, tmp/ — vos modèles, vos images, vos réglages, vos moteurs.

Depuis, il fait AUSSI tout le reste, et c'est le sujet de ce fichier.

Mettre à jour le code n'a jamais suffi. Il restait `update-engine.bat`, parce
que le nouveau code attend une option que l'ancien moteur n'a pas ;
`update-trellis.bat` pour le moteur 3D ; et `maintenance.bat` pour effacer ce
qu'une fonction retirée laisse derrière elle. QUATRE boutons, dans un ordre
que rien n'indiquait, dont trois qu'on oubliait — donc un moteur en retard,
un dossier qui grossit, et des pannes dont la cause était une mise à jour
faite à moitié trois semaines plus tôt.

Il n'en reste qu'un. Les cinq étapes s'enchaînent ici, dans l'ordre (voir
`STEPS`), et chacune reste atteignable seule par son drapeau quand on veut
vraiment l'une sans les autres.

    update.bat              tout, dans l'ordre : code, ménage, moteurs
    update.bat --clean      le ménage seul
    update.bat --engine     le moteur sd.cpp seul
    update.bat --trellis    le moteur 3D seul
    update.bat --models     vérifier les modèles installés, sans téléchargement
    update.bat --code       le code seul
    update.bat --check      dit ce que le code changerait, n'écrit rien
    update.bat --rollback   annule la dernière mise à jour du code

Une installation Git utilise fetch puis fast-forward sur sa branche actuelle.
Si du code local bloque la mise à jour, une sauvegarde Git est faite avant
de continuer. Une installation ZIP garde son canal et sa sauvegarde de fichiers.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

ROOT = Path(__file__).resolve().parent.parent
REPO = "KSCorpr/Turbo-Slop-Generator-3000"

# Legacy userdata manifests never choose the channel. A release may ship an
# explicit channel so a preview ZIP does not silently replace itself by main.
DEFAULT_BRANCH = "main"


def update_branch() -> str:
    try:
        data = json.loads((ROOT / "config" / "update-channel.json").read_text(encoding="utf-8"))
        branch = data.get("branch") if isinstance(data, dict) else None
        if (isinstance(branch, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", branch)
                and ".." not in branch and "//" not in branch and not branch.endswith("/")):
            return branch
    except (OSError, ValueError, UnicodeError):
        pass
    return DEFAULT_BRANCH


def archive_url() -> str:
    return f"https://codeload.github.com/{REPO}/zip/refs/heads/{update_branch()}"


def commits_url() -> str:
    return f"https://api.github.com/repos/{REPO}/commits/{update_branch()}"

MANIFEST = ROOT / "userdata" / "app-update.json"
BACKUP_DIR = ROOT / ".update-backup"

# Ce qui n'appartient PAS au code : jamais écrit, jamais supprimé, jamais lu.
# Un dossier de cette liste est intouchable même si l'archive en contient un du
# même nom (elle ne devrait pas — c'est une ceinture en plus de la bretelle).
PROTECTED_TOP = {
    "models", "loras", "outputs", "userdata", "tools_repo", "bin", "python",
    "tmp", ".git", ".update-backup", "venv", ".venv",
    "runtime", "vendor", "hf_cache", ".cache", ".engine-previous",
    ".engine-broken", ".engine-swap",
}
# Fichiers d'un dépôt qui n'ont rien à faire dans une installation.
SKIP_NAMES = {".gitignore", ".gitattributes"}
SKIP_PREFIX = (".github/",)

OK, WARN, ERR, INFO = "  [OK] ", "  [!] ", "  [X] ", "  [i] "
_UA = {"User-Agent": "turbo-slop-updater"}


def _say(msg: str = "") -> None:
    print(msg, flush=True)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_protected(rel: str) -> bool:
    top = rel.split("/", 1)[0]
    return (top in PROTECTED_TOP or rel in SKIP_NAMES
            or rel.startswith(SKIP_PREFIX))


# --------------------------------------------------------------------------- #
#  Téléchargement
# --------------------------------------------------------------------------- #
def _fetch(url: str, timeout: int = 180) -> bytes:
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read()


def _latest_commit() -> dict:
    """Dernier commit de la branche : sha, date, titre. {} si indisponible.

    Purement informatif — la mise à jour ne dépend PAS de l'API GitHub, qui
    limite les requêtes anonymes. C'est le contenu de l'archive qui fait foi.
    """
    try:
        data = json.loads(_fetch(commits_url(), timeout=30)
                          .decode("utf-8"))
        return {
            "sha": data.get("sha", "")[:12],
            "date": (data.get("commit", {}).get("author", {}) or {}).get("date", ""),
            "title": (data.get("commit", {}).get("message", "")
                      or "").splitlines()[0][:100],
        }
    except Exception:  # noqa: BLE001
        return {}


def _archive_files(blob: bytes) -> dict[str, bytes]:
    """Contenu de l'archive, chemins relatifs à la racine du projet.

    Refuse une archive qui ne ressemble pas au projet : un proxy d'entreprise
    qui répond une page HTML produit un « zip » parfaitement lisible et
    parfaitement faux, et l'écrire par-dessus l'installation serait pire que
    ne rien faire.
    """
    try:
        archive = zipfile.ZipFile(io.BytesIO(blob))
    except zipfile.BadZipFile:
        raise RuntimeError(
            "the download is not a ZIP archive (a proxy or a filtered "
            "connection?)")
    out: dict[str, bytes] = {}
    for info in archive.infolist():
        if info.is_dir():
            continue
        parts = info.filename.split("/", 1)
        if len(parts) != 2 or not parts[1]:
            continue
        rel = parts[1]
        # Zip-slip : un chemin qui remonte n'a rien à faire ici.
        if rel.startswith("/") or ".." in Path(rel).parts:
            raise RuntimeError(f"unsafe path in the archive: {rel}")
        if _is_protected(rel):
            continue
        out[rel] = archive.read(info)
    if "app.py" not in out or not any(f.startswith("atelier/") for f in out):
        raise RuntimeError(
            "the archive does not contain the application (no app.py) — an "
            "incomplete or redirected download")
    return out


# --------------------------------------------------------------------------- #
#  Comparaison
# --------------------------------------------------------------------------- #
def _plan(files: dict[str, bytes], manifest: dict) -> tuple[list, list, list]:
    """(à ajouter, à mettre à jour, à supprimer)."""
    added, updated = [], []
    for rel, data in sorted(files.items()):
        local = ROOT / rel
        if not local.is_file():
            added.append(rel)
        else:
            try:
                if local.read_bytes() != data:
                    updated.append(rel)
            except OSError:
                updated.append(rel)
    # On ne supprime QUE ce qu'on a soi-même posé lors d'une mise à jour
    # précédente. Un fichier qu'on n'a jamais écrit n'est pas à nous : il peut
    # venir de l'utilisateur, et le supprimer serait une perte de données.
    known = set(manifest.get("files") or [])
    removed = sorted(rel for rel in known
                     if rel not in files and (ROOT / rel).is_file()
                     and not _is_protected(rel))
    return added, updated, removed


# --------------------------------------------------------------------------- #
#  Écriture
# --------------------------------------------------------------------------- #
def _backup(rel: str, stamp_dir: Path) -> None:
    src = ROOT / rel
    if not src.is_file():
        return
    dest = stamp_dir / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)


def _write(rel: str, data: bytes) -> None:
    dest = ROOT / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Écriture par fichier temporaire puis remplacement : une coupure au
    # mauvais moment laisse l'ancien fichier intact, jamais un fichier à
    # moitié écrit. C'est précisément le défaut qu'on cherche à éliminer.
    tmp = dest.with_name(dest.name + ".new")
    tmp.write_bytes(data)
    os.replace(tmp, dest)


def _purge_pycache() -> int:
    """Les .pyc d'un module supprimé restent importables : on les enlève."""
    n = 0
    for cache in ROOT.rglob("__pycache__"):
        if _is_protected(str(cache.relative_to(ROOT)).replace("\\", "/")):
            continue
        shutil.rmtree(cache, ignore_errors=True)
        n += 1
    return n


def _compiles() -> str:
    """"" si tout le code Python compile, sinon le motif de l'échec.

    `quiet=1` et pas 2 : on veut le message d'erreur, c'est lui qu'on affiche.
    Et si la vérification échoue sans rien écrire, on renvoie quand même une
    phrase — une chaîne vide voudrait dire « tout va bien », ce qui est
    exactement l'inverse.
    """
    import compileall
    import contextlib
    import py_compile
    buf = io.StringIO()
    ok = True
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        for folder in ("atelier", "scripts"):
            if (ROOT / folder).is_dir():
                ok = compileall.compile_dir(
                    str(ROOT / folder), quiet=1, force=True) and ok
        app = ROOT / "app.py"
        if app.is_file():
            try:
                py_compile.compile(str(app), doraise=True)
            except py_compile.PyCompileError as exc:
                ok = False
                print(exc)
    if ok:
        return ""
    detail = [x for x in buf.getvalue().strip().splitlines() if x.strip()]
    return detail[-1] if detail else "syntax error in the downloaded code"


def _restore(stamp_dir: Path, written: list[str], removed: list[str]) -> None:
    """Remet l'installation dans l'état d'avant la mise à jour."""
    for rel in written:
        saved = stamp_dir / rel
        if saved.is_file():
            _write(rel, saved.read_bytes())
        else:
            # Fichier AJOUTÉ par la mise à jour : il n'existait pas avant.
            (ROOT / rel).unlink(missing_ok=True)
    for rel in removed:
        saved = stamp_dir / rel
        if saved.is_file():
            _write(rel, saved.read_bytes())


# --------------------------------------------------------------------------- #
#  Manifeste
# --------------------------------------------------------------------------- #
def _load_manifest() -> dict:
    try:
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_manifest(files: dict[str, bytes], commit: dict) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({
        "schema": 1,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "commit": commit,
        "branch": update_branch(),
        "files": sorted(files),
    }, indent=2, ensure_ascii=False), encoding="utf-8")


def missing_files() -> list[str]:
    """Fichiers que la dernière mise à jour a posés et qui ont disparu.

    C'est le diagnostic qui manquait quand un module s'était volatilisé :
    l'application ne démarrait plus et rien ne disait quel fichier chercher.
    """
    manifest = _load_manifest()
    return [rel for rel in (manifest.get("files") or [])
            if not (ROOT / rel).exists()]


# --------------------------------------------------------------------------- #
#  Commandes
# --------------------------------------------------------------------------- #
def _git(*args: str, input_data: str | None = None, required: bool = True):
    result = subprocess.run(["git", *args], cwd=ROOT, input=input_data,
                            capture_output=True, text=True, encoding="utf-8",
                            errors="surrogateescape")
    if required and result.returncode:
        raise RuntimeError((result.stderr or result.stdout).strip()
                           or f"Git failed (exit {result.returncode}).")
    return result


def _git_paths(*args: str) -> set[str]:
    return set(filter(None, _git(*args).stdout.split("\0")))


def _git_data_path(path: str) -> bool:
    top = path.split("/", 1)[0].lower()
    return top in PROTECTED_TOP or top.startswith(".engine-stage-")


def _update_git(check_only: bool) -> int:
    """Fetch and fast-forward the current branch; never use ZIP over Git.

    A portable ZIP over an old checkout leaves modified tracked files and
    untracked files now present upstream. Back up only code changes and those
    collisions, keeping unrelated untracked work and user data in place.
    """
    _say("=" * 60)
    _say("  Updating TurboSlop with Git")
    _say("=" * 60)
    try:
        if shutil.which("git") is None:
            raise RuntimeError("Git is not available in PATH. Install Git for Windows, "
                               "then reopen update.bat.")
        root = Path(_git("rev-parse", "--show-toplevel").stdout.strip()).resolve()
        if root != ROOT.resolve():
            raise RuntimeError("The Git repository root is not the TurboSlop folder.")
        branch = _git("symbolic-ref", "--quiet", "--short", "HEAD", required=False).stdout.strip()
        if not branch:
            raise RuntimeError("Git is on a detached commit. Select a branch before updating.")
        for name in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "rebase-merge", "rebase-apply"):
            path = Path(_git("rev-parse", "--git-path", name).stdout.strip())
            if (ROOT / path).exists():
                raise RuntimeError("A Git merge/rebase operation is unfinished. Finish it before updating.")
        upstream = _git("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}",
                        required=False).stdout.strip()
        if not upstream:
            raise RuntimeError(f"Branch {branch} has no upstream. Configure its tracking branch first.")
        _say(INFO + f"branch: {branch}; upstream: {upstream} (no branch switch).")
        if not check_only:
            remote = _git("config", "--get", f"branch.{branch}.remote").stdout.strip()
            if remote != ".":
                _say("Fetching updates from Git…")
                _git("fetch", "--", remote)
        else:
            _say(INFO + "--check: comparing cached Git refs; no fetch and no file changes.")
        head = _git("rev-parse", "HEAD").stdout.strip()
        target = _git("rev-parse", "@{upstream}").stdout.strip()
        ahead, behind = map(int, _git("rev-list", "--left-right", "--count",
                                     f"{head}...{target}").stdout.split())
        _say(INFO + f"{behind} incoming commit(s); {ahead} local commit(s).")
        if ahead and behind:
            raise RuntimeError("Local and upstream histories have diverged. No stash, reset or merge "
                               "was performed. Resolve this Git divergence first.")
        tracked = _git_paths("diff", "--no-renames", "--name-only", "-z", "HEAD", "--")
        untracked = _git_paths("ls-files", "--others", "--exclude-standard", "-z")
        incoming = _git_paths("diff", "--no-renames", "--name-only", "-z", head, target, "--")
        if any(_git_data_path(p) for p in incoming):
            raise RuntimeError("The incoming Git changes include a protected data folder. "
                               "The update was stopped to keep your data in place.")
        # A previously untracked directory can collide with an incoming file,
        # or a previously untracked file with an incoming directory.
        collisions = {p for p in untracked if any(
            p == new or p.startswith(new + "/") or new.startswith(p + "/") for new in incoming)}
        local_code = sorted(p for p in tracked | collisions if not _git_data_path(p))
        if check_only:
            if local_code:
                _say(WARN + f"{len(local_code)} local code file(s) need a backup before updating.")
            return 0
        if not behind:
            _say(OK + "The current Git branch is already up to date. Local files were left in place.")
            return 0
        if local_code:
            _say(WARN + "Local code differs from Git, or untracked code collides with the update.")
            _say(INFO + "This can happen after ZIP updates over a Git checkout.")
            for name in local_code[:12]:
                _say("    - " + name)
            if len(local_code) > 12:
                _say(f"    … and {len(local_code) - 12} more")
            _say(INFO + "Automatically saving this code in a Git stash. Models, images and settings "
                 "stay in their folders. The old code is not reapplied after updating.")
            before = _git("rev-parse", "--verify", "refs/stash", required=False).stdout.strip()
            label = "TurboSlop code backup " + time.strftime("%Y%m%d-%H%M%S")
            _git("stash", "push", "--include-untracked", "--message", label,
                 "--pathspec-from-file=-", "--pathspec-file-nul",
                 input_data="".join(":(literal)" + name + "\0" for name in local_code))
            saved = _git("rev-parse", "--verify", "refs/stash").stdout.strip()
            if saved == before:
                raise RuntimeError("Git did not create a new code backup. The update was stopped.")
            _say(OK + f"Local code saved in Git stash {saved}.")
            _say(INFO + f"Inspect it with: git stash show --stat --include-untracked {saved}")
            _say(INFO + "Do not run git stash pop after this update: it would reapply the old code.")
        _say("Applying the fetched version with a fast-forward…")
        # Use the exact commit inspected above, avoiding another network pull
        # between planning the backup and applying the update.
        result = _git("merge", "--ff-only", target)
        if result.stdout.strip():
            _say(result.stdout.strip())
        _purge_pycache()
        problem = _compiles()
        if problem:
            raise RuntimeError("The updated code does not compile: " + problem
                               + f". Previous Git commit: {head}. Engines were not updated.")
        _say(OK + f"Git code updated to {target[:12]}.")
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        _say(ERR + str(exc))
        _say(INFO + "No forced reset or branch switch. Any code stash created above is retained.")
        return 1


def _rollback() -> int:
    if (ROOT / ".git").exists():
        _say(ERR + "ZIP rollback is unavailable in a Git checkout. Inspect saved code with git stash list.")
        return 1
    if not BACKUP_DIR.is_dir():
        _say(ERR + "no backup: nothing to undo.")
        return 1
    saves = sorted(p for p in BACKUP_DIR.iterdir() if p.is_dir())
    if not saves:
        _say(ERR + "no backup: nothing to undo.")
        return 1
    last = saves[-1]
    state = {}
    try:
        state = json.loads((last / "_update.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass
    _say(f"Rolling back the update of {last.name}…")
    _restore(last, state.get("written") or [], state.get("removed") or [])
    _purge_pycache()
    shutil.rmtree(last, ignore_errors=True)
    _say(OK + "the installation is back to its previous state.")
    return 0


def update(check_only: bool = False) -> int:
    if (ROOT / ".git").exists():
        return _update_git(check_only)
    _say("=" * 60)
    _say("  Updating Turbo Slop Generator 3000")
    _say("=" * 60)

    manifest = _load_manifest()
    _say(f"{INFO}branch: {update_branch()}")

    commit = _latest_commit()
    if commit:
        _say(f"{INFO}latest commit: {commit['sha']} — {commit['title']}")

    _say("Downloading the code from GitHub…")
    try:
        blob = _fetch(archive_url())
        files = _archive_files(blob)
    except Exception as exc:  # noqa: BLE001
        _say(ERR + f"download failed: {exc}")
        _say("    On a corporate network, set HTTPS_PROXY before running")
        _say("    update.bat, or fetch the archive by hand:")
        _say(f"    https://github.com/{REPO}/archive/refs/heads/{update_branch()}.zip")
        return 1
    _say(OK + f"archive read: {len(files)} files, "
         f"fingerprint {_sha(blob)[:12]}.")

    added, updated, removed = _plan(files, manifest)
    absent = missing_files()

    if not (added or updated or removed):
        _say(OK + "the code is already up to date — no file changes.")
        if not check_only:
            _save_manifest(files, commit or manifest.get("commit") or {})
        return 0

    _say("")
    for label, group in (("added", added), ("updated", updated),
                         ("deleted", removed)):
        if group:
            _say(f"  {len(group)} file(s) {label}:")
            for rel in group[:12]:
                _say(f"    - {rel}")
            if len(group) > 12:
                _say(f"    … and {len(group) - 12} more")
    if absent:
        _say(f"{WARN}{len(absent)} file(s) from the installed version had gone "
             "missing — they are restored.")

    if check_only:
        _say("")
        _say(INFO + "--check mode: nothing was written.")
        return 0

    stamp = time.strftime("%Y%m%d-%H%M%S")
    stamp_dir = BACKUP_DIR / stamp
    stamp_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    _say("")
    _say("Writing…")
    try:
        for rel in added + updated:
            _backup(rel, stamp_dir)
            _write(rel, files[rel])
            written.append(rel)
        for rel in removed:
            _backup(rel, stamp_dir)
            target = ROOT / rel
            target.unlink(missing_ok=True)
            parent = target.parent
            while parent != ROOT and parent.is_dir():
                try:
                    rel_parent = parent.relative_to(ROOT).as_posix()
                except ValueError:
                    break
                if _is_protected(rel_parent):
                    break
                try:
                    if not any(parent.iterdir()):
                        parent.rmdir()
                    else:
                        break
                except OSError:
                    break
                parent = parent.parent
    except OSError as exc:
        _say(ERR + f"cannot write ({exc}).")
        _say("    Is the application still open? Close it and run update.bat "
             "again.")
        _restore(stamp_dir, written, [])
        shutil.rmtree(stamp_dir, ignore_errors=True)
        return 1

    (stamp_dir / "_update.json").write_text(json.dumps(
        {"written": written, "removed": removed}, indent=2), encoding="utf-8")

    caches = _purge_pycache()
    if caches:
        _say(OK + f"{caches} __pycache__ folder(s) purged.")

    problem = _compiles()
    if problem:
        _say(ERR + f"the updated code does not compile: {problem}")
        _say("    Rolling back to the previous version…")
        _restore(stamp_dir, written, removed)
        _purge_pycache()
        shutil.rmtree(stamp_dir, ignore_errors=True)
        return 1
    _say(OK + "all the code compiles.")

    _save_manifest(files, commit or {})
    # Une seule sauvegarde conservée : celle qui précède la mise à jour.
    for old in sorted(p for p in BACKUP_DIR.iterdir() if p.is_dir()):
        if old != stamp_dir:
            shutil.rmtree(old, ignore_errors=True)

    _say("")
    _say(OK + f"code updated ({len(written)} file(s) written).")
    _say(INFO + "undo it with: update.bat --rollback")
    return 0


def run_rest(engine: bool, trellis: bool, clean: bool, models: bool = False,
             purge: bool = False) -> int:
    """Les trois étapes qui suivent le code, dans le même sous-processus.

    En SOUS-PROCESSUS, et ce n'est pas un détail de style. Ce programme vient
    de réécrire des fichiers du projet — `maintenance.py` compris. Un import
    ici exécuterait le code chargé AVANT la mise à jour, c'est-à-dire
    exactement la version dont on vient de se débarrasser : l'ancienne table
    des fonctions retirées, l'ancienne liste des capacités attendues du
    moteur. Un processus neuf relit le disque, donc le nouveau code.

    UN seul appel pour les trois, et pas trois appels : `maintenance.py` fait
    déjà le ménage d'abord et les moteurs en dernier, ce qui est l'ordre
    voulu. Les découper ici rejouerait ses vérifications trois fois et
    laisserait leur ordre dépendre de celui-ci.

    `--ask-purge` plutôt que `--purge` par défaut : la mise à jour peut
    proposer de libérer plusieurs gigaoctets, elle ne peut pas en décider. Le
    total est montré, la question est posée, et sans terminal la réponse est
    non. `--purge` (demandé explicitement) supprime sans redemander.
    """
    import subprocess
    script = ROOT / "scripts" / "maintenance.py"
    if not script.is_file():
        _say(WARN + "scripts/maintenance.py is missing — the engines and the "
             "cleanup are skipped. Your copy is incomplete: run update.bat "
             "again.")
        return 1
    args = [sys.executable, str(script)]
    if engine:
        args.append("--update-engine")
    if trellis:
        args.append("--update-trellis")
    if clean:
        args.append("--purge" if purge else "--ask-purge")
    if models:
        args.append("--check-models")
    _say("")
    _say("=" * 60)
    _say("  Now the engines and the cleanup")
    _say("=" * 60)
    try:
        return subprocess.call(args, cwd=str(ROOT))
    except OSError as exc:
        _say(WARN + f"the second half could not be started ({exc}).")
        _say("    The code itself is updated. Run update.bat again.")
        return 1


#  Les cinq étapes, dans l'ORDRE, et l'ordre est le sujet.
#
#    1. le CODE          — tout ce qui suit doit tourner sur le code neuf :
#                          la nouvelle table des fonctions retirées, la
#                          nouvelle liste des options attendues du moteur ;
#    2. le MÉNAGE        — il efface ce qu'une fonction retirée a laissé, PUIS
#                          vérifie que tout compile et que le catalogue tient
#                          debout. Avant les moteurs, parce que c'est lui qui
#                          dit ce que le code exige d'eux ;
#    3. le moteur sd.cpp — remis au niveau de ce code ;
#    4. le moteur 3D     — même chose, et seulement s'il est déjà installé.
#    5. les modèles     — comparaison avec les empreintes publiées sur HF.
#
#  Les étapes 2 à 4 vivent dans `maintenance.py`, qui les enchaîne déjà dans
#  cet ordre-là. On ne les rejoue donc pas ici : on l'appelle une fois.
STEPS = ("code", "clean", "engine", "trellis", "models")


def selected_steps(args) -> dict:
    """Quelles étapes cette invocation demande.

    Sans drapeau d'étape : TOUT, dans l'ordre. C'est le cas normal, et c'est
    la raison d'être de ce script — un seul bouton.

    Avec au moins un drapeau : seulement ceux-là. C'est ce qui remplace les
    trois lanceurs qu'on avait (`maintenance.bat`, `update-engine.bat`,
    `update-trellis.bat`) : ils existaient pour faire une partie sans les
    autres, ce besoin est réel, il ne méritait juste pas trois fichiers.
    """
    asked = {name: bool(getattr(args, name, False)) for name in STEPS}
    if getattr(args, "purge", False):
        asked["clean"] = True
    if any(asked.values()):
        return asked
    return {name: True for name in STEPS}


def _configure_local_caches() -> None:
    """Keep all caches and temp files inside ROOT during updates."""
    cache = ROOT / ".cache"
    tmp = ROOT / "tmp"
    runtime = ROOT / "runtime"
    hf = cache / "huggingface"
    hf_hub = hf / "hub"
    sys_tmp = cache / "tmp"
    mapping = {
        "UV_CACHE_DIR": str(cache / "uv"),
        "UV_PYTHON_INSTALL_DIR": str(runtime / "uv-python"),
        "PIP_CACHE_DIR": str(cache / "pip"),
        "HF_HOME": str(hf),
        "HF_HUB_CACHE": str(hf_hub),
        "HUGGINGFACE_HUB_CACHE": str(hf_hub),
        "HF_DATASETS_CACHE": str(hf / "datasets"),
        "TORCH_HOME": str(cache / "torch"),
        "TRITON_CACHE_DIR": str(cache / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache / "torchinductor"),
        "CUDA_CACHE_PATH": str(cache / "nv"),
        "XDG_CACHE_HOME": str(cache / "xdg"),
        "MPLCONFIGDIR": str(cache / "matplotlib"),
        "NUMBA_CACHE_DIR": str(cache / "numba"),
        "GRADIO_TEMP_DIR": str(tmp / "gradio"),
        "TMP": str(sys_tmp),
        "TEMP": str(sys_tmp),
        "TMPDIR": str(sys_tmp),
    }
    for key, value in mapping.items():
        os.environ[key] = value
    for path in (cache, runtime / "uv-python", tmp / "gradio", sys_tmp):
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass


def main() -> int:
    _configure_local_caches()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="show what the code update would change, write "
                         "nothing, run nothing else")
    ap.add_argument("--rollback", action="store_true",
                    help="undo the last ZIP code update")
    steps = ap.add_argument_group(
        "one step only (default: all five, in order)")
    steps.add_argument("--code", action="store_true",
                       help="the application code, from GitHub")
    steps.add_argument("--clean", action="store_true",
                       help="clean obsolete files, replaced weights, and "
                            "orphans (asks before deleting heavy files)")
    steps.add_argument("--purge", action="store_true",
                       help="same as --clean, deleting obsolete weights and "
                            "orphans without prompting")
    steps.add_argument("--engine", action="store_true",
                       help="the sd.cpp engine (images and video)")
    steps.add_argument("--trellis", action="store_true",
                       help="the trellis.cpp engine (3D), if it is installed")
    steps.add_argument("--models", action="store_true",
                       help="check installed model files for upstream updates; no weight download")
    args = ap.parse_args()
    if args.rollback:
        return _rollback()

    want = selected_steps(args)
    code = 0
    if want["code"]:
        code = update(check_only=args.check)
        #  La suite porte sur le code POSÉ. S'il ne l'a pas été — échec de
        #  téléchargement, retour en arrière automatique, ou `--check` qui
        #  n'écrit rien par définition — il n'y a rien à ranger, et lancer la
        #  suite n'ajouterait que du bruit sous un message d'erreur.
        if code != 0 or args.check:
            return code
    if args.check:
        return code
    if want["models"] and not any(want[name] for name in ("clean", "engine", "trellis")):
        import subprocess
        return subprocess.call([sys.executable, str(ROOT / "scripts/check_model_updates.py")], cwd=str(ROOT))
    if any(want[name] for name in ("clean", "engine", "trellis")):
        code = run_rest(engine=want["engine"], trellis=want["trellis"],
                        clean=want["clean"], models=want["models"],
                        purge=bool(args.purge)) or code
    _say("")
    _say(INFO + "start the app again with run.bat.")
    return code


if __name__ == "__main__":
    sys.exit(main())
