#!/usr/bin/env python3
"""Maintenance : vérifie l'installation et nettoie ce qui traîne.

`update.bat` fait désormais les mises à jour proprement (il sait supprimer ce
qui a disparu du projet). Ce script reste utile pour deux choses : rattraper
les copies mises à jour à la main — dézipper par-dessus AJOUTE et REMPLACE,
mais n'efface JAMAIS ce qui a été retiré en amont — et vérifier que
l'installation est saine.

  • supprime le CODE des fonctions retirées (table REMOVED_FEATURES) ;
  • CHIFFRE les DONNÉES qu'elles ont laissées (poids, dépôts clonés) sans les
    supprimer — plusieurs gigaoctets ne s'effacent pas sans prévenir ;
  • repère les ADD-ONS orphelins de tools_repo/ (dossiers ne correspondant à
    aucun add-on du code actuel) et les MODÈLES orphelins de models/ (plus
    référencés par le catalogue) ;
  • purge les __pycache__ (.pyc d'anciens modules) et le dossier tmp/ ;
  • vérifie que tout compile, que le catalogue YAML est valide, que les
    dépendances et le binaire sd-cli sont présents, et qu'aucun fichier de
    l'application n'a disparu depuis la dernière mise à jour.

Par défaut il ne supprime AUCUNE donnée : il affiche l'espace récupérable et la
commande pour le libérer.

Il n'a plus de lanceur à lui : `update.bat` l'appelle, et `update.bat --clean`
ne fait que lui. C'est voulu — il faisait un quart du travail, et le bouton
séparé donnait l'impression d'avoir tout fait.

    update.bat                      # tout, dans l'ordre
    update.bat --clean              # ce script seul (mesure, puis demande)
    python scripts/maintenance.py --purge     # supprime sans demander

Ne touche jamais à models/custom/, loras/, outputs/, userdata/, python/, bin/.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import NamedTuple

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# --------------------------------------------------------------------------- #
#  FONCTIONS RETIRÉES DU PROJET
#
#  Une mise à jour par copier-coller ajoute et écrase, mais n'efface JAMAIS. Une
#  fonction retirée laisse donc deux traces bien différentes :
#    · son CODE, qui nous appartient -> on le supprime sans rien demander ;
#    · ses DONNÉES (poids téléchargés, dépôts clonés), qui pèsent parfois des
#      gigaoctets -> on les CHIFFRE et on les signale, mais on ne supprime
#      qu'avec « --purge », parce que l'utilisateur peut vouloir les récupérer
#      ailleurs avant.
#
#  Ajouter une entrée ici est la SEULE chose à faire quand on retire une
#  fonction : le nettoyage, le calcul de taille et le message suivent.
#
#  ⚠️ UN NOM DE FICHIER PEUT ÊTRE REPRIS. C'est arrivé : `atelier/engine/
#  sdserver.py` était listé ici (ancien backend serveur, retiré) et un nouveau
#  module du même nom est arrivé des mois plus tard. La maintenance l'effaçait
#  à chaque passage, et l'application ne démarrait plus. Une table de noms ne
#  peut pas savoir ça — c'est pourquoi `clean_removed_features` demande
#  maintenant au CODE ACTUEL s'il utilise le fichier avant de le supprimer.
# --------------------------------------------------------------------------- #
REMOVED_FEATURES = [
    {"name": "Retired image models and utility modules",
     "files": [
         'atelier/engine/highres.py',
         'atelier/engine/multiview.py',
         'atelier/engine/panorama.py',
         'atelier/engine/vectorize.py',
         'atelier/engine/layer_decompose.py',
         'atelier/engine/psd.py',
         'atelier/engine/vocab.py',
         'atelier/engine/masks.py',
         'scripts/tools/run_enhance.py',
         'scripts/tools/run_face.py',
         'scripts/tools/run_hivg.py',
         'scripts/tools/run_layers.py',
         'scripts/tools/run_omnisvg.py',
         'scripts/tools/run_qwen_layered.py',
         'scripts/tools/run_svg.py',
         'scripts/tools/run_ultimate_upscale.py',
         'scripts/setup_svg.py',
         'scripts/setup_adetailer.py',
         'tests/test_adetailer.py',
         'tests/test_face_restore.py',
         'tests/test_highres.py',
         'tests/test_hivg_output.py',
         'tests/test_layer_merge.py',
         'tests/test_layer_models.py',
         'tests/test_layer_models_inference.py',
         'tests/test_multiview.py',
         'tests/test_omnisvg.py',
         'tests/test_omnisvg_completion.py',
         'tests/test_omnisvg_partial.py',
         'tests/test_psd.py',
         'tests/test_semantic_layers.py',
         'tests/test_svg.py',
         'tests/test_xanax_prompt.py',
         'atelier/ui/xanax_tab.py',
         'tests/test_masks.py',
         'scripts/setup_layers.py',
         'atelier/ui/vector_tab.py',
         'atelier/ui/multiview_tab.py',
         'tests/test_flux3.py',
     ],
     "dirs": []},
    {"name": "Upscale tab (old version)",
     "files": ["atelier/ui/creative_tab.py",
               "scripts/tools/run_creative_upscale.py"],
     "dirs": []},
    {"name": "Module Midjourney",
     "files": ["atelier/mjparams.py"], "dirs": []},
    {"name": "Backend ComfyUI",
     "files": ["atelier/engine/comfyui.py",
               "scripts/get_comfyui.py",
               "config/comfyui_workflows/flux2.json",
               "config/comfyui_workflows/krea2.json",
               "config/comfyui_workflows/krea2int8.json",
               "config/comfyui_workflows/krea2convrot.json"],
     "dirs": ["config/comfyui_workflows", "comfyui"]},
    {"name": "In-house engine build (the project's own CI)",
     "files": ["update-engine-ci.bat",
               ".github/workflows/build-sdcpp.yml"],
     "dirs": []},
    #  Ancienne génération vidéo Wan 2.2, retirée.
    #
    #  Les POIDS (~8,5 Go) ne sont pas déclarés ici : le catalogue ne les
    #  référence plus, donc le contrôle des modèles orphelins les signalera
    #  de lui-même, avec leur taille, et la purge demandera avant d'effacer.
    #  C'est le bon chemin pour des gigaoctets — celui-ci ne sert qu'au code.
    {"name": "Video generation (Wan 2.2)",
     "files": ["tests/test_video.py"],
     "dirs": []},
    {"name": "MiniMax H3 generation",
     "files": ["atelier/video.py", "atelier/ui/video_tab.py", "tests/test_minimax_h3.py"],
     "dirs": []},
    {"name": "Retired tools with account-gated weights",
     "files": ["atelier/engine/ltx25.py", "tests/verify_idol_turbo_runtime.py"],
     "dirs": []},
    {"name": "Ming Image",
     "files": ["tests/test_ming_image.py"], "dirs": []},
    {"name": "Sonde MiniMax-H3",
     "files": ["scripts/try_minimax.py", "try-minimax.bat", "try-minimax.sh",
               "tests/test_try_minimax.py"],
     "dirs": []},
    # Les anciens scripts sont retirés ; tools_repo/seedvr2 est à nouveau
    # utilisé par le moteur classique et le cache de poids partagé ConvRot.
    {"name": "Old SeedVR2 scripts",
     "files": ["scripts/setup_seedvr2.py", "tests/test_seedvr2.py"],
     "dirs": []},
    # Krea 2 INT8 ConvRot : la variante expérimentale et son banc A/B. Le
    # checkpoint de 13 Go vivait dans models/, sous le nom du dépôt Comfy-Org
    # — que le catalogue ne référence plus, donc le contrôle des modèles
    # orphelins le signalera de lui-même. Rien à déclarer ici pour lui.
    {"name": "Krea 2 INT8 ConvRot (experimental variant)",
     "files": [], "dirs": []},
    # Le moteur PyTorch de la branche Test7000, retiré à son tour. Aucune
    # DONNÉE propre : il lisait les mêmes fichiers GGUF que le moteur natif.
    # Le moteur RÉSIDENT (`sd-server`, le modèle gardé en VRAM entre deux
    # images) et le PARTAGE RÉSEAU (`run-lan`). Aucune donnée propre : le
    # serveur lisait les mêmes GGUF que sd-cli, et le partage n'était qu'un
    # drapeau au lancement.
    #
    # ⚠️ `atelier/engine/sdserver.py` reparaît ici, et c'est précisément le
    # cas d'école décrit en haut de ce fichier : ce nom a déjà été listé,
    # supprimé, puis REPRIS par un nouveau module. C'est `_still_in_service`
    # qui rend l'entrée sûre — elle demande au code actuel s'il importe le
    # fichier avant de l'effacer. Sans ce garde-fou, ne pas écrire cette ligne
    # serait plus prudent que de l'écrire.
    # Les trois lanceurs fusionnés dans `update.bat`. Aucune donnée : quatre
    # fichiers texte. Mais ils doivent DISPARAÎTRE des copies installées —
    # sinon on continue de double-cliquer `maintenance.bat`, qui existe encore
    # sur le disque, appelle un script qui marche toujours, et ne fait qu'un
    # quart du travail sans jamais le dire.
    {"name": "The separate update launchers (merged into update.bat)",
     "files": ["maintenance.bat", "maintenance.sh",
               "update-engine.bat", "update-trellis.bat"],
     "dirs": []},
    {"name": "Resident engine (sd-server) and LAN sharing",
     "files": ["atelier/engine/sdserver.py", "tests/test_sdserver.py",
               "run-lan.bat", "run-lan.sh"],
     "dirs": []},
    {"name": "PyTorch generation engine",
     "files": ["scripts/setup_torch_engine.py", "setup-torch-engine.bat",
               "README-TORCH.md", "config/models_torch.yaml",
               "atelier/hfaccess.py", "atelier/engine/backends.py",
               "tests/test_torch_engine.py",
               "tests/fixtures/krea2_tensor_names.json"],
     "dirs": ["atelier/torchengine"]},
    {"name": "Retired tools (Outpaint, Splats, VOSR 2.0, Kandinsky VSR, Steppe-Wan)",
     "files": [
         "atelier/engine/outpaint.py",
         "atelier/ui/outpaint_tab.py",
         "tests/test_outpaint_progress.py",
         "atelier/image_splats.py",
         "atelier/engine/image_splats.py",
         "atelier/ui/image_splats_tab.py",
         "scripts/setup_image_splats.py",
         "scripts/tools/run_image_splats.py",
         "tests/test_image_splats.py",
         "tests/verify_image_splats_runtime.py",
         "docs/image-splats.md",
         "atelier/engine/splat.py",
         "scripts/tools/run_colmap.py",
         "tests/test_splat_install.py",
         "atelier/vosr.py",
         "atelier/engine/vosr.py",
         "atelier/ui/vosr_tab.py",
         "scripts/tools/run_vosr.py",
         "tests/test_vosr.py",
         "tests/verify_vosr_runtime.py",
         "tests/fixtures/vosr_headers.json.gz",
         "docs/vosr.md",
         "atelier/vsr2.py",
         "atelier/engine/vsr2.py",
         "atelier/ui/vsr2_tab.py",
         "scripts/tools/run_vsr2.py",
         "tests/test_vsr2.py",
         "atelier/steppe.py",
         "atelier/engine/steppe.py",
         "atelier/ui/steppe_tab.py",
         "scripts/tools/run_steppe.py",
     ],
     "dirs": []},
]

# Dossiers de données à NE JAMAIS toucher.
PROTECTED = {"python", "bin", "models", "loras", "outputs", "userdata", ".git"}

OK, WARN, ERR, INFO = "  [OK] ", "  [!] ", "  [X] ", "  [i] "
_problems = 0


def _warn(msg: str) -> None:
    global _problems
    _problems += 1
    print(WARN + msg)


def _dir_size(p: Path) -> int:
    total = 0
    for f in p.rglob("*"):
        try:
            if f.is_file():
                total += f.stat().st_size
        except OSError:
            pass
    return total


def _human(n: float) -> str:
    """Une taille lisible — en anglais, comme le reste de l'interface.

    Les unités étaient restées françaises (« 4.7 Go »), et le détecteur de
    français ne pouvait pas les voir : il lit les littéraux du code, or celles-
    ci sont assemblées à l'exécution. Troisième copie de la même échelle après
    `inventory` et `storage`, et la troisième à avoir eu le même oubli.
    """
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def _still_in_service(rel: str) -> bool:
    """Ce fichier est-il utilisé par le code ACTUEL ?

    Un nom de fichier peut être repris des mois après le retrait de ce qu'il
    désignait. La table REMOVED_FEATURES ne peut pas le deviner : elle ne
    connaît que des chaînes de caractères. On demande donc au code actuel —
    et un module que quelqu'un importe est vivant, quoi qu'en dise la table.

    C'est un garde-fou, pas une devinette : en cas de doute (fichier hors
    atelier/, analyse impossible), on répond « oui, en service ». Refuser une
    suppression coûte un fichier mort de plus ; l'accepter à tort a coûté une
    application qui ne démarrait plus.
    """
    if not rel.endswith(".py"):
        return False
    path = ROOT / rel
    if not path.is_file():
        return False
    try:
        module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
    except ValueError:
        return True
    if not module.startswith("atelier."):
        # Un script ou un runner : il n'est importé par personne par
        # construction, la table reste seule juge.
        return False
    try:
        return module in _reachable_modules()
    except Exception:  # noqa: BLE001
        return True


def clean_removed_features(purge: bool) -> int:
    """Nettoie ce que les fonctions retirées ont laissé derrière elles.

    Le CODE part sans discussion (c'est le nôtre, et le garder fait tourner de
    l'ancien code par accident) — SAUF s'il est encore utilisé, cf.
    `_still_in_service`. Les DONNÉES sont d'abord CHIFFRÉES et signalées :
    supprimer plusieurs gigaoctets de poids sans prévenir n'est pas à nous de
    le décider. Renvoie l'espace récupérable restant, en octets.
    """
    print("• Removed features (code + the data they left behind)…")
    touched = False
    recoverable = 0
    for feat in REMOVED_FEATURES:
        gone: list[str] = []
        for rel in feat["files"]:
            f = ROOT / rel
            if f.exists():
                if _still_in_service(rel):
                    _warn(f"{rel} is listed as removed but the current code "
                          "uses it: NOT deleted. The name was reused — "
                          "take it out of REMOVED_FEATURES.")
                    continue
                try:
                    f.unlink()
                    gone.append(rel)
                except OSError as exc:
                    _warn(f"impossible de supprimer {rel} : {exc}")
        if gone:
            touched = True
            print(OK + f"{feat['name']}: {len(gone)} code file(s) deleted.")
        for rel in feat["dirs"]:
            d = ROOT / rel
            if not d.is_dir():
                continue
            size = _dir_size(d)
            if size == 0:
                # Dossier vide : aucune donnée en jeu, on peut l'enlever.
                try:
                    shutil.rmtree(d)
                    print(OK + f"{feat['name']}: empty folder {rel}/ deleted.")
                    touched = True
                except OSError:
                    pass
                continue
            if purge:
                shutil.rmtree(d, ignore_errors=True)
                if d.exists():
                    _warn(f"partial deletion: {rel}/")
                else:
                    print(OK + f"{feat['name']}: {rel}/ deleted "
                          f"({_human(size)} reclaimed).")
                    touched = True
            else:
                recoverable += size
                print(INFO + f"{feat['name']} : {rel}/ still holds "
                      f"{_human(size)}.")
    if not touched and recoverable == 0:
        print(OK + "nothing to clean up (clean).")
    return recoverable


def _known_addon_dirs() -> set[str]:
    """Add-ons LÉGITIMES, déduits du code plutôt que recopiés à la main.

    La liste était recopiée à la main et avait déjà pris du retard : `clip` et
    `describe` — le modèle image → prompt, 7,5 Go — étaient signalés comme
    orphelins, donc proposés à la suppression par `--purge`. On énumère
    maintenant les chemins déclarés par tools.py lui-même : ajouter un add-on
    suffit, en retirer un le rend automatiquement orphelin, et il n'y a plus de
    seconde liste à tenir à jour."""
    from atelier import addons
    from atelier.engine import tools
    dirs = [value for name, value in vars(tools).items()
            if name.endswith("_DIR") and isinstance(value, Path)
            and value != tools.TOOLS_DIR]
    out = set(addons.ADDON_NAMES)
    for d in dirs:
        try:
            out.add(d.relative_to(tools.TOOLS_DIR).parts[0])
        except ValueError:
            pass
    return out


def report_orphan_addons(purge: bool) -> int:
    """Dossiers de tools_repo/ ne correspondant à aucun add-on du code actuel."""
    print("• Orphan add-ons (tools_repo/)…")
    try:
        from atelier.engine import tools
        base, known = tools.TOOLS_DIR, _known_addon_dirs()
    except Exception as exc:  # noqa: BLE001
        _warn(f"analyse impossible : {exc}")
        return 0
    if not base.is_dir():
        print(OK + "no add-on installed.")
        return 0
    # Les dossiers déjà nommés dans REMOVED_FEATURES sont traités plus haut :
    # les recompter ici gonflerait le total d'espace récupérable.
    declared = {Path(rel).name for f in REMOVED_FEATURES for rel in f["dirs"]}
    orphans = [d for d in sorted(base.iterdir())
               if d.is_dir() and d.name not in known and d.name not in declared]
    if not orphans:
        print(OK + "no orphan add-on (clean).")
        return 0
    total = 0
    for d in orphans:
        size = _dir_size(d)
        total += size
        print(f"    - {d.name}  ({_human(size)})")
    if purge:
        freed = 0
        for d in orphans:
            sz = _dir_size(d)
            shutil.rmtree(d, ignore_errors=True)
            if not d.exists():
                freed += sz
                print(OK + f"deleted: {d.name}")
            else:
                _warn(f"partial deletion: {d.name}")
        print(OK + f"{_human(freed)} reclaimed.")
        return 0
    print(INFO + f"{len(orphans)} add-on(s) from a previous version = "
          f"{_human(total)} reclaimable.")
    return total


def clean_pycache() -> None:
    print("• Python caches (__pycache__ / .pyc)…")
    skip_dirs = PROTECTED | {"tools_repo", ".venv", "venv", ".cache", "runtime"}
    n = 0
    for p in ROOT.rglob("__pycache__"):
        try:
            rel_parts = p.relative_to(ROOT).parts
        except ValueError:
            continue
        if p.is_dir() and not any(part in skip_dirs for part in rel_parts):
            shutil.rmtree(p, ignore_errors=True)
            n += 1
    stray_pyc = 0
    for ext in ("*.pyc", "*.pyo"):
        for p in ROOT.rglob(ext):
            try:
                rel_parts = p.relative_to(ROOT).parts
            except ValueError:
                continue
            if p.is_file() and not any(part in skip_dirs for part in rel_parts):
                try:
                    p.unlink()
                    stray_pyc += 1
                except OSError:
                    pass
    pytest_cache = ROOT / ".pytest_cache"
    if pytest_cache.is_dir():
        shutil.rmtree(pytest_cache, ignore_errors=True)
        n += 1
    extra = f" and {stray_pyc} stray .pyc/.pyo file(s)" if stray_pyc else ""
    print(OK + f"{n} cache folder(s){extra} purged.")


def _merge_dir(src: Path, dst: Path) -> bool:
    """Move ``src`` into ``dst`` on the same filesystem without overwriting existing files."""
    if not src.is_dir():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        try:
            shutil.move(str(src), str(dst))
            return True
        except OSError:
            return False
    moved = False
    for child in list(src.iterdir()):
        target = dst / child.name
        if target.exists():
            continue
        try:
            shutil.move(str(child), str(target))
            moved = True
        except OSError:
            pass
    try:
        if not any(src.iterdir()):
            src.rmdir()
    except OSError:
        pass
    return moved


def migrate_legacy_caches(root: Path | None = None) -> int:
    """Move legacy in-app caches (tmp/uv-cache, hf_cache/) into .cache/ before tmp cleanup."""
    base = ROOT if root is None else Path(root)
    cache = base / ".cache"
    moved = 0
    for old, new in (
        (base / "tmp" / "uv-cache", cache / "uv"),
        (base / "hf_cache", cache / "huggingface"),
    ):
        if _merge_dir(old, new):
            moved += 1
            print(OK + f"migrated legacy cache {old.relative_to(base)} -> {new.relative_to(base)}.")
    return moved


def _external_cache_candidates(base: Path) -> list[Path]:
    home = Path.home()
    candidates: list[Path] = [
        home / ".cache" / "uv",
        home / ".cache" / "pip",
        home / ".cache" / "huggingface",
        home / ".cache" / "torch",
    ]
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        la = Path(local_app)
        candidates += [la / "uv" / "cache", la / "pip" / "Cache"]
    resolved_base = base.resolve()
    unique: list[Path] = []
    seen: set[Path] = set()
    for p in candidates:
        try:
            rp = p.resolve()
        except OSError:
            continue
        if rp in seen or not rp.is_dir():
            continue
        if rp == resolved_base or resolved_base in rp.parents:
            continue
        seen.add(rp)
        unique.append(rp)
    return unique


def fix_local_caches(root: Path | None = None) -> None:
    """Ensure all caches live inside the app folder and pin local pip configs."""
    from atelier import settings
    base = ROOT if root is None else Path(root)
    print("• Local in-app caches (.cache/, runtime/uv-python, tmp/)…")
    settings.configure_local_caches(root=base, create=True)
    written = settings.sync_local_pip_configs(root=base)
    print(OK + f"all caches pinned inside {base / '.cache'} "
          f"({len(written)} local pip config(s) synced).")
    external = []
    for folder in _external_cache_candidates(base):
        sz = _dir_size(folder)
        if sz >= 10 * 1024 * 1024:
            external.append((folder, sz))
    if external:
        total = sum(sz for _, sz in external)
        print(INFO + f"found {_human(total)} of older external cache(s) outside the app folder "
              "(not deleted automatically in case other apps use them):")
        for folder, sz in external:
            print(f"    - {folder} ({_human(sz)})")


def clean_tmp() -> None:
    print("• Temporary folders (tmp/, .cache/tmp/)…")
    n = 0
    for folder in (ROOT / "tmp", ROOT / ".cache" / "tmp"):
        if folder.is_dir():
            for p in folder.iterdir():
                try:
                    if p.is_dir():
                        shutil.rmtree(p, ignore_errors=True)
                    else:
                        p.unlink()
                    n += 1
                except OSError:
                    pass
    (ROOT / ".cache" / "tmp").mkdir(parents=True, exist_ok=True)
    print(OK + f"{n} temporary item(s) deleted.")


def _prune_empty_dirs(base: Path, *, skip: set[str] | None = None) -> int:
    """Remove empty subdirectories bottom-up without touching ``base`` itself."""
    if not base.is_dir():
        return 0
    skip = skip or set()
    removed = 0
    for dirpath, _dirnames, _filenames in os.walk(base, topdown=False, followlinks=False):
        cur = Path(dirpath)
        if cur == base:
            continue
        try:
            rel_parts = cur.relative_to(base).parts
        except ValueError:
            continue
        if any(part in skip for part in rel_parts):
            continue
        try:
            if not any(cur.iterdir()):
                cur.rmdir()
                removed += 1
        except OSError:
            pass
    return removed


def _prune_dead_json_indexes(userdata_dir: Path) -> int:
    """Drop dead file paths from shared-weights.json and model-downloads.json."""
    import json
    from atelier.fileio import atomic_write_text

    pruned = 0
    # 1. userdata/model-downloads.json: {path_str: metadata}
    downloads = userdata_dir / "model-downloads.json"
    if downloads.is_file():
        try:
            data = json.loads(downloads.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                kept = {k: v for k, v in data.items() if isinstance(k, str) and Path(k).is_file()}
                diff = len(data) - len(kept)
                if diff > 0:
                    atomic_write_text(downloads, json.dumps(kept, ensure_ascii=False))
                    pruned += diff
        except (OSError, ValueError):
            pass

    # 2. userdata/shared-weights.json: {sha256: {path_str: fingerprint}}
    shared = userdata_dir / "shared-weights.json"
    if shared.is_file():
        try:
            data = json.loads(shared.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                cleaned: dict[str, dict] = {}
                diff = 0
                for sha, files in data.items():
                    if not isinstance(files, dict):
                        continue
                    live = {p: fp for p, fp in files.items() if isinstance(p, str) and Path(p).is_file()}
                    diff += len(files) - len(live)
                    if live:
                        cleaned[sha] = live
                if diff > 0:
                    atomic_write_text(shared, json.dumps(cleaned, ensure_ascii=False))
                    pruned += diff
        except (OSError, ValueError):
            pass
    return pruned


def clean_obsolete_artifacts(root: Path | None = None) -> int:
    """Remove safe obsolete leftovers (aborted engine swaps, stale staging files,
    extra update backups, empty folders, and dead metadata index entries).

    Never deletes user models, LoRAs, outputs, settings, or `.engine-previous`
    (needed by rollback-engine.bat).
    """
    base = ROOT if root is None else Path(root)
    print("• Obsolete leftovers (aborted engine/update staging, empty dirs, dead indexes)…")
    removed = 0
    freed = 0

    # 1. Aborted engine update staging/broken/swap folders (keep .engine-previous!)
    for candidate in sorted(base.iterdir()) if base.is_dir() else []:
        name = candidate.name
        if name in {".engine-broken", ".engine-swap"} or name.startswith(".engine-stage-"):
            if candidate.is_dir():
                freed += _dir_size(candidate)
                shutil.rmtree(candidate, ignore_errors=True)
                if not candidate.exists():
                    removed += 1
            elif candidate.is_file():
                try:
                    freed += candidate.stat().st_size
                    candidate.unlink()
                    removed += 1
                except OSError:
                    pass

    # 2. Interrupted atomic-write staging files (*.new in code dirs, .*.tmp in userdata)
    code_skip = PROTECTED | {"tools_repo", ".venv", "venv", ".cache", "runtime", ".update-backup"}
    for p in base.rglob("*.new"):
        try:
            rel_parts = p.relative_to(base).parts
        except ValueError:
            continue
        if p.is_file() and not any(part in code_skip for part in rel_parts):
            try:
                freed += p.stat().st_size
                p.unlink()
                removed += 1
            except OSError:
                pass
    userdata_dir = base / "userdata"
    if userdata_dir.is_dir():
        for p in userdata_dir.glob(".*.tmp"):
            if p.is_file():
                try:
                    freed += p.stat().st_size
                    p.unlink()
                    removed += 1
                except OSError:
                    pass

    # 3. Extra older ZIP update backups (keep the single newest for --rollback)
    backup_dir = base / ".update-backup"
    if backup_dir.is_dir():
        saves = sorted(p for p in backup_dir.iterdir() if p.is_dir())
        for old in saves[:-1]:
            freed += _dir_size(old)
            shutil.rmtree(old, ignore_errors=True)
            if not old.exists():
                removed += 1

    # 4. Empty leftover directories in code, tools_repo, and models (excluding models/custom)
    empty_removed = 0
    for folder, skip in (
        (base / "atelier", {"__pycache__"}),
        (base / "scripts", {"__pycache__"}),
        (base / "tools_repo", {".venv", ".git", "source", "comfy", "models", "model"}),
    ):
        empty_removed += _prune_empty_dirs(folder, skip=skip)
    try:
        from atelier import settings
        models_dir = settings.MODELS_DIR if root is None else base / "models"
    except Exception:  # noqa: BLE001
        models_dir = base / "models"
    empty_removed += _prune_empty_dirs(models_dir, skip={"custom", ".cache"})

    # 5. Dead paths inside userdata JSON weight indexes
    pruned_entries = _prune_dead_json_indexes(userdata_dir)

    parts = []
    if removed:
        parts.append(f"{removed} leftover artifact(s) ({_human(freed)})")
    if empty_removed:
        parts.append(f"{empty_removed} empty folder(s)")
    if pruned_entries:
        parts.append(f"{pruned_entries} stale index entry/entries")
    if parts:
        print(OK + "cleaned " + ", ".join(parts) + ".")
    else:
        print(OK + "no obsolete leftovers (clean).")
    return removed + empty_removed + pruned_entries


def _expected_model_dirs() -> set[str]:
    """Model directories used by the current generation and tool catalog."""
    from atelier import addons, h3_video, kandinsky_sr, ltx_video, registry, settings, taesd
    prefs = settings.load_prefs()
    repos: set[str] = set()
    for m in registry.load_base_models(prefs):
        repos.update(registry.model_repos(m))
    up = registry.upscaler_config().get("repo")
    if up:
        repos.add(up)
    for entry in registry.modern_upscaler_files():
        if isinstance(entry, dict) and entry.get("repo"):
            repos.add(entry["repo"])
    repos.update(spec.repo for spec in taesd.SPECS.values())
    # Native sd.cpp Kandinsky ImageSR 2.0 GGUF Q8_0 & Flash 2B weights.
    repos.add(kandinsky_sr.GGUF_REPO)
    repos.add(kandinsky_sr.FLASH_REPO)
    repos.add(kandinsky_sr.FLASH_GGUF_REPO)
    repos.add(kandinsky_sr.TAEF1_REPO)
    # LTX-2.5 22B Video + Audio (100% ungated Unsloth GGUF + Rootport Gemma 4 12B).
    repos.add(ltx_video.UNSLOTH_REPO)
    repos.add(ltx_video.ENCODER_REPO)
    # MiniMax H3 Video & HyperFlow Flash weights + learned 3D upscaler.
    for table in (h3_video.DIFFUSION_VARIANTS, h3_video.ENCODER_VARIANTS,
                  h3_video.VIDEO_VAE_VARIANTS, h3_video.HIRES_UPSCALER_VARIANTS,
                  h3_video.ADAPTER_VARIANTS):
        for entry in table.values():
            if entry is not None and entry.repo:
                repos.add(entry.repo)
    if h3_video.AUDIO_VAE.repo:
        repos.add(h3_video.AUDIO_VAE.repo)
    # Krea 2 PixelHead (Zero-VAE decoder for ComfyUI backend).
    if addons.KREA2_PIXELHEAD_REPO:
        repos.add(addons.KREA2_PIXELHEAD_REPO)
    # Installés depuis l'onglet 3D, hors du catalogue des modèles d'image.
    return {settings.model_repo_dir(r).name for r in repos if r} | {"trellis"}


def _path_size(p: Path) -> int:
    if p.is_dir():
        return _dir_size(p)
    try:
        return p.stat().st_size if p.is_file() else 0
    except OSError:
        return 0


def _collect_obsolete_files(root: Path | None = None) -> list[tuple[Path, str]]:
    """Find obsolete replaced weights and aborted downloads that can be reclaimed."""
    base = ROOT if root is None else Path(root)
    try:
        from atelier import settings
        models_dir = settings.MODELS_DIR if root is None else base / "models"
        lora_dir = settings.LORA_DIR if root is None else base / "loras"
    except Exception:  # noqa: BLE001
        models_dir = base / "models"
        lora_dir = base / "loras"
    tools_dir = base / "tools_repo"

    found: list[tuple[Path, str]] = []
    seen: set[Path] = set()

    def add(path: Path, reason: str) -> None:
        try:
            rp = path.resolve()
        except OSError:
            rp = path
        if rp in seen or not path.exists():
            return
        seen.add(rp)
        found.append((path, reason))

    # 1. Replaced Toolkit weights: briaai/RMBG-1.4 -> ZhengPeng7/BiRefNet
    bg_model = tools_dir / "bg" / "model"
    if bg_model.is_dir():
        has_rmbg = any((bg_model / name).exists() for name in ("briarmbg.py", "MyConfig.py"))
        has_birefnet = (bg_model / "birefnet.py").is_file()
        if has_rmbg and not has_birefnet:
            add(bg_model, "obsolete RMBG-1.4 weights (replaced by BiRefNet)")
        elif has_rmbg and has_birefnet:
            for name in ("briarmbg.py", "MyConfig.py", "pytorch_model.bin", "model.pth"):
                if (bg_model / name).is_file():
                    add(bg_model / name, "leftover RMBG-1.4 file (replaced by BiRefNet)")

    # 2. Replaced Toolkit weights: Depth-Anything-V2 -> Depth Anything 3 (DA3-SMALL)
    depth_dir = tools_dir / "depth"
    depth_model = depth_dir / "model"
    if depth_model.is_dir():
        has_v2 = (depth_model / "preprocessor_config.json").is_file()
        has_da3 = (depth_dir / "source").is_dir()
        if has_v2 and not has_da3:
            add(depth_model, "obsolete Depth Anything V2 weights (replaced by Depth Anything 3)")
        elif has_v2 and has_da3:
            add(depth_model / "preprocessor_config.json",
                "leftover Depth Anything V2 config (replaced by Depth Anything 3)")

    # 3. Superseded Kromoss weights — ONLY when the newer OPD-priming replacement is already present
    kromoss_lora_dir = lora_dir / "kromoss-dmd2"
    new_kromoss_lora = kromoss_lora_dir / "experimental" / "opd-priming-8-steps-dmd2-lora_cfg-static.safetensors"
    old_kromoss_lora = kromoss_lora_dir / "8-steps-dmd2-lora.safetensors"
    if new_kromoss_lora.is_file() and new_kromoss_lora.stat().st_size > 0 and old_kromoss_lora.is_file():
        add(old_kromoss_lora, "superseded Kromoss DMD2 LoRA (OPD-priming already installed)")

    kromoss_diff = models_dir / "lodestones__Kromoss" / "diffusion_models"
    for old_name, new_name in (
        ("kromoss_int8_convrot.safetensors", "kromoss_int8_convrot_OPD-priming.safetensors"),
        ("kromoss_bf16.safetensors", "kromoss_bf16_OPD-priming.safetensors"),
    ):
        old_p = kromoss_diff / old_name
        new_p = kromoss_diff / new_name
        if new_p.is_file() and new_p.stat().st_size > 0 and old_p.is_file():
            add(old_p, f"superseded Kromoss checkpoint ({new_name} already installed)")

    # 4. Aborted / incomplete downloads (*.part, *.incomplete, .*.shared)
    #    Note: keep .metadata/.lock inside .cache/huggingface/download/ (used by model_updates).
    skip_walk = {".venv", ".git", "source", "comfy", "__pycache__", "python", "offload"}
    for scan_root in (models_dir, tools_dir, lora_dir):
        if not scan_root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(scan_root, followlinks=False):
            dirnames[:] = [d for d in dirnames if d not in skip_walk]
            cur = Path(dirpath)
            in_hf_dl = cur.name == "download" and ".cache" in cur.parts
            for name in filenames:
                p = cur / name
                if name.endswith(".incomplete"):
                    add(p, "incomplete download")
                elif not in_hf_dl and (name.endswith(".part") or (name.startswith(".") and name.endswith(".shared"))):
                    add(p, "aborted partial download")
    return found


def report_obsolete_files(purge: bool, root: Path | None = None) -> int:
    """Detect (and optionally purge) obsolete replaced weights and incomplete downloads."""
    print("• Obsolete weights & incomplete downloads…")
    base = ROOT if root is None else Path(root)
    items = _collect_obsolete_files(root=root)
    if not items:
        print(OK + "no obsolete weight or incomplete download (clean).")
        return 0
    total = 0
    for path, reason in items:
        size = _path_size(path)
        total += size
        try:
            label = str(path.relative_to(base))
        except ValueError:
            label = str(path)
        if path.is_dir():
            label += "/"
        print(f"    - {label}  ({_human(size)}) — {reason}")
    if purge:
        freed = 0
        for path, _reason in items:
            sz = _path_size(path)
            try:
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    path.unlink(missing_ok=True)
            except OSError:
                pass
            if not path.exists():
                freed += sz
                print(OK + f"deleted: {path.name}")
            else:
                _warn(f"partial deletion: {path.name}")
        print(OK + f"{_human(freed)} reclaimed.")
        return 0
    print(INFO + f"{len(items)} obsolete item(s) = {_human(total)} reclaimable.")
    return total


def report_orphan_models(prune: bool) -> int:
    print("• Orphan models (folders the catalog no longer references)…")
    try:
        from atelier import settings
        models_dir = settings.MODELS_DIR
        expected = _expected_model_dirs()
    except Exception as exc:  # noqa: BLE001
        _warn(f"analyse impossible : {exc}")
        return 0
    if not models_dir.is_dir():
        print(OK + "no models/ folder.")
        return 0
    orphans = [d for d in sorted(models_dir.iterdir())
               if d.is_dir() and d.name != "custom" and d.name not in expected]
    if not orphans:
        print(OK + "no orphan model (clean).")
        return 0
    total = 0
    for d in orphans:
        size = _dir_size(d)
        total += size
        print(f"    - {d.name}  ({_human(size)})")
    if prune:
        freed = 0
        for d in orphans:
            sz = _dir_size(d)
            shutil.rmtree(d, ignore_errors=True)
            if not d.exists():
                freed += sz
                print(OK + f"deleted: {d.name}")
            else:
                _warn(f"partial deletion: {d.name}")
        print(OK + f"{_human(freed)} reclaimed.")
        return 0
    print(INFO + f"{len(orphans)} orphan folder(s) = "
          f"{_human(total)} reclaimable.")
    return total


def compile_check() -> None:
    print("• Compilation (syntax)…")
    import compileall
    ok = True
    for target in ("atelier", "scripts"):
        ok &= compileall.compile_dir(str(ROOT / target), quiet=1, force=True)
    ok &= compileall.compile_file(str(ROOT / "app.py"), quiet=1, force=True)
    if ok:
        print(OK + "all the Python code compiles.")
    else:
        global _problems
        _problems += 1
        print(ERR + "syntax error(s) above — an incomplete update?")


def check_catalog() -> None:
    print("• Model catalog (config/models.yaml)…")
    try:
        import yaml
        cat = yaml.safe_load((ROOT / "config" / "models.yaml")
                             .read_text(encoding="utf-8")) or {}
        models = [m.get("id") for m in cat.get("base_models", [])]
        print(OK + f"valid YAML — models: {', '.join(models) or '(none)'}.")
    except Exception as exc:  # noqa: BLE001
        _warn(f"models.yaml is unreadable: {exc}")


def check_deps() -> None:
    print("• Python dependencies…")
    missing = []
    for mod in ("gradio", "yaml", "PIL", "requests", "huggingface_hub"):
        try:
            __import__(mod)
        except Exception:  # noqa: BLE001
            missing.append(mod)
    if missing:
        _warn(f"missing: {', '.join(missing)} → run install.bat again "
              "(or install.sh).")
    else:
        print(OK + "present.")
    check_gradio_major()
    check_diffusers()


# Version de Gradio sous laquelle l'application est écrite. Une 5.x installée
# ne « manque » pas — elle est là, elle s'importe, et elle plante à la
# construction de la première image sur un argument inconnu. C'est le genre de
# panne qu'on veut voir NOMMÉE ici plutôt qu'à travers un TypeError.
GRADIO_MAJOR = 6


def check_gradio_major() -> None:
    print("• Gradio version…")
    try:
        import gradio
    except Exception as exc:  # noqa: BLE001
        _warn(f"gradio introuvable : {exc}")
        return
    version = getattr(gradio, "__version__", "0")
    try:
        major = int(str(version).split(".")[0])
    except ValueError:
        _warn(f"version illisible : {version}")
        return
    if major < GRADIO_MAJOR:
        _warn(f"gradio {version} installed — the application asks for "
              f"{GRADIO_MAJOR}.x.")
        _warn("  The image components will refuse `buttons=` and the "
              "interface will not build.")
        _warn("  Fix: run install.bat again (or `pip install -U -r "
              "requirements.txt`).")
    elif major > GRADIO_MAJOR:
        _warn(f"gradio {version} installed, the application is written for "
              f"{GRADIO_MAJOR}.x — worth checking.")
    else:
        print(OK + f"gradio {version}.")


def check_diffusers() -> None:
    """Cohérence des paquets PARTAGÉS par les add-ons PyTorch.

    Tous vivent dans le même Python : un add-on installé avec une contrainte
    plus large écrase la version dont un autre a besoin, et la casse ne se voit
    qu'au premier usage de l'autre — sous forme d'une erreur illisible à
    l'import. On vérifie donc chaque paquet épinglé par l'installeur.
    """
    print("• Packages shared by the PyTorch add-ons…")
    try:
        sys.path.insert(0, str(ROOT / "scripts"))
        from setup_tools import _PINS
    except Exception:  # noqa: BLE001
        print(OK + "cannot be checked (the installer is missing).")
        return

    import importlib.metadata as md
    checked = bad = 0
    for name, spec in sorted(_PINS.items()):
        try:
            got = md.version(name)
        except Exception:  # noqa: BLE001
            continue                      # paquet absent = add-on non installé
        checked += 1
        if not _spec_ok(got, spec):
            bad += 1
            _warn(f"{name} {got} installed — expected “{spec}”.")
    if not checked:
        print(OK + "no PyTorch add-on installed.")
    elif bad:
        _warn("  One add-on changed a version out from under the others.")
        _warn("  Fix: run that add-on's installer again (Toolkit → Install); "
              "it puts the right versions back.")
    else:
        print(OK + f"{checked} paquet(s) conforme(s).")


def _spec_ok(version: str, spec: str) -> bool:
    """Version conforme à un spec pip simple (« ==x », « >=a,<b »).

    Comparaison numérique par composants : « 1.26.4 » < « 2 » proprement, sans
    dépendre de packaging (absent du Python embarqué minimal).
    """
    def key(v: str):
        out = []
        for part in v.split("."):
            num = "".join(c for c in part if c.isdigit())
            out.append(int(num) if num else 0)
        return tuple(out)

    if "==" in spec:
        return version == spec.split("==")[-1].strip()
    for clause in spec.split(","):
        clause = clause.strip()
        for op in (">=", "<=", "!=", "<", ">"):
            if op in clause:
                bound = clause.split(op, 1)[1].strip()
                # retire un eventuel prefixe de nom de paquet
                bound = bound.split()[0] if bound else bound
                a, b = key(version), key(bound)
                a, b = a + (0,) * (len(b) - len(a)), b + (0,) * (len(a) - len(b))
                ok = {">=": a >= b, "<=": a <= b, "<": a < b,
                      ">": a > b, "!=": a != b}[op]
                if not ok:
                    return False
                break
    return True


# --------------------------------------------------------------------------- #
#  CAPACITÉS ATTENDUES DU MOTEUR
#
#  Le dépôt et le binaire sd-cli se mettent à jour SÉPARÉMENT : copier le code
#  par-dessus l'ancien ne touche pas à bin/. Une fonction de l'application peut
#  donc réclamer une option que le moteur installé ne connaît pas encore, et
#  l'utilisateur ne le découvre qu'au moment où ça casse.
#
#  On liste donc ici ce dont le code a réellement besoin. Chaque entrée dit
#  quelle FONCTION dépend de quelle option : un « --hires manquant » ne parle à
#  personne, « l'onglet HD ne marchera pas » si.
# --------------------------------------------------------------------------- #
ENGINE_FEATURES = [
    {"option": "--hires", "needed_by": "the “🚀 HD” tab",
     "blocking": True},
    {"option": "--upscale-tile-size",
     "needed_by": "seam-free ESRGAN upscaling", "blocking": False},
    {"option": "--max-vram",
     "needed_by": "segmented execution (HD on a tight card)",
     "blocking": False},
    {"option": "--diffusion-conv-direct",
     "needed_by": "direct convolution (Settings)", "blocking": False},
    {"option": "--preview", "needed_by": "the live preview",
     "blocking": False},
]


def check_engine(update: bool) -> bool:
    """Contrôle les options et, si demandé, compare la release installée."""
    print("• stable-diffusion.cpp engine (sd-cli)…")
    try:
        from atelier import settings
        from atelier.engine import sdcpp
        sd = settings.find_sd_cli()
    except Exception as exc:  # noqa: BLE001
        _warn(f"cannot check: {exc}")
        return False

    if sd is None:
        # Pas de « --variant cuda » en dur : sur Mac ce serait un mauvais
        # conseil (il n'existe que des builds Metal). get_sdcpp déduit seul.
        if update:
            print(INFO + "binaire absent → installation…")
            return not _run_get_sdcpp()
        _warn("sd-cli binary not found → update.bat (or install.bat)")
        return True
    print(OK + f"found: {sd}")

    opts = sdcpp.supported_options(sd)
    if not opts:
        if update:
            print(INFO + "sd-cli -h does not respond; reinstalling the engine…")
            return not _run_get_sdcpp(force=True)
        _warn("the binary does not answer “-h”: its capabilities cannot be "
              "checked. If it does not start either, reinstall it "
              "(update.bat).")
        return True

    missing = [f for f in ENGINE_FEATURES if f["option"] not in opts]
    if not missing:
        print(OK + f"{len(ENGINE_FEATURES)} expected capability/capabilities present.")
    else:
        for f in missing:
            line = f"{f['option']} absent → {f['needed_by']} will not work."
            if f["blocking"] and not update:
                _warn(line)
            else:
                print(INFO + line)
    if update:
        # Qwen 2.1 et d'autres modèles arrivent parfois sans nouvelle option
        # dans sd-cli -h : les capacités ne donnent PAS la version du moteur.
        if missing:
            print(INFO + "repairing the engine with the latest official release…")
            return not _run_get_sdcpp(force=True)
        print(INFO + "checking the latest official engine release…")
        return not _run_get_sdcpp(update=True)
    if not missing:
        return False
    print(INFO + "The engine is older than the code. To bring it in line:")
    print("        update.bat   (./update.sh on Linux/Mac)")
    return True


def _run_downloader(script: str, args: list, label: str) -> bool:
    """Lance un téléchargeur de scripts/ dans CE Python. True si ça a réussi.

    Sous-processus plutôt qu'import, et c'est délibéré : ces scripts sont faits
    pour être des PROGRAMMES — ils appellent `sys.exit` — et un échec de
    téléchargement ne doit pas emporter la maintenance avec lui. Le réseau
    tombe ; le reste des vérifications, lui, a encore quelque chose à dire.

    Un seul corps pour les deux moteurs : ils se récupèrent de la même façon,
    et deux copies de ces vingt lignes finiraient par diverger sur la gestion
    d'erreur — exactement comme les deux constructeurs de ligne de commande
    l'avaient fait avant qu'on les réunisse.
    """
    import subprocess
    cmd = [sys.executable, str(ROOT / "scripts" / script), *args]
    print(INFO + "$ " + " ".join(cmd))
    try:
        code = subprocess.call(cmd, cwd=str(ROOT))
    except OSError as exc:
        _warn(f"could not be started: {exc}")
        return False
    if code == 0:
        print(OK + f"{label} installed/updated.")
        return True
    _warn(f"the {label} update failed (code {code}). Network? Try again.")
    return False


def _run_get_sdcpp(force: bool = False, update: bool = False) -> bool:
    # Le cache d'options est indexé sur (chemin, mtime, taille) : un nouveau
    # binaire produit une clé différente, donc la relecture est automatique.
    args = ["--force"] if force else ["--update"] if update else []
    return _run_downloader("get_sdcpp.py", args,
                           "the sd.cpp engine")


def check_trellis(update: bool) -> bool:
    """Le moteur 3D. Renvoie True si une mise à jour reste à faire.

    Il n'est PAS installé par défaut, et il ne doit pas l'être ici. Le binaire
    seul est petit, mais il ne sert à rien sans ses poids — 16 Go que personne
    n'a demandés en lançant une mise à jour. Donc : on ne touche à trellis que
    s'il est DÉJÀ là. Absent, on le dit en une ligne et on passe.

    Et seulement le BINAIRE (`--binary`). Les poids changent rarement, ils
    pèsent le prix d'une soirée de téléchargement, et le bouton d'installation
    de l'onglet « Image → 3D » est l'endroit qui en parle correctement.
    """
    print("• trellis.cpp engine (3D)…")
    try:
        from atelier.engine import trellis
    except Exception as exc:  # noqa: BLE001
        _warn(f"cannot check: {exc}")
        return False
    server = trellis.find_server()
    if server is None:
        print(INFO + "not installed — nothing to update. The “🧰 Tools → "
                     "🧊 Image → 3D” tab installs it (engine + ~16 GB of "
                     "weights).")
        return False
    print(OK + f"found: {server}")
    if update:
        print(INFO + "updating the 3D engine (binary only, not the weights)…")
        return not _run_downloader("get_trellis.py", ["--binary", "--update"],
                                   "the trellis.cpp engine")
    return True


def _module_map() -> dict[str, "Path"]:
    """Nom de module -> fichier, pour tout atelier/."""
    def module_of(path: Path) -> str:
        rel = path.relative_to(ROOT).with_suffix("")
        parts = [x for x in rel.parts if x != "__init__"]
        return ".".join(parts)

    return {module_of(x): x for x in (ROOT / "atelier").rglob("*.py")}


def _imports_of(path: "Path") -> set[str]:
    """Modules cités par les imports de ce fichier (relatifs résolus)."""
    import ast
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return set()
    rel = path.relative_to(ROOT).with_suffix("")
    parts = [x for x in rel.parts if x != "__init__"]
    module = ".".join(parts)
    # Le paquet CONTENANT le fichier — et un __init__.py est contenu par son
    # propre paquet, pas par celui du dessus. Sans cette distinction,
    # « from . import sdserver » écrit dans atelier/engine/__init__.py
    # résolvait vers « atelier.sdserver », qui n'existe pas : le module
    # importé passait pour orphelin, et le garde-fou de suppression pour
    # inutile. Exactement le module qu'on venait d'effacer par erreur.
    if path == ROOT / "app.py":
        pkg = ""
    elif path.name == "__init__.py":
        pkg = module
    else:
        pkg = module.rsplit(".", 1)[0]
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:                       # import relatif
                up = pkg.split(".")
                base = ".".join(up[:len(up) - node.level + 1]
                                + ([base] if base else []))
            found.add(base)
            found.update(f"{base}.{a.name}" for a in node.names)
    return found


_REACHABLE: "set[str] | None" = None


def _reachable_modules() -> set[str]:
    """Modules de atelier/ réellement atteints depuis les points d'entrée.

    Le calcul sert deux fois — signaler les orphelins, et protéger un fichier
    dont le nom a été repris — donc il est fait une seule fois.

    RGLOB sur scripts/, pas glob : les runners d'outils vivent dans
    scripts/tools/ et sont eux aussi des points d'entrée. Les oublier faisait
    passer pour orphelin tout module importé uniquement par eux — un faux
    positif qui pousse à supprimer du code vivant, soit exactement l'inverse
    du but.
    """
    global _REACHABLE
    if _REACHABLE is not None:
        return _REACHABLE
    files = _module_map()
    seen: set[str] = set()
    queue = [ROOT / "app.py"] + sorted((ROOT / "scripts").rglob("*.py"))
    while queue:
        path = queue.pop()
        for name in _imports_of(path):
            if name in seen or name not in files:
                continue
            seen.add(name)
            # Importer « atelier.ui.generate_tab » importe forcément le paquet
            # « atelier.ui » : sans ça, chaque __init__.py serait signalé
            # orphelin alors qu'il est la condition de tous ses modules.
            #
            # Et le paquet est EMPILÉ, pas seulement marqué : un __init__.py
            # contient du code, donc des imports. Le marquer « vu » sans le
            # lire faisait dépendre le résultat de l'ordre de parcours — si le
            # paquet était rencontré comme parent avant d'être rencontré comme
            # import, ses propres imports n'étaient jamais suivis. C'est ce qui
            # rendait `atelier.engine.sdserver` invisible : il n'est importé
            # que depuis `atelier/engine/__init__.py`.
            parts = name.split(".")
            for i in range(1, len(parts)):
                parent = ".".join(parts[:i])
                if parent not in seen:
                    seen.add(parent)
                    if parent in files:
                        queue.append(files[parent])
            queue.append(files[name])
    _REACHABLE = seen
    return seen


def check_orphan_modules() -> None:
    """Modules Python de atelier/ que plus RIEN n'importe.

    Complément générique à REMOVED_FEATURES : celle-ci ne connaît que les
    fonctions qu'on a pensé à y déclarer. Ici on part de app.py et des scripts,
    on suit les imports, et tout module de atelier/ jamais atteint est un reste
    d'une version précédente — quelle qu'elle soit, déclarée ou non.
    """
    print("• Orphan Python modules (nothing imports them any more)…")
    files = _module_map()
    seen = _reachable_modules()
    orphans = sorted(m for m in files if m not in seen and m != "atelier")
    if not orphans:
        print(OK + "no orphan module (clean).")
        return
    for m in orphans:
        print(f"    - {files[m].relative_to(ROOT)}")
    _warn(f"{len(orphans)} module(s) nothing imports — probably leftovers "
          "from a previous version. Check before deleting: a dynamically "
          "loaded module would show up here wrongly.")


USAGE = """Maintenance — Turbo Slop Generator 3000

This script has no launcher of its own any more: `update.bat` runs it, and
`update.bat --clean` runs only it.

  update.bat                        everything, in order: code, cleanup,
                                    sd.cpp engine, 3D engine
  update.bat --clean                this script, measuring first and asking
                                    before it deletes anything

Called directly (python scripts/maintenance.py …):

  --update-engine                   bring the sd-cli engine in line with the code
  --update-trellis                  same for the 3D engine, if it is installed
  --purge                           delete the data of removed features, and
                                    the orphans — WITHOUT asking
  --ask-purge                       like --purge, but MEASURES first, shows the
                                    total, and asks
  --all                             purge + both engines
  (no argument, at a terminal)      asks: 1 update, 2 clean, 3 both, 0 check

This script downloads no code — only the engines.
Never touches models/custom/, loras/, outputs/, userdata/, python/.
"""


def check_install_complete() -> None:
    """Des fichiers de l'application ont-ils disparu depuis la mise à jour ?

    C'est le diagnostic qui manquait le jour où un module s'est volatilisé :
    l'application ne démarrait plus, avec un ImportError qui nommait le module
    mais pas la cause. Le manifeste de `update.bat` sait exactement ce qui
    devrait être là.
    """
    print("• Installation integrity…")
    try:
        sys.path.insert(0, str(ROOT / "scripts"))
        from update_app import MANIFEST, missing_files
    except Exception as exc:  # noqa: BLE001
        print(INFO + f"cannot be checked ({exc}).")
        return
    if not MANIFEST.is_file():
        print(INFO + "never updated by update.bat — nothing to compare.")
        return
    missing = missing_files()
    if not missing:
        print(OK + "every file from the last update is there.")
        return
    for rel in missing[:10]:
        print(f"    - {rel}")
    if len(missing) > 10:
        print(f"    … and {len(missing) - 10} more")
    _warn(f"{len(missing)} application file(s) have gone missing. "
          "Run update.bat: it will put them back.")


MENU = """What do you want to do?

  1  Update   — bring the engines (sd.cpp, and 3D if installed) in line
  2  Clean    — delete what removed features and orphans left behind
  3  Both
  0  Just check — the default: measures, deletes nothing

Your choice [0]: """


def ask_choice(read=input) -> tuple[bool, bool]:
    """(nettoyer, mettre à jour le moteur), demandé plutôt que deviné.

    Le menu n'existe que sans argument : les options en ligne de commande
    restent la référence, et un script qui appelle celui-ci ne doit jamais se
    retrouver bloqué sur une question.

    Tout ce qui n'est pas reconnu vaut « juste vérifier ». C'est le choix sûr,
    et c'est celui qu'on veut par défaut quand quelqu'un tape au hasard ou
    ferme la fenêtre.
    """
    print(MENU, end="", flush=True)
    try:
        answer = (read() or "").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return False, False
    return {"1": (False, True), "2": (True, False),
            "3": (True, True)}.get(answer, (False, False))


def confirm_purge(total: int, read=input) -> bool:
    """Le garde-fou du choix 2 : on MONTRE avant de supprimer.

    Le script mesure d'abord, annonce le total, et ne supprime qu'ensuite.
    C'est toute la différence entre un nettoyage et une perte : plusieurs
    gigaoctets peuvent partir ici, et certains ne se retéléchargent qu'à
    travers une acceptation de licence.
    """
    if total <= 0:
        print(OK + "nothing to reclaim — nothing was deleted.")
        return False
    print("-" * 60)
    print(f"💾 {_human(total)} can be freed. This DELETES the files listed "
          "above.")
    print("   models/custom/, loras/, outputs/, userdata/ are never touched.")
    try:
        answer = (read("   Delete them? [y/N]: ") or "").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in ("y", "yes", "o", "oui")


class Plan(NamedTuple):
    """Ce que cette exécution va faire. Nommé, pas positionnel.

    C'était un quadruplet, et il a gagné un cinquième membre le jour où le
    moteur 3D est entré dans la liste. Un appelant qui déballe cinq booléens
    dans le bon ordre n'est pas relisible — et se trompe en silence quand
    l'ordre change.
    """
    purge: bool
    update_engine: bool
    update_trellis: bool
    prune_models: bool
    deferred: bool


def parse_args(argv: list, ask=None) -> "Plan":
    """Ce que la ligne de commande demande, décidé en un seul endroit.

    Sortie de `main` pour être LISIBLE d'un test : c'est ici que se décide si
    plusieurs gigaoctets partent sans un mot ou après une question, et cette
    décision-là ne doit pas se vérifier en relisant le code.

    Trois façons de demander une suppression, et elles ne se valent pas :

      · `--purge` / `--all` — tapée à la main : celui qui l'a écrite a décidé,
        on supprime directement ;
      · le MENU (sans argument, devant un terminal) — on MESURE d'abord, on
        montre le total, on demande ;
      · `--ask-purge` — ce que `update.bat` enchaîne. Une mise à jour ne peut
        pas décider toute seule d'effacer plusieurs gigaoctets, ni les laisser
        traîner sans le dire : même traitement en deux temps que le menu. Sans
        terminal (sortie redirigée, tâche planifiée), `confirm_purge` reçoit
        un EOF et répond non — le total reste affiché, rien n'est supprimé.

    `--prune-models` est conservé comme alias historique (il ne visait que les
    modèles).
    """
    everything = "--all" in argv
    ask_purge = "--ask-purge" in argv
    purge = everything or "--purge" in argv or ask_purge
    update_engine = everything or "--update-engine" in argv
    update_trellis = everything or "--update-trellis" in argv
    prune_models = purge or "--prune-models" in argv
    #  Menu SEULEMENT sans argument et devant un vrai terminal. Un appel
    #  automatisé — ou une sortie redirigée — ne doit jamais rester bloqué
    #  sur une question que personne ne lira : `ask` vaut alors None.
    asked = False
    if len(argv) == 1 and ask is not None:
        purge, update_engine = ask()
        #  « Update » au menu veut dire LES moteurs. Les distinguer là
        #  poserait une question de plus à quelqu'un qui, la plupart du temps,
        #  n'a même pas installé le second.
        update_trellis = update_engine
        prune_models = purge
        asked = True
    deferred = purge and (asked or ask_purge)
    if deferred:
        purge = prune_models = False
    return Plan(purge, update_engine, update_trellis, prune_models, deferred)


def main() -> int:
    if "--help" in sys.argv or "-h" in sys.argv:
        print(USAGE)
        return 0
    interactive = sys.stdin is not None and sys.stdin.isatty()
    plan = parse_args(sys.argv, ask=ask_choice if interactive else None)
    purge, update_engine = plan.purge, plan.update_engine
    update_trellis, prune_models = plan.update_trellis, plan.prune_models
    deferred_purge = plan.deferred
    print("=" * 60)
    print("  Maintenance — Turbo Slop Generator 3000")
    modes = []
    if purge:
        modes.append("deleting what removed features left behind")
    elif deferred_purge:
        modes.append("measuring the leftovers, then asking before deleting")
    if update_engine or update_trellis:
        modes.append("engine update")
    if modes:
        print("  (" + " + ".join(modes) + ")")
    print("=" * 60)
    recoverable = clean_removed_features(purge)
    clean_pycache()
    migrate_legacy_caches()
    clean_tmp()
    clean_obsolete_artifacts()
    fix_local_caches()
    check_catalog()
    recoverable += report_orphan_addons(purge)
    recoverable += report_orphan_models(prune_models)
    recoverable += report_obsolete_files(purge)
    check_orphan_modules()
    check_install_complete()

    if deferred_purge:
        if confirm_purge(recoverable):
            print("-" * 60)
            freed = clean_removed_features(True)
            freed += report_orphan_addons(True)
            freed += report_orphan_models(True)
            freed += report_obsolete_files(True)
            clean_obsolete_artifacts()
            recoverable = 0
        else:
            print(INFO + "nothing deleted.")

    compile_check()
    check_deps()
    #  Les moteurs EN DERNIER, et les deux à la suite. Ils dépendent du code
    #  qu'on vient de vérifier — c'est lui qui dit quelles options sd-cli doit
    #  connaître — et leur téléchargement est la seule étape qui touche au
    #  réseau. La placer au bout veut dire que tout ce qui pouvait être dit
    #  hors ligne a déjà été dit quand la connexion lâche.
    engine_stale = check_engine(update_engine)
    trellis_stale = check_trellis(update_trellis)
    if "--check-models" in sys.argv:
        print("• Installed model updates (metadata only)…")
        try:
            from atelier.model_updates import check
            check()
        except Exception as exc:
            print(WARN + f"model check unavailable: {exc}; retry update.bat --models.")
    print("-" * 60)
    if recoverable > 0:
        # Un chiffre global, puis la commande exacte : c'est tout ce qu'il faut
        # pour décider, sans avoir à additionner les lignes soi-même.
        print(f"💾 {_human(recoverable)} reclaimable (obsolete files, replaced "
              "weights, or leftovers from removed features).")
        print("   To reclaim it:  update.bat --clean   (or update.bat --purge "
              "without prompt)")
    stale = ((engine_stale and not update_engine)
             or (trellis_stale and not update_trellis))
    if stale:
        print("🔧 An engine is behind the code.")
        print("   To bring everything in line at once:  update.bat")
    if recoverable > 0 or stale:
        print("-" * 60)
    if _problems == 0:
        print("✅ Everything is clean and checked. You can run run.bat.")
    else:
        print(f"⚠️  Finished with {_problems} point(s) needing attention "
              "above (see the [!]/[X] lines).")
    print("=" * 60)
    return 0 if _problems == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
