"""Catalogue de modèles : chargement du catalogue, résolution des fichiers,
statut de téléchargement, et recommandations selon le matériel.
"""
from __future__ import annotations

import fnmatch
import re
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from . import hardware, quant, settings


@dataclass(frozen=True)
class ComponentVariant:
    repo: str
    template: str
    label: str


@dataclass
class Component:
    role: str            # diffusion | vae | text_encoder | tokenizer | ...
    repo: str
    template: str        # ex "*-{quant}.gguf" ou "vae/*.safetensors"
    quant: str | None    # quant résolu si le motif contient un token, sinon None
    # Composant facultatif (ex. mmproj vision pour l'édition Krea 2) : téléchargé
    # avec le modèle, mais son absence ne rend PAS le modèle « non prêt ».
    optional: bool = False
    source_template: str | None = None  # motif de toutes les variantes GGUF
    selectable: tuple[str, ...] = ()    # choix explicites non GGUF autorisés
    alternatives: tuple[ComponentVariant, ...] = ()  # inclut le choix par défaut
    catalog_repo: str | None = None
    catalog_template: str | None = None

    @property
    def token(self) -> str | None:
        if "{quant}" in self.template:
            return "{quant}"
        if "{enc_quant}" in self.template:
            return "{enc_quant}"
        return None

    def requested(self) -> str:
        """Nom/motif exact souhaité (token remplacé par le quant choisi)."""
        if self.token and self.quant:
            return self.template.replace(self.token, self.quant)
        return self.template

    def base_glob(self) -> str:
        """Motif quant-agnostique (token remplacé par *) pour le repli."""
        template = self.source_template or self.template
        return template.replace("{quant}", "*").replace("{enc_quant}", "*")


@dataclass
class BaseModel:
    id: str
    name: str
    family: str
    tags: list[str]
    description: str
    components: list[Component]
    defaults: dict[str, Any]
    vram_min_gb: float
    presets: list[dict] = None  # type: ignore[assignment]


@lru_cache(maxsize=4)
def _parse_catalog(path: Path, mtime_ns: int, size: int) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    by_id = {m["id"]: m for m in raw.get("base_models", []) if isinstance(m, dict) and "id" in m}
    return raw, by_id


def _raw_catalog() -> dict[str, Any]:
    path = settings.CONFIG_DIR / "models.yaml"
    st = path.stat()
    return _parse_catalog(path, st.st_mtime_ns, st.st_size)[0]


def _raw_models_by_id() -> dict[str, dict[str, Any]]:
    path = settings.CONFIG_DIR / "models.yaml"
    st = path.stat()
    return _parse_catalog(path, st.st_mtime_ns, st.st_size)[1]


def _catalog() -> dict[str, Any]:
    """Le catalogue, sans le relire du disque à chaque appel.

    Il est lu par presque tous les constructeurs de widgets, donc des dizaines
    de fois au démarrage. La date et la taille du fichier font partie de la
    clé : le modifier à la main pendant que l'app tourne reste pris en compte.

    La COPIE n'est pas une précaution de style : les appelants modifient les
    `defaults` et les `presets` qu'ils reçoivent, et sans elle ces écritures
    empoisonneraient l'entrée mise en cache pour tout le monde.
    """
    return deepcopy(_raw_catalog())


def effective_quants(prefs: dict[str, Any]) -> tuple[str, str]:
    """(quant diffusion, quant encodeur) après prise en compte des préférences."""
    if prefs.get("system_mode") == "auto":
        prof = hardware.biased_profile(prefs.get("hardware_bias", "balanced"),
                                       settings.generation_gpu_index(prefs))
        return prof.quant, prof.enc_quant
    prof = hardware.auto_profile(prefs.get("gpu_index"))
    q_diff = prefs.get("quant") or prof.quant
    q_enc = prefs.get("enc_quant") or prof.enc_quant
    return q_diff, q_enc


def _build_base_model(m: dict[str, Any], prefs: dict[str, Any],
                      q_diff: str, q_enc: str) -> BaseModel:
    comps: list[Component] = []
    saved_files = prefs.get("model_files") or {}
    overrides = (saved_files.get(m["id"], {})
                 if isinstance(saved_files, dict) else {})
    if not isinstance(overrides, dict):
        overrides = {}
    for role, spec in (m.get("sources") or {}).items():
        template = source_template = spec["match"]
        repo = spec["repo"]
        alternatives = tuple(
            ComponentVariant(s["repo"], s["match"], s.get("label", s["match"]))
            for s in [spec, *spec["alternatives"]]
        ) if spec.get("alternatives") else ()
        if "{enc_quant}" in template:
            q = q_enc
            # Some large encoders have a model-specific default. Explicit
            # manual/global or per-model weight choices still take priority.
            if prefs.get("system_mode") == "auto" or not prefs.get("enc_quant"):
                q = spec.get("auto_quant") or q
        elif "{quant}" in template:
            # `quant_bias` : ce modèle est-il plus petit (ou plus gros) que
            # ce que l'échelle VRAM suppose ? Voir quant.shift().
            q = quant.shift(q_diff, int(spec.get("quant_bias") or 0))
            if (prefs.get("system_mode") == "auto" or not prefs.get("quant")
                    or prefs.get("_benchmark_auto_quant")):
                q = spec.get("auto_quant_map", {}).get(q, q)
        else:
            q = None
        if q is not None:
            q = spec.get("quant_map", {}).get(q, q)
        # Une sélection précise prime sur le profil matériel. On vérifie
        # qu'elle reste dans le motif du composant ou une variante approuvée :
        # le fichier peut aussi avoir disparu d'un catalogue distant.
        selected = overrides.get(role)
        selectable = tuple(spec.get("selectable") or ())
        variant = next((v for v in alternatives if v.template == selected), None)
        valid_gguf = (q is not None
                      and isinstance(selected, str)
                      and selected.lower().endswith(".gguf")
                      and fnmatch.fnmatch(
                          selected, template.replace("{quant}", "*")
                                            .replace("{enc_quant}", "*")))
        if (isinstance(selected, str)
                and not selected.startswith("/") and "\\" not in selected
                and ".." not in selected.split("/")
                and (valid_gguf or selected in selectable or variant)):
            template, q = selected, None
            if variant:
                repo, source_template = variant.repo, variant.template
        comps.append(Component(role, repo, template, q,
                               optional=bool(spec.get("optional")),
                               source_template=source_template,
                               selectable=selectable,
                               alternatives=alternatives,
                               catalog_repo=spec["repo"],
                               catalog_template=spec["match"]))
    return BaseModel(
        id=m["id"], name=m["name"], family=m["family"],
        tags=list(m.get("tags", [])), description=(m.get("description") or "").strip(),
        components=comps, defaults=deepcopy(m.get("defaults", {})),
        vram_min_gb=float(m.get("vram_min_gb", 0)),
        presets=deepcopy(m.get("presets", [])),
    )


def load_base_models(prefs: dict[str, Any]) -> list[BaseModel]:
    """Tous les modèles du catalogue.

    Ce lecteur a porté un filtre `kind` le temps qu'un modèle VIDÉO habite le
    catalogue : il empêchait Wan 2.2 d'être proposé là où on attend un modèle
    d'image — passe HD, outpaint, ADetailer, banc de mesure. La vidéo est
    retirée, le catalogue est de nouveau homogène, et un filtre à une seule
    valeur possible n'est plus un garde-fou : c'est du code que personne ne
    relit et que le premier ajout contredira.
    """
    q_diff, q_enc = effective_quants(prefs)
    return [_build_base_model(m, prefs, q_diff, q_enc)
            for m in _raw_catalog().get("base_models", [])]


def get_base_model(model_id: str, prefs: dict[str, Any]) -> BaseModel | None:
    raw = _raw_models_by_id().get(model_id)
    if raw is None:
        return None
    q_diff, q_enc = effective_quants(prefs)
    return _build_base_model(raw, prefs, q_diff, q_enc)


def model_repos(model: BaseModel) -> set[str]:
    """Tous les dépôts approuvés, même si une autre variante est sélectionnée."""
    return {c.repo for c in model.components} | {
        v.repo for c in model.components for v in c.alternatives}


def upscaler_config() -> dict[str, Any]:
    return deepcopy(_raw_catalog().get("upscalers", {}) or {})


def upscalers_dir() -> Path:
    return settings.model_repo_dir(upscaler_config().get("repo", "upscalers"))


# Extensions d'upscaler acceptées. sd.cpp charge « la plupart des .pth
# directement » (README de wbruna/upscalers-sdcpp-gguf) : se limiter au GGUF
# nous coupait de tout le catalogue OpenModelDB — en particulier des modèles
# dédiés au dessin au trait, BD et manga, qui n'existent souvent qu'en .pth.
# Le GGUF reste préférable (chargement plus rapide, pas de pickle à exécuter).
UPSCALER_EXT = (".gguf", ".pth", ".safetensors")

# Mots-clés de nom de fichier trahissant un modèle entraîné pour le DESSIN.
# L'ESRGAN générique (photo) lisse les aplats et pose des halos sur les traits ;
# ces modèles-là préservent les contours nets.
_DRAWING_HINTS = ("anime", "manga", "cartoon", "toon", "comic", "animation",
                  "line", "illust", "digimanga", "yandere", "ani_")


def list_upscalers() -> list[str]:
    """Noms des fichiers d'upscaler déjà présents (triés)."""
    d = upscalers_dir()
    if not d.exists():
        return []
    return sorted(p.name for p in d.iterdir()
                  if p.suffix.lower() in UPSCALER_EXT)


def is_drawing_upscaler(name: str) -> bool:
    low = (name or "").lower()
    return any(k in low for k in _DRAWING_HINTS)


def upscaler_engine(name: str) -> str:
    """Quel moteur sait lire CE fichier : "sdcpp" ou "spandrel".

    sd.cpp n'implémente qu'UNE architecture de super-résolution, RRDBNet
    (ESRGAN, 2018) — vérifié dans `src/model/upscaler/esrgan.hpp`. Tout ce qui
    n'est pas ça (DAT, SPAN, PLKSR, ATD, HAT…) ne se charge tout simplement
    pas, et c'est la vraie raison pour laquelle le catalogue historique n'a
    qu'une seule famille de modèles.

    La règle est l'extension, pas une sonde : le GGUF est le format que sd.cpp
    s'est vu confier, le reste part chez spandrel qui, lui, lit l'en-tête et
    reconnaît l'architecture exacte — ESRGAN compris. Rien n'est donc perdu.
    """
    return "sdcpp" if Path(name or "").suffix.lower() == ".gguf" else "spandrel"


def upscaler_choices() -> list[tuple[str, str]]:
    """(libellé, nom de fichier) — modèles DESSIN d'abord, et étiquetés.

    Le tri alphabétique brut mettait « 2x-ESRGAN » (photo, générique) en tête :
    sur une planche de BD c'est le pire choix possible, et rien ne l'indiquait.
    L'architecture est annoncée aussi : c'est elle qui décide du halo sur les
    traits, pas le nom du modèle.
    """
    names = list_upscalers()
    draw = [n for n in names if is_drawing_upscaler(n)]
    photo = [n for n in names if n not in draw]

    def label(n: str, icon: str, kind: str) -> tuple[str, str]:
        modern = " · modern" if upscaler_engine(n) == "spandrel" else ""
        return (f"{icon} {n}  — {kind}{modern}", n)

    return ([label(n, "🎨", "drawing / anime") for n in draw]
            + [label(n, "📷", "photo / general") for n in photo])


# Modèles de dessin préférés, du meilleur au moins bon, pour le pré-agrandissement
# de l'upscale créatif. RealESRGAN anime 6B est la référence du domaine et il est
# en ×4 (donc utilisable jusqu'à ×4 sans repasser par une interpolation).
_DRAWING_PREFERRED = ("realesrgan_x4plus_anime_6b", "smbss_2x_rrdb_animation")


def drawing_upscaler() -> str | None:
    """Meilleur upscaler DESSIN installé, ou None s'il n'y en a aucun.

    Sert au préréglage « illustration » : sur du trait, un ESRGAN entraîné pour
    la photo lisse les aplats et pose des halos, et Lanczos interpole. Seul un
    modèle dessin agrandit proprement."""
    names = list_upscalers()
    for want in _DRAWING_PREFERRED:
        for n in names:
            if Path(n).stem.lower() == want:
                return n
    return next((n for n in names if is_drawing_upscaler(n)), None)


# Facteur natif d'un upscaler, lu dans son nom de fichier (« 4x_… », « …_x4plus »,
# « 2xPSNR »…). Utilisé pour savoir combien de passes appliquer avant d'atteindre
# la cible : sortir EN DESSOUS de la cible oblige à ré-agrandir en Lanczos, ce
# qui réintroduit exactement le flou qu'on cherchait à éviter.
_FACTOR_RE = re.compile(r"(?<![0-9a-z])([2348])\s*x(?![0-9])|(?<![0-9])x\s*([2348])(?![0-9])")


def upscaler_factor(name: str, default: int = 4) -> int:
    m = _FACTOR_RE.search(Path(name or "").stem.lower())
    if not m:
        return default
    return int(m.group(1) or m.group(2))


def default_upscaler() -> str | None:
    """Présélection : un modèle dessin s'il y en a un, sinon le premier."""
    names = list_upscalers()
    if not names:
        return None
    return next((n for n in names if is_drawing_upscaler(n)), names[0])


def upscaler_path(name: str) -> Path | None:
    if not name:
        return None
    p = upscalers_dir() / name
    return p if p.is_file() else None


def modern_upscaler_files() -> list[dict]:
    """Entrées du catalogue « modern_upscalers » (repo, file, arch, note)."""
    cfg = _raw_catalog().get("modern_upscalers") or {}
    return deepcopy(list(cfg.get("files") or []))


def modern_upscalers_ready() -> bool:
    """Au moins un agrandisseur moderne présent sur le disque."""
    installed = set(list_upscalers())
    return any(e.get("file") in installed for e in modern_upscaler_files())


def upscalers_ready() -> bool:
    return bool(list_upscalers())


# --------------------------------------------------------------------------- #
#  Résolution des chemins locaux + statut
# --------------------------------------------------------------------------- #
def _match(files: list[Path], repo_dir: Path, pattern: str) -> list[Path]:
    out = []
    for p in files:
        rel = p.relative_to(repo_dir).as_posix()
        if fnmatch.fnmatch(p.name, pattern) or fnmatch.fnmatch(rel, pattern):
            out.append(p)
    return out


def _visible_files(repo_dir: Path) -> list[Path]:
    import os
    out: list[Path] = []
    for folder, dirs, files in os.walk(repo_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        folder_path = Path(folder)
        for name in files:
            if name.startswith("."):
                continue
            p = folder_path / name
            if p.is_file():
                out.append(p)
    return out


def resolve_component_path(comp: Component) -> Path | None:
    """Cherche sur le disque le fichier correspondant au composant. None si absent."""
    repo_dir = settings.model_repo_dir(comp.repo)
    if not repo_dir.exists():
        return None

    requested = comp.requested()
    exact = repo_dir / requested
    if "*" not in requested and exact.is_file():
        return exact

    files = _visible_files(repo_dir)

    # 1) correspondance directe sur le motif demandé
    direct = _match(files, repo_dir, requested)
    if direct:
        return min(direct, key=lambda p: len(p.relative_to(repo_dir).as_posix()))

    # 2) repli quant-tolérant : tout fichier du même motif de base, quant le + proche
    if comp.token:
        cands = _match(files, repo_dir, comp.base_glob())
        cands = [c for c in cands if "mmproj" not in c.name.lower()] or cands
        if cands and comp.quant:
            chosen = quant.best([c.name for c in cands], comp.quant)
            return next((c for c in cands if c.name == chosen), cands[0])
        if cands:
            return cands[0]
    return None


def model_is_ready(model: BaseModel) -> bool:
    return all(resolve_component_path(c) is not None
               for c in model.components if not c.optional)


def missing_components(model: BaseModel) -> list[Component]:
    return [c for c in model.components
            if not c.optional and resolve_component_path(c) is None]


def delete_model(model: BaseModel, prefs: dict[str, Any]) -> list[str]:
    """Supprime les fichiers téléchargés de ce modèle, SANS toucher aux fichiers
    partagés avec un autre modèle (encodeur/VAE communs).
    Retourne la liste des fichiers supprimés."""
    mine = {resolve_component_path(c) for c in model.components}
    mine.discard(None)
    # Fichiers utilisés par les AUTRES modèles : à préserver.
    shared: set = set()
    for other in load_base_models(prefs):
        if other.id == model.id:
            continue
        for c in other.components:
            p = resolve_component_path(c)
            if p:
                shared.add(p)

    deleted: list[str] = []
    repo_dirs: set[Path] = set()
    for p in mine - shared:
        try:
            repo_dirs.add(p.parent)
            p.unlink()
            deleted.append(p.name)
        except OSError:
            pass
    # Nettoie les dossiers devenus vides (y compris parents type split_files/).
    for d in sorted(repo_dirs, key=lambda x: len(str(x)), reverse=True):
        cur = d
        while cur != settings.MODELS_DIR and cur.is_dir():
            try:
                next(cur.iterdir())
                break  # pas vide
            except StopIteration:
                parent = cur.parent
                try:
                    cur.rmdir()
                except OSError:
                    break
                cur = parent
    return deleted


# --------------------------------------------------------------------------- #
#  Recommandations selon le matériel
# --------------------------------------------------------------------------- #
def recommend(prefs: dict[str, Any], models: list[BaseModel] | None = None) -> dict[str, list[str]]:
    """Retourne {model_id: [étiquettes de reco]} pour guider l'artiste."""
    prof = hardware.auto_profile(settings.generation_gpu_index(prefs))
    vram = prof.gpu.vram_gb if prof.gpu else 0.0
    out: dict[str, list[str]] = {}
    from .i18n import t
    for m in (models if models is not None else load_base_models(prefs)):
        labels: list[str] = []
        if vram and vram >= m.vram_min_gb:
            labels.append(t("✅ suits your card"))
        elif vram:
            labels.append(t("⚠️ {min} GB recommended (you: {vram})").format(
                min=f"{m.vram_min_gb:.0f}", vram=f"{vram:.0f}"))
        out[m.id] = labels
    return out
