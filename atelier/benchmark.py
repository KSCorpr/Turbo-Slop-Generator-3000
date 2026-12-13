"""Banc d'essai reproductible des placements GPU et des variantes Krea 2."""
from __future__ import annotations

import copy
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import diagnostics, hardware, registry, settings
from .engine import generate


BENCHMARK_SEED = 424242
BENCHMARK_PROMPT = (
    "editorial photograph of a red enamel coffee maker on a blue workbench, "
    "soft window light, legible label TEST 42, realistic materials")


@dataclass(frozen=True)
class Placement:
    key: str
    label: str
    prefs_patch: dict


def _selected_gpu(prefs: dict, gpus: tuple[hardware.Gpu, ...]) -> hardware.Gpu | None:
    return hardware.select_gpu(gpus, settings.preferred_gpu_index(prefs))


def placement_candidates(prefs: dict | None = None,
                         gpus: tuple[hardware.Gpu, ...] | None = None
                         ) -> list[Placement]:
    """Single-card strategies, plus explicit secondary-card experiments."""
    prefs = prefs or settings.load_prefs()
    gpus = gpus if gpus is not None else hardware.detect_gpus()
    main = _selected_gpu(prefs, gpus)
    if main is None:
        return []
    base_flags = hardware.auto_profile(main.index).flags()
    base_flags["vae_tiling"] = True
    staged = {**base_flags, "offload_to_cpu": True,
              "clip_on_cpu": False, "vae_on_cpu": False}
    resident = {**base_flags, "offload_to_cpu": False,
                "clip_on_cpu": False, "vae_on_cpu": False}
    common = {"auto_optimize": False, "gpu_index": main.index,
              "auto_fit": False, "split_mode": "layer"}
    out = [
        Placement(
            "single-staged", f"{main.name} alone · weights in RAM",
            {**common, "encoder_gpu_index": None, "params_backend": "",
             "flags": staged}),
        # Auto-fit refuse de planifier dès qu'une affectation explicite est
        # donnée — `--backend` comme `--params-backend`, et les raccourcis
        # `--clip-on-cpu` / `--offload-to-cpu` en sont, l'amont les traduit en
        # affectations. Un profil « auto-fit » qui les laisserait passer
        # mesurerait donc le placement d'à côté en croyant mesurer celui-ci.
        # D'où la résidence vide ET les raccourcis explicitement éteints.
        Placement(
            "single-autofit", f"{main.name} alone · placement left to sd.cpp",
            {**common, "auto_fit": True, "encoder_gpu_index": None,
             "params_backend": "",
             "flags": {**base_flags, "offload_to_cpu": False,
                       "clip_on_cpu": False, "vae_on_cpu": False,
                       "vae_tiling": True}}),
    ]
    secondary = next((g for g in gpus if g.index != main.index), None)
    if secondary is not None:
        mapping = (f"diffusion=cuda{main.index},vae=cuda{main.index},"
                   f"te=cuda{secondary.index}")
        # `encoder_placement_forced` : la génération ordinaire refuse de faire
        # CALCULER l'encodeur sur une carte sans tensor cores. Ici c'est
        # justement ce qu'on veut mesurer — sans ce drapeau, le banc d'essai
        # exécuterait deux fois le même scénario et conclurait « aucune
        # différence ».
        out.extend([
            Placement(
                "dual-resident",
                f"{main.name} diffusion · {secondary.name} resident encoder",
                {**common, "encoder_gpu_index": secondary.index,
                 "encoder_placement_forced": True,
                 "params_backend": mapping, "flags": resident}),
            Placement(
                "dual-staged",
                f"{main.name} diffusion · {secondary.name} calcul · poids en RAM",
                {**common, "encoder_gpu_index": secondary.index,
                 "encoder_placement_forced": True,
                 "params_backend": "*=cpu", "flags": staged}),
        ])
    return out


def _merge_prefs(base: dict, patch: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in patch.items():
        if key == "flags" and isinstance(value, dict):
            merged["flags"] = {**merged.get("flags", {}), **value}
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _benchmark_prefs(base: dict, patch: dict) -> dict:
    merged = _merge_prefs(base, patch)
    # Time each placement as requested. A retry in another mode would
    # produce a misleading time and could make a failing profile win.
    merged["_benchmark"] = True
    merged["_benchmark_auto_quant"] = base.get("system_mode") == "auto"
    merged["encoder_placement_forced"] = patch.get("encoder_placement_forced", False)
    merged["system_mode"] = patch.get("system_mode", "manual")
    merged["cache_mode"] = ""
    merged["cache_option"] = ""
    merged["cache_by_model"] = {}
    merged["stream_layers"] = False
    return merged


def _monitor_peak(stop: threading.Event, peak: dict[int, float]) -> None:
    while not stop.wait(0.2):
        for idx, used in hardware.used_vram_gb().items():
            peak[idx] = max(peak.get(idx, 0.0), used)


class Cancelled(RuntimeError):
    """Le test a été interrompu à la demande de l'utilisateur."""


# Un tir de chauffe JETÉ, puis N tirs mesurés. Le premier tir d'un profil lit
# ~9 Go de GGUF sur un disque froid ; les suivants tapent le cache du système.
# Sans chauffe, c'est le PREMIER profil testé qui est pénalisé, pas le plus
# lent — et le classement dit alors dans quel ordre on a lancé les tests.
WARMUP_RUNS = 1
MEASURED_RUNS = 3


def _one_run(model_id: str, prefs: dict, defaults: dict,
             log: Callable[[str], None] | None) -> tuple[float, list, dict]:
    """Un tir chronométré, avec le pic VRAM observé pendant CE tir."""
    # La ligne de base est relevée AVANT le tir et retranchée ensuite : ce qui
    # nous intéresse est ce que le tir consomme, pas ce que le bureau occupait
    # déjà. Sans ça, deux machines identiques donnent des chiffres différents
    # selon ce qui tourne à côté.
    baseline = hardware.used_vram_gb()
    peak = dict(baseline)
    stop = threading.Event()
    watcher = threading.Thread(target=_monitor_peak, args=(stop, peak), daemon=True)
    watcher.start()
    started = time.perf_counter()
    try:
        outputs = generate.generate(
            model_id=model_id, prompt=BENCHMARK_PROMPT, negative="",
            steps=int(defaults.get("benchmark_steps") or
                      (8 if model_id == "qwen-image-2.1-turbo" else
                       min(4, int(defaults.get("steps", 4))))),
            cfg_scale=float(defaults.get("cfg_scale", 1.0)),
            width=prefs.get("_benchmark_size", 512), height=prefs.get("_benchmark_size", 512),
            seed=BENCHMARK_SEED, batch_count=1,
            sampler=defaults.get("sampler", "euler"),
            schedule=defaults.get("scheduler", "auto"),
            flow_shift=float(defaults.get("flow_shift", 0.0) or 0.0),
            save_prompt=False, prefs_override=prefs, log=log)
        elapsed = time.perf_counter() - started
    finally:
        stop.set()
        watcher.join(timeout=1)
    delta = {idx: round(max(0.0, used - baseline.get(idx, 0.0)), 2)
             for idx, used in peak.items()}
    return elapsed, outputs, delta


def _run_case(model_id: str, prefs: dict, label: str,
              log: Callable[[str], None] | None = None,
              cancel: Callable[[], bool] | None = None) -> dict:
    model = registry.get_base_model(model_id, prefs)
    if model is None:
        return {"label": label, "ok": False, "error": f"Unknown model: {model_id}"}
    if model.defaults.get("requires_reference"):
        return {"label": label, "ok": False,
                "error": "This text-to-image benchmark requires a generation model; choose Fibo 2.0 Dev."}
    if not registry.model_is_ready(model):
        missing = [c.role for c in registry.missing_components(model)]
        return {"label": label, "ok": False,
                "error": "Missing files: " + ", ".join(missing)}
    d = model.defaults
    started = time.perf_counter()
    times: list[float] = []
    outputs: list = []
    peak: dict[int, float] = {}
    total = WARMUP_RUNS + MEASURED_RUNS
    try:
        for i in range(1, total + 1):
            if cancel and cancel():
                raise Cancelled("test interrompu")
            kind = "chauffe" if i <= WARMUP_RUNS else f"mesure {i - WARMUP_RUNS}"
            if log:
                log(f"[benchmark] {label} — {kind} ({i}/{total})")
            elapsed, outs, delta = _one_run(model_id, prefs, d, log)
            if not outs or not all(Path(p).is_file() for p in outs):
                raise RuntimeError("The engine produced no image.")
            if i <= WARMUP_RUNS:
                continue
            times.append(elapsed)
            outputs = [str(p) for p in outs]
            for idx, val in delta.items():
                peak[idx] = max(peak.get(idx, 0.0), val)
        # MÉDIANE et non moyenne : un ralentissement ponctuel (le système qui
        # fait autre chose) déplace la moyenne, pas la médiane.
        times.sort()
        median = times[len(times) // 2]
        if log:
            log(f"[benchmark] {label} — median {median:.2f} s "
                f"(min {times[0]:.2f} · max {times[-1]:.2f})")
        return {"label": label, "ok": True, "seconds": round(median, 3),
                "runs_seconds": [round(x, 3) for x in times],
                "spread_seconds": round(times[-1] - times[0], 3),
                "peak_vram_gb_over_baseline": peak,
                "outputs": outputs}
    except Cancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        return {"label": label, "ok": False,
                "seconds": round(time.perf_counter() - started, 3),
                "runs_seconds": [round(x, 3) for x in times],
                "peak_vram_gb_over_baseline": peak, "error": str(exc)}


def _pick_model(prefs: dict) -> str | None:
    models = {m.id: m for m in registry.load_base_models(prefs)
              if not m.defaults.get("requires_reference")}
    for wanted in ("flux2-klein-4b", "krea2-turbo", "flux2-klein-9b"):
        model = models.get(wanted)
        if model and registry.model_is_ready(model):
            return wanted
    return next((m.id for m in models.values() if registry.model_is_ready(m)), None)


def _write_report(prefix: str, payload: dict) -> Path:
    settings.ensure_dirs()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest = settings.OUTPUT_DIR / f"{prefix}-{stamp}.json"
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    return dest


def _winner(results: list[dict]) -> dict | None:
    """Le plus rapide — mais SEULEMENT si l'écart dépasse le bruit mesuré.

    Chaque profil rapporte sa dispersion (max - min sur les tirs mesurés). Si
    deux profils sont séparés par moins que ça, les départager serait tirer à
    pile ou face avec l'air sérieux. On garde alors le premier de la liste,
    c'est-à-dire le plus simple : `placement_candidates` les range du plus sûr
    au plus exotique.
    """
    ok = [r for r in results if r.get("ok") and r.get("eligible", True)]
    if not ok:
        return None
    best = min(ok, key=lambda r: r["seconds"])
    # A slow, unstable third candidate must not decide a two-way comparison.
    return next(r for r in ok if r["seconds"] - best["seconds"] <= max(
        best.get("spread_seconds", 0.0), r.get("spread_seconds", 0.0)))


def _measurement_modes(base: dict, include_pascal: bool) -> list[Placement]:
    cards = hardware.detect_gpus()
    main = _selected_gpu(base, cards)
    if main is None:
        return []
    modes = placement_candidates(base, cards)
    if base.get("system_mode") == "auto":
        # Match the catalog resolved by Auto, including per-model encoder
        # defaults. A saved manual quality setting must not change the test.
        quant, _ = registry.effective_quants(base)
        for mode in modes:
            mode.prefs_patch.update(quant=quant, enc_quant=None, max_vram="auto",
                                    stream_layers=False, conv_direct_diffusion=False,
                                    conv_direct_vae=False)
        modes.insert(0, Placement(
            "automatic", f"{main.name} · automatic per-model placement",
            {"system_mode": "auto", "auto_optimize": True, "auto_gpu_index": base.get("auto_gpu_index")}))
    elif base.get("params_backend") == "diffusion=cuda0,vae=cuda0,te=cpu" and not base.get("auto_fit"):
        # Also compare the current single-card Home / Office preset.
        modes.insert(0, Placement(
            "single-hybrid", f"{main.name} · image on GPU, text weights in RAM",
            {"system_mode": "manual", "auto_optimize": False,
             "gpu_index": main.index, "encoder_gpu_index": None, "auto_fit": False,
             "params_backend": base["params_backend"],
             "flags": {**base.get("flags", {}), "clip_on_cpu": False,
                       "offload_to_cpu": False, "vae_on_cpu": False}}))
    for mode in modes:
        if mode.key != "automatic":
            mode.prefs_patch.update(system_mode="manual", stream_layers=False)
    if not include_pascal:
        modes = [m for m in modes if not generate.encoder_gpu_too_slow(
            m.prefs_patch.get("encoder_gpu_index"), main.index)]
    return modes


def run_hardware_benchmark(model_id: str | None = None,
                           log: Callable[[str], None] | None = None,
                           cancel: Callable[[], bool] | None = None, *,
                           size: int = 1024, include_pascal: bool = False) -> Path:
    base = settings.load_prefs()
    if size not in (512, 1024, 1536):
        raise ValueError("Choose a supported benchmark size.")
    if base.get("generation_backend") == "comfyui":
        raise RuntimeError("Choose sd.cpp to measure sd.cpp placement. ComfyUI manages its own GPU memory.")
    selected = model_id or _pick_model(base)
    if not selected:
        raise RuntimeError("No model installed: download Krea 2 Turbo or Flux.2.")
    modes = _measurement_modes(base, include_pascal)
    if not modes:
        raise RuntimeError("No NVIDIA GPU detected.")
    results = []
    for mode in modes:
        prefs = _benchmark_prefs(base, mode.prefs_patch)
        prefs["_benchmark_size"] = size
        result = _run_case(selected, prefs, mode.label, log, cancel)
        slow = generate.encoder_gpu_too_slow(prefs.get("encoder_gpu_index"), prefs.get("gpu_index"))
        result.update({"key": mode.key, "prefs_patch": mode.prefs_patch,
                       "eligible": mode.key == "automatic" or not slow})
        if log and not result["ok"]:
            log(f"[benchmark] {mode.label} failed: {result['error']}")
        results.append(result)
    winner = _winner(results)
    payload = {
        "schema": 3, "kind": "hardware-placement", "seed": BENCHMARK_SEED,
        "requested_size": [size, size],
        "main_gpu_index": settings.generation_gpu_index(base),
        "model_id": selected, "system": diagnostics.system_report(),
        "warmup_runs": WARMUP_RUNS, "measured_runs": MEASURED_RUNS,
        "results": results,
        "recommended_mode": winner.get("key") if winner else None,
        "recommended_prefs_patch": winner.get("prefs_patch") if winner else None,
    }
    return _write_report("hardware-benchmark", payload)


def apply_recommendation(report_path: str | Path) -> str:
    data = json.loads(Path(report_path).read_text(encoding="utf-8"))
    patch = data.get("recommended_prefs_patch")
    if not isinstance(patch, dict) or not patch:
        raise RuntimeError("This report holds no valid profile to apply.")
    if data.get("schema") == 3:
        winner = next((r for r in data["results"] if r["key"] == data.get("recommended_mode")), None)
        if not (winner and winner.get("ok") and winner.get("eligible") and winner.get("prefs_patch") == patch):
            raise RuntimeError("The recommended placement did not finish a valid measurement.")
        prev = {g["index"]: g["name"] for g in data["system"]["gpus"]}
        current = {g.index: g.name for g in hardware.detect_gpus()}
        if prev != current or settings.generation_gpu_index(settings.load_prefs()) != data["main_gpu_index"]:
            raise RuntimeError("The GPU selection has changed. Rerun the measurement on this machine.")
    prefs = _merge_prefs(settings.load_prefs(), patch)
    prefs["system_mode"] = patch.get("system_mode", "manual")
    prefs.pop("encoder_placement_forced", None)
    settings.save_prefs(prefs)
    return str(data.get("recommended_mode") or "measured profile")
