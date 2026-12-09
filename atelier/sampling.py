"""Échantillonneurs et schedulers : la liste ET ce qu'il faut en penser.

Pourquoi une documentation par MODÈLE plutôt qu'un glossaire neutre : sur les
modèles DISTILLÉS, la moitié du menu est inutile, et pas un peu —
structurellement. Trois propriétés vérifiées dans le moteur l'expliquent, et
elles suffisent à classer tout le reste :

1. **Ce sont des modèles de FLOW MATCHING.** sd.cpp les fait tourner en
   `FLUX_FLOW_PRED` / `FluxFlowDenoiser` (Krea 2 avec un flow shift de 1,15).
   Les schedulers Karras et Exponential ont été conçus pour la diffusion EDM à
   prédiction d'epsilon : leur répartition de sigmas n'a pas le même sens ici.

2. **Ils sont DISTILLÉS à CFG 1.0.** Il n'y a donc aucun guidage à corriger, ce
   qui vide de leur objet toute la famille « CFG++ ». Et le prompt négatif est
   ignoré, quel que soit l'échantillonneur.

3. **Ils tournent en TRÈS PEU DE PAS** — 4 pour Flux.2 Klein, 8 pour Krea 2
   Turbo. Deux conséquences : les méthodes ANCESTRALES réinjectent du bruit à
   chaque pas et n'ont pas le temps de reconverger ; les méthodes MULTI-PAS
   doivent d'abord accumuler un historique d'évaluations, qui n'existe presque
   pas sur un budget aussi court.

Ces verdicts sont donc RAISONNÉS à partir des propriétés des modèles, pas tirés
d'un banc d'essai. Ils disent où porter ses essais, pas ce que vous allez
préférer : sur du rendu, l'œil tranche mieux qu'un principe.
"""
from __future__ import annotations

from . import i18n

# Niveaux de recommandation, du meilleur au pire.
BEST, OK, MEH, BAD = "best", "ok", "meh", "bad"

_MARK = {BEST: "⭐", OK: "", MEH: "△", BAD: "⚠️"}
_VERDICT = {
    BEST: "**Recommended** for this model.",
    OK: "Usable, with no clear advantage here.",
    MEH: "Poorly suited to this model.",
    BAD: "**Discouraged** with this model.",
}

# clé -> (libellé, résumé, avantage, inconvénient, {famille: niveau})
#
# `flux2` = Flux.2 Klein (4 pas) · `krea2` = Krea 2 Turbo (8 pas)
# Ces deux familles sont en FLOW_PRED côté
# sd.cpp et distillés à CFG 1.0 : les mêmes familles de samplers tombent.
SAMPLERS: dict[str, tuple] = {
    "euler": (
        "Euler",
        "The baseline method: one step, one evaluation, no added noise.",
        "Predictable, reproducible, and the only one with nothing to “catch "
        "up” when steps are scarce. It is the default on every one of our "
        "models.",
        "No refinement: over MANY steps other methods beat it — but that is "
        "not the regime we are in.",
        {"flux2": BEST, "krea2": BEST}),
    "euler_a": (
        "Euler Ancestral",
        "Euler plus a fresh injection of noise at every step.",
        "On non-distilled models with many steps, it adds variety and "
        "micro-detail.",
        "The injected noise then has to be reconverged, which takes a "
        "comfortable step budget. Too short: a soft or noisy render. And no "
        "two renders are ever alike.",
        {"flux2": BAD, "krea2": BAD}),
    "heun": (
        "Heun",
        "Euler with a correction: two evaluations per step.",
        "A more accurate trajectory per step.",
        "**Twice as slow** for the same step count. When steps are scarce, "
        "that budget is better spent on extra Euler steps.",
        {"flux2": MEH, "krea2": OK}),
    "dpm2": (
        "DPM2",
        "A second-order method, two evaluations per step.",
        "Good per-step accuracy on classic models.",
        "The same doubled cost as Heun; it takes enough steps for the gain to "
        "show.",
        {"flux2": MEH, "krea2": MEH}),
    "dpm++2s_a": (
        "DPM++ 2S Ancestral",
        "Second order, single-step memory, with ancestral noise.",
        "Well regarded on SD1.5/SDXL at 20-30 steps.",
        "It stacks the two flaws that matter here: doubled cost AND "
        "unreconverged ancestral noise.",
        {"flux2": BAD, "krea2": BAD}),
    "dpm++2m": (
        "DPM++ 2M",
        "Multistep: it reuses the previous evaluation instead of computing a new one.",
        "The best quality/time ratio of the lot… from about fifteen steps up.",
        "Its history only exists after the 2nd step: on a very short run, a "
        "good part of it happens without one.",
        {"flux2": MEH, "krea2": OK}),
    "dpm++2mv2": (
        "DPM++ 2M v2",
        "A DPM++ 2M variant with a revised step computation.",
        "Fixes some v1 artefacts on the first steps.",
        "Same limit: multistep needs steps.",
        {"flux2": MEH, "krea2": OK}),
    "dpm++2m_sde": (
        "DPM++ 2M SDE",
        "DPM++ 2M in stochastic form (noise at every step).",
        "Richer texture on long sampling runs.",
        "Stochastic: the same step requirement as the ancestral ones, and a "
        "non-reproducible render.",
        {"flux2": BAD, "krea2": MEH}),
    "dpm++2m_sde_bt": (
        "DPM++ 2M SDE (Brownian)",
        "A Brownian-tree variant: the noise becomes reproducible.",
        "Recovers the reproducibility the plain SDE version loses.",
        "Still stochastic in principle: it needs steps.",
        {"flux2": BAD, "krea2": MEH}),
    "ipndm": (
        "iPNDM",
        "Improved pseudo-multistep, with no added noise.",
        "Sober and deterministic; quality climbs from about ten steps up.",
        "A history to build, like every multistep method.",
        {"flux2": MEH, "krea2": OK}),
    "ipndm_v": (
        "iPNDM v",
        "iPNDM with variable coefficients.",
        "Slightly more stable than iPNDM on irregular schedules.",
        "Same reservation about the step count.",
        {"flux2": MEH, "krea2": OK}),
    "lcm": (
        "LCM",
        "The sampler for models distilled **by Latent Consistency**.",
        "Excellent — on an LCM model.",
        "None of our models is LCM-distilled. Applying its trajectory to "
        "them gives a washed-out render.",
        {"flux2": BAD, "krea2": BAD}),
    "ddim_trailing": (
        "DDIM Trailing",
        "DDIM with “trailing” timestep alignment.",
        "Useful on models whose end of trajectory is poorly sampled.",
        "Designed for classic diffusion; moot on flow matching.",
        {"flux2": MEH, "krea2": MEH}),
    "tcd": (
        "TCD",
        "Like LCM: reserved for models distilled **in TCD**.",
        "Very few steps — on a TCD model.",
        "Ours are not distilled that way; it washes the render out.",
        {"flux2": BAD, "krea2": BAD}),
    "res_multistep": (
        "Res Multistep",
        "An exponential multistep integrator.",
        "Very good accuracy on flow models, at medium step counts.",
        "Multistep: hobbled when steps are missing. The most credible "
        "candidate for trying something other than Euler as soon as there are "
        "some.",
        {"flux2": MEH, "krea2": OK}),
    "res_2s": (
        "Res 2S",
        "A single-step, second-order exponential integrator.",
        "Accurate from the very first steps, with no history to build — which "
        "makes this one compatible with a tight budget.",
        "Two evaluations per step: for the same wall time, Euler does twice as many.",
        {"flux2": OK, "krea2": OK}),
    "er_sde": (
        "ER SDE",
        "An exactly reversible SDE solver.",
        "The most rigorous of the stochastic methods.",
        "Stochastic: it needs steps to show what it can do.",
        {"flux2": BAD, "krea2": MEH}),
    "euler_cfg_pp": (
        "Euler CFG++",
        "Euler with the “CFG++” guidance correction.",
        "Removes the over-saturation caused by a high CFG.",
        "**Both of our models run at CFG 1.0**: there is no guidance to "
        "correct. This variant has no business here.",
        {"flux2": BAD, "krea2": BAD}),
    "euler_a_cfg_pp": (
        "Euler Ancestral CFG++",
        "The ancestral version of the above: CFG++ correction plus a noise "
        "injection at every step.",
        "None here: the CFG++ correction is a no-op at CFG 1.0, leaving only "
        "the ancestral noise, which Euler Ancestral already provides.",
        "It stacks the uselessness of CFG++ at CFG 1.0 with ancestral noise, "
        "which needs a comfortable step budget to settle.",
        {"flux2": BAD, "krea2": BAD}),
    "euler_ge": (
        "Euler GE",
        "Euler with gradient extrapolation (the `gamma` parameter).",
        "Can tighten the result when steps are very scarce — the only one of "
        "the lot explicitly aimed at that regime.",
        "Not exposed here: `gamma` is set through `--extra-sample-args`, and "
        "without it the effect is marginal.",
        {"flux2": OK, "krea2": OK}),
    "lms": (
        "LMS (linear multi-step)",
        "Classic linear multistep (`lms_divisions`, default 1000).",
        "A recent sd.cpp addition; a method proven on long runs.",
        "Multistep: without a real step budget, the history never exists.",
        {"flux2": MEH, "krea2": MEH}),
}

# clé -> (libellé, résumé, avantage, inconvénient, {famille: niveau})
SCHEDULES: dict[str, tuple] = {
    "auto": (
        "Auto (model)",
        "Lets the engine choose according to the loaded model.",
        "Always consistent with the model: `flux2` for Flux.2 Klein, "
        "`discrete` for Krea 2, "
        "a resolution-dependent flow schedule for "
        "Qwen 2.1. This is the setting sd.cpp documents.",
        "None — unless you want to experiment knowingly.",
        {"flux2": BEST, "krea2": BEST}),
    "discrete": (
        "Discrete",
        "A uniform spread over the model's sigmas.",
        "Neutral and unsurprising. This is what “Auto” picks on Krea 2.",
        "Nothing in particular; simply not tuned for any one model.",
        {"flux2": OK, "krea2": BEST}),
    "karras": (
        "Karras",
        "A spread that concentrates the steps towards the low sigmas.",
        "The reference on SD1.5 / SDXL, where it gains a lot.",
        "Designed for **EDM epsilon-prediction diffusion**. Our models are "
        "flow matching: the curve does not match the trajectory.",
        {"flux2": BAD, "krea2": MEH}),
    "exponential": (
        "Exponential",
        "Exponential decay of the sigmas.",
        "Simple, occasionally useful on v-prediction models.",
        "The same mismatch as Karras with respect to flow matching.",
        {"flux2": BAD, "krea2": MEH}),
    "ays": (
        "AYS (Align Your Steps)",
        "A spread optimised by NVIDIA for **small step budgets**.",
        "Designed for exactly the 8-12 step regime — the idea is sound here.",
        "Its tables are calibrated on SD1.5/SDXL, not on our models: the "
        "transfer is plausible but not guaranteed. Worth trying on Krea 2.",
        {"flux2": MEH, "krea2": OK}),
    "gits": (
        "GITS",
        "A spread derived from a graph search.",
        "Good published results at low step counts.",
        "Same reservation as AYS: calibrated elsewhere.",
        {"flux2": MEH, "krea2": OK}),
    "smoothstep": (
        "Smoothstep",
        "A curve smoothed at both ends.",
        "Soft transitions, few jolts at the start of the run.",
        "A subtle effect; nothing that makes up for a model-appropriate scheduler.",
        {"flux2": OK, "krea2": OK}),
    "sgm_uniform": (
        "SGM Uniform",
        "Uniform, in the style of the SGM implementations.",
        "Close to Discrete, predictable behaviour.",
        "No identified advantage on our models.",
        {"flux2": OK, "krea2": OK}),
    "simple": (
        "Simple",
        "An elementary linear spread.",
        "Robust, parameter-free. The default for DDIM Trailing.",
        "Coarse when the steps are few.",
        {"flux2": OK, "krea2": OK}),
    "kl_optimal": (
        "KL Optimal",
        "A spread minimising a KL divergence along the trajectory.",
        "Theoretically well founded, correct at medium step counts.",
        "No demonstrated gain when steps are scarce.",
        {"flux2": MEH, "krea2": OK}),
    "lcm": (
        "LCM",
        "The spread for Latent Consistency models.",
        "Indispensable — with the LCM sampler.",
        "Outside that pairing it crushes the trajectory and washes the render out.",
        {"flux2": BAD, "krea2": BAD}),
    "bong_tangent": (
        "Bong Tangent",
        "A tangent curve, very pronounced.",
        "An occasionally interesting stylistic effect.",
        "Empirical, with no grounding for our models.",
        {"flux2": MEH, "krea2": MEH}),
    "flux2": (
        "Flux.2",
        "A spread **cut for Flux.2**.",
        "What “Auto” selects on Flux.2 Klein: the right choice, made explicit.",
        "On Krea 2, nothing says it transfers.",
        {"flux2": BEST, "krea2": MEH}),
    "flux": (
        "Flux",
        "A sigma spread cut for the **Flux.1** models, with the shift "
        "specific to that generation.",
        "It remains a coherent flow-matching curve: it breaks nothing, and "
        "gives a slightly more contrasted render on close-ups.",
        "Flux.2 has its own; using the Flux.1 one amounts to picking the "
        "previous version of a bespoke setting.",
        {"flux2": MEH, "krea2": MEH}),
    "beta": (
        "Beta",
        "A spread following a Beta law (`alpha`, `beta` parameters).",
        "Highly tunable — through `--extra-sample-args`.",
        "Without tuning its parameters, no benefit over Discrete.",
        {"flux2": MEH, "krea2": MEH}),
    "logit_normal": (
        "Logit Normal",
        "A logit-normal spread, the one used to train many flow models.",
        "Consistent with how these models were trained — the most defensible "
        "avenue after “Auto”.",
        "Its parameters (`mu`, `std`) are not exposed here.",
        {"flux2": OK, "krea2": OK}),
}


# Familles documentées. Le repli sur « flux2 » vaut pour un modèle inconnu :
# mieux vaut les verdicts d'un distillé à peu de pas — les plus restrictifs —
# que pas de verdict du tout.
FAMILIES = ("flux2", "krea2", "krea2_realism", "qwen21", "moss_image", "moss_image_turbo", "fibo2", "fibo2_turbo", "minimax_h3_image", "ideogram4_6")


def _family(model_family: str) -> str:
    return model_family if model_family in FAMILIES else "flux2"


def level(kind: str, key: str, model_family: str) -> str:
    table = SAMPLERS if kind == "sampler" else SCHEDULES
    entry = table.get(key)
    if not entry:
        return OK
    if model_family == "krea2_realism":
        if (kind, key) in (("sampler", "euler"), ("schedule", "simple")):
            return BEST
        if (kind, key) == ("schedule", "auto"):
            return OK
        return entry[4].get("krea2", OK)
    if model_family == "moss_image_turbo":
        if (kind, key) in (("sampler", "euler_a"), ("schedule", "simple")):
            return BEST
        if (kind, key) == ("schedule", "karras"):
            return BAD
        if key in ("lcm", "tcd", "euler_cfg_pp", "euler_a_cfg_pp"):
            return BAD
        if (kind, key) == ("sampler", "dpm++2m"):
            return MEH
        return OK
    if model_family in {"moss_image", "fibo2", "fibo2_turbo"}:
        if (kind, key) in (("sampler", "euler"), ("schedule", "auto")):
            return BEST
        if key in ("lcm", "tcd"):
            return BAD
        return OK
    if model_family == "minimax_h3_image":
        if (kind, key) in (("sampler", "lcm"), ("schedule", "auto"), ("schedule", "simple"), ("schedule", "discrete")):
            return BEST
        if key == "tcd" or (kind == "schedule" and key == "lcm"):
            return BAD
        return OK
    if model_family == "ideogram4_6":
        if (kind, key) in (("sampler", "euler"), ("schedule", "auto"), ("schedule", "logit_normal")):
            return BEST
        if key in ("lcm", "tcd", "euler_cfg_pp", "euler_a_cfg_pp"):
            return BAD
        return OK
    if model_family == "qwen21":
        if (kind, key) in (("sampler", "euler"), ("schedule", "auto")):
            return BEST
        if key in ("lcm", "tcd"):
            return BAD
        return OK
    return entry[4].get(_family(model_family), OK)


def choices(kind: str, model_family: str) -> list[tuple[str, str]]:
    """Menu ANNOTÉ : le libellé porte déjà le verdict.

    Marquer les options dans la liste évite d'avoir à ouvrir une aide pour
    savoir laquelle prendre — l'information est là où se fait le choix.
    """
    table = SAMPLERS if kind == "sampler" else SCHEDULES
    out = []
    for key, entry in table.items():
        mark = _MARK[level(kind, key, model_family)]
        out.append((f"{i18n.t(entry[0])} {mark}".strip(), key))
    return out


_RATIONALE = """On **{model}**, three properties of the model decide almost everything — and
they rule out entire families of options, not one or two case by case.

**1. It is a *flow matching* model.** sd.cpp runs it in “Flux FLOW” mode. The
**Karras** and **Exponential** schedulers, which gain a lot on SD 1.5 and SDXL,
were designed for another mechanism (EDM epsilon-prediction diffusion): their
sigma spread does not match the trajectory followed here.

**2. It is distilled at CFG 1.0.** There is therefore **no guidance to
correct**: the whole **CFG++** family (`Euler CFG++`, `Euler Ancestral CFG++`)
has literally nothing to do. This is also why the **negative prompt is
ignored**, whichever sampler you pick.

**3. It runs in {steps} steps.** That is very few, and it disqualifies two
families:

- the **ancestral** and **stochastic** methods (`Euler Ancestral`,
  `DPM++ 2S Ancestral`, the `SDE` ones, `ER SDE`) inject noise at every step.
  That noise then has to be reconverged — there is no budget for it, and the
  render comes out soft or noisy;
- the **multistep** methods (`DPM++ 2M`, `iPNDM`, `Res Multistep`, `LMS`) must
  first accumulate a history of evaluations. Over {steps} steps, a good part of
  the run happens before that history exists.

Finally, **LCM** and **TCD** are not general-purpose options: they are the
samplers of models distilled *by those very methods*. This model is not;
applying them washes the render out.

---

**What is left, in practice:** `Euler` + `Auto`. {advice}

*These verdicts are reasoned from the model's properties, not drawn from a
benchmark — they say where to aim your experiments, not what your eye will
prefer.*"""

_ADVICE = {
    "flux2": "Over 4 steps there is virtually nothing to gain elsewhere; if "
             "you want to experiment, `Res 2S` is the only other one that is "
             "accurate without a history to build.",
    "krea2": "Over 8 steps the margin is a little wider: `Res Multistep`, "
             "`DPM++ 2M` and the `AYS` scheduler (designed for small step "
             "budgets) are worth a side-by-side try at a fixed seed.",

}


# (nom affiché, pas, CFG) par famille documentée.
_MODEL = {
    "flux2": ("Flux.2 Klein", "4", "1.0"),
    "krea2": ("Krea 2 Turbo", "8", "1.0"),
}


def rationale(model_family: str) -> str:
    fam = _family(model_family)
    if fam in {"fibo2", "fibo2_turbo"}:
        return ("**Fibo 2.0** uses flow-matching Euler and the model's **Auto scheduler**. "
                "Leave **flow shift at 0 (auto)**: sd.cpp applies its native shift of **3**. "
                + ("**Edit Turbo: 4 steps, CFG 1**, with at least one reference image. "
                   "Negative prompts have no effect at CFG 1. " if fam == "fibo2_turbo" else
                   "**Dev: 20 steps, CFG 5**, matching sd.cpp's server recipe. "
                   "Dev supports both text-to-image and reference editing. ") +
                "Both use the shared **Flux.2 VAE and Qwen3-VL 4B encoder**; reference "
                "editing also requires its vision projector. Other samplers are experimental "
                "here: no measured quality advantage is claimed. Requires sd.cpp build **985+**.")
    if fam == "moss_image_turbo":
        return ("**Juggernaut Moss Turbo (Beta)** is Kandoo's Juggernaut Moss V1 with its "
                "DMD2 Turbo LoRA already baked in. The author recommends **Euler Ancestral + "
                "Simple, 6 steps (7 for complex scenes) and CFG 1.0**, around **1.5–2.4 MP** "
                "(e.g. **1344 × 1792** or **1536 × 1536**). Leave flow shift at **0 (auto)** "
                "so sd.cpp applies MOSS's native shift of **5**. Avoid **Karras** (blurry) and "
                "**DPM++ 2M** with normal/beta (burnt). Negative prompts have no effect at CFG 1. "
                "Shares MOSS's Qwen3.5-9B encoder, external tokenizer and FLUX.2 small decoder VAE.")
    if fam == "moss_image":
        return ("**MOSS SFT / Kromoss** use **Euler, 50 steps and CFG 3**. "
                "Keep the scheduler on **Auto** and flow shift at **0 (auto)**: "
                "sd.cpp applies the native shift of **5** and skips layer "
                "**22** in the negative CFG branch. This preset is not "
                "distilled: CFG uses two network evaluations per step and "
                "negative prompts can affect the result. Its Qwen3.5-9B "
                "encoder requires the external tokenizer. **DMD fast (8 steps)** "
                "instead uses **CFG 1**, Euler/Auto and the separately downloaded "
                "variant's adapter, applied at runtime without merging: "
                "**SFT DMD at 0.7** or **Kromoss DMD2 at 1**. "
                "Choose that preset to activate it; lowering Steps alone does "
                "not load the adapter. Negative prompts have no effect at CFG 1.")
    if fam == "krea2_realism":
        return ("**Krea 2 Realism** is a full RudySen checkpoint, with the "
                "realism LoRA already merged. The author recommends "
                "**Euler + Simple, 6 steps and around 2 MP**; use **CFG 1.0**. "
                "Negative prompts have no effect at CFG 1. Keep Krea 2's "
                "Qwen3-VL-4B encoder and Wan 2.1 VAE. INT8 ConvRot and FP8 "
                "are available; the checkpoint's W4A8 format is not supported "
                "by sd.cpp. On 12 GB cards these 13 GB weights need RAM offload.")
    if fam == "minimax_h3_image":
        return ("**MiniMax H3 Image** defaults to **LCM, 6 steps and CFG 1** with "
                "`--sigmas minimax-h3-image` (reducing grainy skin and hair textures "
                "compared to Euler). **LCM / Simple (6 steps)** and **Euler (6 steps)** "
                "are also available as presets. When you change the step count on Auto, "
                "sd.cpp's native discrete PDD denoiser interpolates the schedule across "
                "your chosen steps. Native working range is **4 MP–20 MP** (default "
                "**2048 × 2048**, best quality around **~16 MP** up to 6272 × 2688); "
                "targets below 4 MP generate on a 4 MP canvas and Lanczos-downscale "
                "automatically. Use **Q4_K_M+**, **P-H3**, or **INT8** text encoders "
                "(avoid Q2_K_M) and detailed English prompts.")
    if fam == "ideogram4_6":
        return ("**Ideogram 4.6 Dev** defaults to **Euler, 12 steps and CFG 1.0** with "
                "sd.cpp's resolution-aware **logit-normal** scheduler (selected automatically "
                "on **Auto**). Uses one conditional prediction per step; negative prompts have "
                "no effect at CFG 1. Accepts natural-language prompts and structured JSON captions "
                "directly, plus single- or multi-reference image editing (`--ref-image`). "
                "Shares **Qwen3-VL-8B** and the **FLUX.2 VAE**. Requires **sd.cpp build 1217+**.")
    if fam == "qwen21":
        return ("**Qwen Image 2.1 Turbo** uses **Euler, CFG 1.0 and 8 steps**. "
                "Its fixed sampling sigmas come from the official Turbo checkpoint "
                "and are passed to sd.cpp explicitly for every preset. "
                "Experimental Heun, Res 2S and DPM++ 2M presets change only the "
                "solver; the eight steps, CFG and sigma sequence stay fixed. "
                "Negative prompts have no effect at CFG 1.")
    name, steps, cfg = _MODEL[fam]
    # Traduire AVANT de formater : les placeholders survivent (garanti par
    # tests/test_i18n.py), et le texte inséré est traduit séparément.
    return i18n.t(_RATIONALE).format(model=name, steps=steps, cfg=cfg,
                                     advice=i18n.t(_ADVICE[fam]))


def preset_description(preset: dict) -> str:
    """Explain the selected comparison without claiming measured image quality."""
    if preset.get("experimental"):
        return ("Experimental preset. " + preset["note"] +
                " Compare with the baseline at the same seed and resolution; "
                "no measured quality gain is claimed.")
    if preset.get("moss_dmd"):
        if preset.get("kromoss_dmd2"):
            return ("DMD2 fast: install the Kromoss adapter in Models. Applied automatically "
                    "at strength 1. Euler / Auto, 8 steps, CFG 1.")
        return ("DMD fast: requires the MOSS SFT adapter, applied automatically "
                "at strength 0.7. Euler / Auto, 8 steps, CFG 1.")
    if preset.get("krea_distill"):
        return ("Text-to-image. Install the 438 MB Krea 2 Turbo distillation LoRA in Models. "
                "Applies it at strength 1 with four fixed Euler steps and CFG 1.")
    if preset.get("h3_image_fidelity"):
        return ("Reference editing. Install the 149 MB H3 Image Reference Fidelity LoRA (E10) in Models. "
                "Preserves faces, clothing, accessories and colors across pose/scene edits (strength 1, applied at runtime).")
    if preset.get("h3_image_pdmd"):
        return ("Fast 2-step render. Install the 1.96 GB H3 Image pDMD 2-step LoRA in Models. "
                "Applies it at strength 1 with 2 Euler steps, Simple scheduler and flow shift 12.")
    return "Baseline preset."


def describe(kind: str, key: str, model_family: str) -> str:
    """Fiche Markdown de l'option choisie : résumé, pour, contre, verdict."""
    table = SAMPLERS if kind == "sampler" else SCHEDULES
    entry = table.get(key)
    if not entry:
        return ""
    if model_family == "minimax_h3_image" and kind == "sampler" and key == "lcm":
        return ("**LCM** — Re-noising consistency sampler; the default for MiniMax H3 Image.\n\n"
                "✅ Cleans up grainy and crunchy skin, hair and fine textures at 6–12 steps.\n\n"
                "❌ Stochastic re-noising can slightly soften micro-detail compared to Euler.\n\n"
                "⭐ **Recommended** for this model.")
    if model_family == "moss_image_turbo" and kind == "sampler" and key == "euler_a":
        return ("**Euler Ancestral** — Author-recommended sampler for Juggernaut Moss Turbo.\n\n"
                "✅ Best speed/quality balance at 6–7 steps with the Simple scheduler and CFG 1.0.\n\n"
                "❌ Stochastic noise injection varies slightly across backends and settings.\n\n"
                "⭐ **Recommended** for this model.")
    if model_family == "minimax_h3_image" and kind == "schedule" and key == "auto":
        return ("**Official PDD schedule** — passes `--sigmas minimax-h3-image` at 6 steps, "
                "and uses sd.cpp's native discrete PDD interpolation when Steps is changed.")
    if model_family == "qwen21" and kind == "schedule" and key == "auto":
        return ("**Official Turbo sigmas** — the eight-step sequence is passed explicitly "
                "to sd.cpp. Auto does not generate a different schedule here; "
                "experimental presets change only the sampler.")
    name, summary, pro, con, _lv = entry
    lv = level(kind, key, model_family)
    return (f"**{i18n.t(name)}** — {i18n.t(summary)}\n\n"
            f"✅ {i18n.t(pro)}\n\n"
            f"❌ {i18n.t(con)}\n\n"
            f"{_MARK[lv]} {i18n.t(_VERDICT[lv])}".replace("  ", " "))
