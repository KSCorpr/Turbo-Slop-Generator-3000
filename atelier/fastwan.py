"""FastWan FullAttn 5B. Only fetch tensor weights, never remote Python code."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import hardware, model_store, settings, transfers


@dataclass(frozen=True)
class Weight:
    repo: str
    revision: str
    filename: str
    sha: str

    def path(self) -> Path:
        return settings.model_repo_dir(self.repo) / self.filename


_REPO = "Green-Sky/FastWan2.2-TI2V-5B-FullAttn-GGUF"
_REV = "3e8fe5537b1200654868aa24ea8d0f4012fb3a1e"
WEIGHTS = {
    "q8": Weight(_REPO, _REV, "FastWan2.2-TI2V-5B-q8_0.gguf",
                 "b62f50ff87c4dfa2910c6883d45015e05b709366581698b302e259e7f25c9208"),
    "q6": Weight(_REPO, _REV, "FastWan2.2-TI2V-5B-q6_k.gguf",
                 "416a87e30f2328dbefd7666ac90b395ead74f443748ff31c83483ac4ac6121cc"),
    "t5xxl": Weight("city96/umt5-xxl-encoder-gguf", "81c2b6ffa438b6101e494a5985a4a9c1b731cfc0",
                    "umt5-xxl-encoder-Q8_0.gguf",
                    "2521d4de0bf9e1cc6549866463ceae85e4ec3239bc6063f7488810be39033bbc"),
    "vae": Weight("Comfy-Org/Wan-2.2", "8441d066add15eae8d84f42aa6d9c45417973ce6",
                  "split_files/vae/wan2.2_vae.safetensors",
                  "e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156"),
}
VARIANTS = (("Q8 · 5.41 GB", "q8"), ("Q6 · 4.21 GB", "q6"))
PACKAGE = "video:fastwan"


def parts(variant):
    if variant not in ("q6", "q8"):
        raise ValueError("Choose FastWan Q6 or Q8.")
    return {"diffusion_model": WEIGHTS[variant], "t5xxl": WEIGHTS["t5xxl"], "vae": WEIGHTS["vae"]}


def ready(variant):
    return all(w.path().is_file() and model_store.known(w.path(), w.sha)
               for w in parts(variant).values())


def preferred(prefs):
    card = hardware.select_gpu(hardware.detect_gpus(), settings.generation_gpu_index(prefs))
    target = "q6" if card and card.vram_gb < 11.5 else "q8"
    other = "q8" if target == "q6" else "q6"
    # Moving an installation between computers never forces a second download.
    return other if not ready(target) and ready(other) else target


def verified(variant, *, download=False, check=lambda: None, log=print):
    """Check SHA-256 once per file fingerprint, including manually copied weights."""
    files = {}
    for role, w in parts(variant).items():
        check()
        path = w.path()
        if not model_store.known(path, w.sha):
            if path.is_file():
                log(f"Checking {w.filename}")
                if model_store.digest(path, check) == w.sha:
                    model_store.remember(path, w.sha)
                    files[role] = path
                    continue
                if not download:
                    raise ValueError(f"Unexpected SHA-256 for {w.filename}. Repair the FastWan pack.")
            if download:
                log(f"FastWan · {role} · {w.filename}")
                transfers.hf_hub_download(repo_id=w.repo, filename=w.filename,
                                          revision=w.revision,
                                          local_dir=str(settings.model_repo_dir(w.repo)))
            if not path.is_file():
                raise ValueError(f"{w.filename} is missing. Install the FastWan pack first.")
            if not model_store.known(path, w.sha):
                log(f"Checking {w.filename}")
                if model_store.digest(path, check) != w.sha:
                    raise ValueError(f"Unexpected SHA-256 for {w.filename}. Repair the FastWan pack.")
                model_store.remember(path, w.sha)
        files[role] = path
    return files
