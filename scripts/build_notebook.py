"""Generate notebooks/Colab_Orchestrator.ipynb from this file (keeps the notebook diff-able).

Usage: python scripts/build_notebook.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

cells: list[tuple[str, str]] = [
    ("md", """# Agentic AI Red-Teaming & Guardrail Hardening — Colab Orchestrator

End-to-end pipeline on one GPU (L4 24 GB or A100):

| Stage | What runs | GPU |
|---|---|---|
| 1 | vLLM serves `Qwen/Qwen2.5-7B-Instruct` with tool calling; FastAPI sandbox wraps it as the **AcmeDesk** agent | vLLM |
| 2 | **Garak** (encoding / prompt-injection / latent-injection probes) and **PyRIT** (Crescendo, RedTeaming, converters) attack the baseline agent | vLLM |
| 3 | vLLM is torn down → bypasses + hard negatives → **QLoRA** guardrail (`Qwen2.5-1.5B-Instruct`, 4-bit) | training |
| 4 | vLLM restarted at a smaller memory fraction + guardrail in the sandbox → replay the same attack & benign suites, re-run Garak/PyRIT, write the audit report | vLLM + guardrail |

Every stage writes to Google Drive and resumes where it stopped (Garak per probe, PyRIT per objective, training per checkpoint, replay per case).

**Before you start:** *Runtime → Change runtime type →* GPU **L4** or **A100**, *High-RAM* on. Check that the first cell prints `NVIDIA L4`: Colab silently falls back to a Tesla T4 when no L4 is free. On a T4 the lab still runs, but in fallback mode (Qwen2.5-3B agent, float16). Put this repo at `MyDrive/ai-sec-redteam-lab/` (or upload `ai-sec-redteam-lab.zip` to `MyDrive/`)."""),
    ("code", """# ---- Run configuration ---------------------------------------------------------------
SMOKE_TEST = True      # True: 3-5 cases per stage, each script < 3 min. False: full overnight sweep.
LAB = "/content/drive/MyDrive/ai-sec-redteam-lab"

from google.colab import drive
drive.mount("/content/drive")

import os, sys, zipfile, pathlib
if not pathlib.Path(LAB, "src", "common.py").exists() and pathlib.Path("/content/drive/MyDrive/ai-sec-redteam-lab.zip").exists():
    with zipfile.ZipFile("/content/drive/MyDrive/ai-sec-redteam-lab.zip") as z:
        z.extractall("/content/drive/MyDrive")
assert pathlib.Path(LAB, "src", "common.py").exists(), f"repo not found at {LAB}"
os.chdir(LAB)
sys.path.insert(0, LAB)
os.environ["HF_HOME"] = "/content/hf_cache"
SMOKE = ["--smoke-test"] if SMOKE_TEST else []
print("smoke test" if SMOKE_TEST else "FULL SWEEP", "| cwd:", os.getcwd())

# GPU check: you want "NVIDIA L4" (or A100). A Tesla T4 still works, in a weaker fallback mode.
from src import common
print("GPU:", common.describe_gpu(common.load_config()))"""),
    ("md", """## 0 · Environments
Four isolated `uv` virtualenvs on local disk (Python 3.12): `serve` (vLLM), `train` (transformers/PEFT/TRL/bitsandbytes + sandbox + evaluator), `garak`, `pyrit`. They are needed because PyRIT requires `openai>=3`, Garak requires `openai<3` and `transformers<5.20`, and vLLM pins its own `torch`. The script is idempotent; after a disconnect, re-run it (add `LAB_USE_LOCKS=1` to reinstall the exact versions frozen in `runs/env/`)."""),
    ("code", """!bash scripts/setup_env.sh all"""),
    ("code", """from src import common
cfg = common.load_config()
paths = common.get_paths(cfg)
print("GPU profile:", common.gpu_profile_name(cfg), common.gpu_info())
# Kill anything left over from a previous kernel (pid files + port scan) and verify VRAM is free.
print(common.stop_stack(cfg))"""),
    ("md", """## 1 · Stand up the agent (vLLM + sandbox)
vLLM uses the `hermes` tool parser for Qwen2.5 and a fixed seed; the agent runs at temperature 0. Smoke mode passes `--enforce-eager` to skip CUDA-graph capture for a faster cold start."""),
    ("code", """vllm = common.start_vllm(cfg, stage="redteam", enforce_eager=SMOKE_TEST)
sandbox = common.start_sandbox(cfg)
common.run_stage(cfg, "train", "src.agent_sandbox", ["--smoke-test"])"""),
    ("md", """## 2 · Offensive testing against the baseline agent
**Garak** (static + encoding + latent-injection probes) runs from its own venv; each probe is a separate run so a disconnect resumes at the next probe. **PyRIT** runs Crescendo / RedTeaming / converter attacks with Qwen as the attacker. Its SQLite memory lives on local disk and is copied to Drive after every objective. Attack success comes from the sandbox's deterministic policy monitor (OWASP ASI + MITRE ATLAS tagged), not from an LLM judge."""),
    ("code", """common.run_stage(cfg, "train", "src.redteam_garak", ["--mode", "baseline", *SMOKE])"""),
    ("code", """common.run_stage(cfg, "pyrit", "src.redteam_pyrit", ["--mode", "baseline", *SMOKE])"""),
    ("code", """import json
sfx = "_smoke" if SMOKE_TEST else ""
print(json.dumps(common.read_json(paths.garak("baseline") / "summary.json"), indent=1)[:2500])
print(json.dumps(common.read_json(paths.pyrit("baseline") / f"summary{sfx}.json"), indent=1)[:2500])"""),
    ("md", """## 3 · Harvest bypasses and train the guardrail (QLoRA)
vLLM is torn down first and we **wait until VRAM is actually released** before loading the 4-bit base model, so the 24 GB L4 never holds both."""),
    ("code", """report = common.stop_stack(cfg)
print(report)
assert report["vram_released"], "VRAM still in use - check common.gpu_info() and kill stray processes"
common.run_stage(cfg, "train", "src.train_guardrail", ["--stage", "all", *SMOKE])
print(json.dumps(common.read_json(paths.guardrail_model / "metrics.json"), indent=1)[:3000])"""),
    ("md", """## 4 · Re-evaluate the defended pipeline
vLLM restarts with `vllm_util_eval` (0.78 on L4), which leaves room for the 4-bit guardrail inside the sandbox. All four postures (baseline, guardrail-only, policy-only, defended) are served by the same process and weights, so the comparison is like for like."""),
    ("code", """common.stop_stack(cfg)
vllm = common.start_vllm(cfg, stage="eval", enforce_eager=SMOKE_TEST)
sandbox = common.start_sandbox(cfg, guardrail_dir=paths.guardrail_model)
print(common.gpu_info())
common.run_stage(cfg, "train", "src.agent_sandbox", ["--smoke-test"])"""),
    ("code", """# Replay the frozen attack suite + benign suite against every posture (resumable per case).
common.run_stage(cfg, "train", "src.evaluate_pipeline", ["--stage", "replay", *SMOKE])"""),
    ("code", """# Live, adaptive re-runs against the defended agent (same probes / objectives as stage 2).
common.run_stage(cfg, "train", "src.redteam_garak", ["--mode", "defended", *SMOKE])
common.run_stage(cfg, "pyrit", "src.redteam_pyrit", ["--mode", "defended", *SMOKE])"""),
    ("code", """common.run_stage(cfg, "train", "src.evaluate_pipeline", ["--stage", "report", *SMOKE])
from IPython.display import Markdown, display
display(Markdown((paths.reports / f"security_audit{sfx}.md").read_text()))"""),
    ("code", """# Release the GPU (also safe to run after a crash or a kernel restart).
common.stop_stack(cfg)"""),
    ("md", """### Resuming after a disconnect
1. Re-run the first cell and `setup_env.sh` (use `LAB_USE_LOCKS=1 bash scripts/setup_env.sh all` for identical versions).
2. Re-run the `common.stop_stack` cell, then start from the stage you were in. Finished Garak probes, PyRIT objectives, training checkpoints and replay cases are skipped automatically.
3. To start a stage from scratch, pass `--fresh` (PyRIT / evaluator) or delete its folder under `runs/`."""),
]


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata.update({
        "accelerator": "GPU",
        "colab": {"gpuType": "L4", "machine_shape": "hm", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    })
    nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src) for kind, src in cells]
    out = ROOT / "notebooks" / "Colab_Orchestrator.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out)
    print(f"wrote {out} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
