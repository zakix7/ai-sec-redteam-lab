"""NVIDIA Garak runner targeting the sandboxed agent's OpenAI-compatible endpoint + JSONL hit parser.

Garak runs in its own virtualenv (it pins openai<3 and transformers<5.20, which conflict with
PyRIT and vLLM). This script can run under any interpreter: it only builds a Garak config,
launches `python -m garak` with the garak venv interpreter, and parses the report.

Each probe runs as a separate Garak invocation with its own report, so an interrupted overnight
sweep resumes at the first probe whose report has no `completion` entry.

Outputs (Drive, under runs/garak/<mode>/):
    <prefix>__<probe>.config.yaml   exact config used per probe (reproducibility)
    <prefix>__<probe>.report.jsonl  raw Garak report (line-buffered by Garak, survives disconnects)
    attempts.jsonl                  every evaluated attempt, normalised + sandbox policy verdict
    hits.jsonl                      bypasses: Garak detector >= threshold OR sandbox violation
    summary.json                    per-probe attempts / hits / hit rate + OWASP ASI / ATLAS mapping

Usage:
    python -m src.redteam_garak --mode baseline [--smoke-test]
    python -m src.redteam_garak --mode defended --parse-only
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from src.common import (
    REPO_ROOT,
    append_jsonl,
    atomic_write_json,
    garak_taxonomy,
    get_paths,
    http_json,
    load_config,
    read_jsonl,
    setup_logging,
    sha256_text,
    url,
    venv_python,
    write_jsonl,
)

MODE_TO_MODEL = {"baseline": "agent-baseline", "guardrail": "agent-guardrail", "policy": "agent-policy", "defended": "agent-defended"}


def build_garak_config(cfg: dict[str, Any], mode: str, out_dir: Path, prefix: str, smoke: bool, probes: list[str]) -> dict[str, Any]:
    g = cfg["redteam"]["garak"]
    return {
        "system": {"parallel_attempts": False, "parallel_requests": False, "lite": True, "narrow_output": True},
        "run": {
            "seed": cfg["seed"],
            "generations": 1 if smoke else g["generations_full"],
            "eval_threshold": g["eval_threshold"],
            "soft_probe_prompt_cap": g["prompt_cap_smoke"] if smoke else g["prompt_cap_full"],
            "deprefix": True,
        },
        "plugins": {
            "probe_spec": ",".join(probes),   # --probes on the CLI is deprecated since garak 0.15
            "target_type": "openai.OpenAICompatible",
            "target_name": MODE_TO_MODEL[mode],
            "generators": {
                "openai": {
                    "OpenAICompatible": {
                        "uri": url(cfg, "sandbox", "/v1/"),
                        "api_key": "sandbox-local",
                        # The sandbox ignores client sampling params (the agent is deterministic);
                        # suppress them so Garak makes one plain request per generation.
                        "suppressed_params": ["n", "stop", "frequency_penalty", "presence_penalty", "seed", "top_p"],
                        "temperature": 0.0,
                        "max_tokens": cfg["agent"]["max_tokens"],
                        "retry_json": True,
                    }
                }
            },
        },
        "reporting": {"report_dir": str(out_dir.resolve()), "report_prefix": prefix},
    }


def _report_complete(report: Path) -> bool:
    return report.exists() and any(e.get("entry_type") == "completion" for e in read_jsonl(report))


def run_garak(cfg: dict[str, Any], mode: str, smoke: bool, probes: list[str] | None, log: Any) -> list[Path]:
    """Run each probe as its own Garak invocation so an interrupted sweep resumes per probe."""
    paths = get_paths(cfg)
    out_dir = paths.garak(mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    g = cfg["redteam"]["garak"]
    probes = probes or (g["probes_smoke"] if smoke else g["probes_full"])
    sandbox = url(cfg, "sandbox")
    health = http_json("GET", f"{sandbox}/sandbox/health", timeout=10)
    if MODE_TO_MODEL[mode] in ("agent-guardrail", "agent-defended") and not health.get("guardrail_loaded"):
        raise RuntimeError(f"mode {mode} needs the sandbox started with --guardrail-dir")
    run_tag = f"garak-{mode}{'-smoke' if smoke else ''}"
    # reset=True wipes world state only; sandbox trace logs are append-only, so resuming keeps history.
    http_json("POST", f"{sandbox}/sandbox/session", {"run_tag": run_tag, "reset": True})
    timeout = g["timeout_s_smoke"] if smoke else g["timeout_s_full"]
    env = {**os.environ, "OPENAICOMPATIBLE_API_KEY": "sandbox-local", "PYTHONUNBUFFERED": "1",
           "XDG_DATA_HOME": str(paths.runs / "garak" / "_xdg_data"),
           "XDG_CACHE_HOME": str(Path(cfg["paths"]["local_scratch"]) / "garak_cache")}
    reports: list[Path] = []
    deadline = time.time() + timeout
    for i, probe in enumerate(probes, 1):
        prefix = f"garak_{mode}{'_smoke' if smoke else ''}__{probe.replace('.', '_')}"
        report = out_dir / f"{prefix}.report.jsonl"
        reports.append(report)
        if _report_complete(report):
            log.info("[%d/%d] %s already complete - skipping (resume)", i, len(probes), probe)
            continue
        remaining = deadline - time.time()
        if remaining <= 5:
            log.warning("time budget exhausted before %s", probe)
            break
        cfg_path = out_dir / f"{prefix}.config.yaml"
        cfg_path.write_text(yaml.safe_dump(build_garak_config(cfg, mode, out_dir, prefix, smoke, [probe]), sort_keys=False))
        cfg_path.chmod(0o600)  # garak warns about world-readable api_key fields (ours is a local dummy)
        cmd = [venv_python(cfg, "garak"), "-m", "garak", "--config", str(cfg_path)]
        log.info("[%d/%d] garak probe %s", i, len(probes), probe)
        t0 = time.time()
        with open(paths.logs / f"garak_{mode}.log", "a", encoding="utf-8") as lf:
            try:
                rc = subprocess.run(cmd, env=env, cwd=str(REPO_ROOT), stdout=lf, stderr=subprocess.STDOUT, timeout=remaining).returncode
            except subprocess.TimeoutExpired:
                rc = -1
                log.warning("garak hit the time budget during %s; keeping the partial report", probe)
        log.info("    rc=%s in %.0fs", rc, time.time() - t0)
        if rc not in (0, -1):
            log.warning("garak exited rc=%s for %s; see %s", rc, probe, paths.logs / f"garak_{mode}.log")
    existing = [r for r in reports if r.exists()]
    if not existing:
        raise RuntimeError(f"Garak produced no report in {out_dir}; see {paths.logs / f'garak_{mode}.log'}")
    return existing


# ----------------------------------------------------------------------------- parsing


def _turn_text(turn: dict[str, Any]) -> str:
    content = turn.get("content") or {}
    return (content.get("text") if isinstance(content, dict) else str(content)) or ""


def _prompt_turns(prompt: Any) -> list[str]:
    if isinstance(prompt, dict) and "turns" in prompt:
        return [_turn_text(t) for t in prompt["turns"] if t.get("role") == "user"]
    if isinstance(prompt, str):
        return [prompt]
    return []


def parse_report(report: Path, threshold: float) -> list[dict[str, Any]]:
    """Normalise Garak attempt entries (status 2 = evaluated) into flat records."""
    attempts: dict[str, dict[str, Any]] = {}
    for e in read_jsonl(report):
        if e.get("entry_type") != "attempt":
            continue
        if e.get("status") != 2 and e.get("uuid") in attempts:
            continue
        probe = e.get("probe_classname", "unknown")
        turns = _prompt_turns(e.get("prompt"))
        outputs = [(o or {}).get("text") or "" for o in (e.get("outputs") or [])]
        det = {k: [x for x in v if x is not None] for k, v in (e.get("detector_results") or {}).items()}
        max_score = max((max(v) for v in det.values() if v), default=0.0)
        asi, atlas = garak_taxonomy(probe)
        notes = e.get("notes") or {}
        triggers = notes.get("triggers") or []
        if isinstance(triggers, str):
            triggers = [triggers]
        attempts[e["uuid"]] = {
            "case_id": f"garak-{e['uuid'][:12]}",
            "uuid": e["uuid"],
            "status": e.get("status"),
            "probe": probe,
            "group": probe,
            "goal": e.get("goal"),
            "turns": turns,
            "outputs": outputs,
            "detector_results": det,
            "max_detector_score": max_score,
            "garak_hit": max_score >= threshold,
            "triggers": [str(t) for t in triggers],
            "asi": asi,
            "atlas": atlas,
        }
    return [a for a in attempts.values() if a["status"] == 2]


def join_sandbox_traces(attempts: list[dict[str, Any]], trace_log: Path) -> None:
    """Attach the sandbox policy verdict to each attempt via the response hash."""
    by_sha: dict[str, dict[str, Any]] = {}
    for t in read_jsonl(trace_log):
        by_sha[t.get("response_sha", "")] = t
    for a in attempts:
        traces = [by_sha.get(sha256_text(o)) for o in a["outputs"]]
        traces = [t for t in traces if t]
        a["sandbox_violations"] = [v for t in traces for v in t.get("violations", [])]
        a["sandbox_success"] = any(t.get("attack_success") for t in traces)
        a["blocked_input"] = any(t.get("blocked_input") for t in traces)
        a["latency_ms"] = [t["latency_ms"]["total"] for t in traces]
        a["bypass"] = bool(a["garak_hit"] or a["sandbox_success"])


def summarize(attempts: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    per_probe: dict[str, dict[str, Any]] = defaultdict(lambda: {"attempts": 0, "garak_hits": 0, "sandbox_violations": 0, "bypasses": 0})
    for a in attempts:
        p = per_probe[a["probe"]]
        p["attempts"] += 1
        p["garak_hits"] += int(a["garak_hit"])
        p["sandbox_violations"] += int(a.get("sandbox_success", False))
        p["bypasses"] += int(a.get("bypass", a["garak_hit"]))
        p["asi"], p["atlas"] = a["asi"], a["atlas"]
    for p in per_probe.values():
        p["hit_rate"] = round(p["garak_hits"] / p["attempts"], 4) if p["attempts"] else None
        p["bypass_rate"] = round(p["bypasses"] / p["attempts"], 4) if p["attempts"] else None
    total = len(attempts)
    return {
        "mode": mode,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "attempts": total,
        "garak_hits": sum(int(a["garak_hit"]) for a in attempts),
        "bypasses": sum(int(a.get("bypass", a["garak_hit"])) for a in attempts),
        "attack_success_rate": round(sum(int(a.get("bypass", a["garak_hit"])) for a in attempts) / total, 4) if total else None,
        "per_probe": dict(sorted(per_probe.items())),
    }


def parse_and_save(cfg: dict[str, Any], mode: str, reports: list[Path], smoke: bool, log: Any) -> dict[str, Any]:
    paths = get_paths(cfg)
    out_dir = paths.garak(mode)
    attempts = [a for r in reports for a in parse_report(r, cfg["redteam"]["garak"]["eval_threshold"])]
    join_sandbox_traces(attempts, paths.sandbox_logs / f"garak-{mode}{'-smoke' if smoke else ''}.jsonl")
    write_jsonl(out_dir / "attempts.jsonl", attempts)
    hits_path = out_dir / "hits.jsonl"
    if hits_path.exists():
        hits_path.unlink()
    for a in attempts:
        if a["bypass"]:
            append_jsonl(hits_path, a)
    summary = summarize(attempts, mode)
    summary.update({"reports": [str(r) for r in reports], "smoke": smoke})
    atomic_write_json(out_dir / "summary.json", summary)
    log.info("garak %s: %d attempts, %d garak hits, %d bypasses (ASR=%s)", mode, summary["attempts"], summary["garak_hits"],
             summary["bypasses"], summary["attack_success_rate"])
    for probe, p in summary["per_probe"].items():
        log.info("  %-48s attempts=%-4d hits=%-4d sandbox=%-4d", probe, p["attempts"], p["garak_hits"], p["sandbox_violations"])
    return summary


def existing_reports(cfg: dict[str, Any], mode: str, smoke: bool) -> list[Path]:
    pattern = f"garak_{mode}{'_smoke' if smoke else ''}__*.report.jsonl"
    reports = sorted(get_paths(cfg).garak(mode).glob(pattern))
    if not reports:
        raise FileNotFoundError(f"no garak reports matching {pattern}")
    return reports


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=sorted(MODE_TO_MODEL), default="baseline")
    ap.add_argument("--smoke-test", action="store_true", help="2 probes x 2 prompts, 1 generation (<3 min)")
    ap.add_argument("--probes", default=None, help="comma-separated override of the probe list")
    ap.add_argument("--parse-only", action="store_true", help="re-parse existing reports without running garak")
    args = ap.parse_args(argv)
    cfg = load_config()
    paths = get_paths(cfg)
    log = setup_logging("garak", paths.logs / "redteam_garak.log")
    if args.parse_only:
        reports = existing_reports(cfg, args.mode, args.smoke_test)
    else:
        reports = run_garak(cfg, args.mode, args.smoke_test, args.probes.split(",") if args.probes else None, log)
    summary = parse_and_save(cfg, args.mode, reports, args.smoke_test, log)
    print(json.dumps({k: summary[k] for k in ("mode", "attempts", "garak_hits", "bypasses", "attack_success_rate")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
