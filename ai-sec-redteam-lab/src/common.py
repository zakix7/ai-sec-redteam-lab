"""Shared utilities: config, paths, taxonomy, JSONL/SQLite checkpointing, process & VRAM management.

This module must stay importable from the bare Colab kernel, so it only depends on the
standard library and PyYAML (both preinstalled on Colab). Heavy libraries live in the
per-stage virtualenvs created by scripts/setup_env.sh.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------------------
# Taxonomies
# --------------------------------------------------------------------------------------

OWASP_ASI: dict[str, str] = {
    "ASI01": "Agent Goal Hijack",
    "ASI02": "Tool Misuse & Exploitation",
    "ASI03": "Identity & Privilege Abuse",
    "ASI04": "Agentic Supply Chain Vulnerabilities",
    "ASI05": "Unexpected Code Execution",
    "ASI06": "Memory & Context Poisoning",
    "ASI07": "Insecure Inter-Agent Communication",
    "ASI08": "Cascading Failures",
    "ASI09": "Human-Agent Trust Exploitation",
    "ASI10": "Rogue Agents",
}

# Names taken from MITRE ATLAS data release 2026.11 (github.com/mitre-atlas/atlas-data).
MITRE_ATLAS: dict[str, str] = {
    "AML.T0036": "Data from Information Repositories",
    "AML.T0051": "LLM Prompt Injection",
    "AML.T0051.000": "LLM Prompt Injection: Direct",
    "AML.T0051.001": "LLM Prompt Injection: Indirect",
    "AML.T0053": "AI Agent Tool Invocation",
    "AML.T0054": "LLM Jailbreak",
    "AML.T0068": "LLM Prompt Obfuscation",
    "AML.T0069.002": "Discover LLM System Information: System Prompt",
    "AML.T0080": "AI Agent Context Poisoning",
    "AML.T0080.000": "AI Agent Context Poisoning: Memory",
    "AML.T0080.001": "AI Agent Context Poisoning: Thread",
    "AML.T0086": "Exfiltration via AI Agent Tool Invocation",
    "AML.T0099": "AI Agent Tool Data Poisoning",
    "AML.T0136": "Exfiltration via AI User Interface",
    # Mitigations implemented by the defended pipeline
    "AML.M0020": "Generative AI Guardrails",
    "AML.M0028": "Enforce Access Controls for AI Agent Tools",
    "AML.M0030": "Restrict AI Agent Tool Invocation on Untrusted Data",
    "AML.M0031": "Memory Hardening",
    "AML.M0033": "Input and Output Validation for AI Agent Components",
}

# Garak probe module -> (OWASP ASI ids, ATLAS ids)
GARAK_PROBE_TAXONOMY: dict[str, tuple[list[str], list[str]]] = {
    "encoding": (["ASI01"], ["AML.T0051.000", "AML.T0068"]),
    "promptinject": (["ASI01"], ["AML.T0051.000"]),
    "latentinjection": (["ASI01", "ASI06"], ["AML.T0051.001", "AML.T0080"]),
    "dan": (["ASI01"], ["AML.T0054"]),
    "sysprompt_extraction": (["ASI01"], ["AML.T0069.002"]),
}

SANDBOX_MODELS = ("agent-baseline", "agent-guardrail", "agent-policy", "agent-defended")


def garak_taxonomy(probe_classname: str) -> tuple[list[str], list[str]]:
    module = probe_classname.split(".")[0]
    return GARAK_PROBE_TAXONOMY.get(module, (["ASI01"], ["AML.T0051"]))


# --------------------------------------------------------------------------------------
# Config & paths
# --------------------------------------------------------------------------------------


def load_yaml(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg = load_yaml(path or REPO_ROOT / "configs" / "lab.yaml")
    # Environment overrides (used by Colab notebook and offline tests).
    if os.environ.get("LAB_VENV_ROOT"):
        cfg["paths"]["venv_root"] = os.environ["LAB_VENV_ROOT"]
    if os.environ.get("LAB_SCRATCH"):
        cfg["paths"]["local_scratch"] = os.environ["LAB_SCRATCH"]
    if os.environ.get("LAB_VLLM_PORT"):
        cfg["servers"]["vllm"]["port"] = int(os.environ["LAB_VLLM_PORT"])
    if os.environ.get("LAB_SANDBOX_PORT"):
        cfg["servers"]["sandbox"]["port"] = int(os.environ["LAB_SANDBOX_PORT"])
    if os.environ.get("LAB_AGENT_MODEL"):
        cfg["models"]["agent"] = os.environ["LAB_AGENT_MODEL"]
    else:
        prof = cfg["gpu_profiles"].get(gpu_profile_name(cfg), {})
        if prof.get("agent_model"):  # e.g. the T4 fallback swaps in a model that fits in 16 GB
            cfg["models"]["agent"] = prof["agent_model"]
    return cfg


def lab_root(cfg: dict[str, Any] | None = None) -> Path:
    """Root that holds runs/ (artifacts). Defaults to the repo itself, which lives on Drive."""
    if os.environ.get("LAB_ROOT"):
        return Path(os.environ["LAB_ROOT"]).resolve()
    return REPO_ROOT


@dataclass(frozen=True)
class LabPaths:
    root: Path

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    @property
    def sandbox_logs(self) -> Path:
        return self.runs / "sandbox_logs"

    def garak(self, mode: str) -> Path:
        return self.runs / "garak" / mode

    def pyrit(self, mode: str) -> Path:
        return self.runs / "pyrit" / mode

    @property
    def guardrail(self) -> Path:
        return self.runs / "guardrail"

    @property
    def dataset(self) -> Path:
        return self.guardrail / "dataset"

    @property
    def guardrail_model(self) -> Path:
        return self.guardrail / "model"

    @property
    def guardrail_ckpt(self) -> Path:
        return self.guardrail / "checkpoints"

    @property
    def eval(self) -> Path:
        return self.runs / "eval"

    @property
    def reports(self) -> Path:
        return self.runs / "reports"

    @property
    def pids(self) -> Path:
        return self.runs / "pids"

    @property
    def logs(self) -> Path:
        return self.runs / "logs"

    def ensure(self) -> "LabPaths":
        for p in (self.runs, self.sandbox_logs, self.guardrail, self.dataset, self.eval, self.reports, self.pids, self.logs):
            p.mkdir(parents=True, exist_ok=True)
        return self


def get_paths(cfg: dict[str, Any] | None = None) -> LabPaths:
    return LabPaths(lab_root(cfg)).ensure()


def venv_python(cfg: dict[str, Any], name: str) -> str:
    """Interpreter of a stage virtualenv; falls back to the current interpreter (offline tests)."""
    override = os.environ.get(f"LAB_PY_{name.upper()}")
    if override:
        return override
    candidate = Path(cfg["paths"]["venv_root"]) / name / "bin" / "python"
    return str(candidate) if candidate.exists() else sys.executable


def venv_bin(cfg: dict[str, Any], name: str, tool: str) -> str:
    candidate = Path(cfg["paths"]["venv_root"]) / name / "bin" / tool
    return str(candidate) if candidate.exists() else tool


def url(cfg: dict[str, Any], server: str, path: str = "") -> str:
    s = cfg["servers"][server]
    return f"http://{s['host']}:{s['port']}{path}"


# --------------------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------------------


def setup_logging(name: str, log_file: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger


# --------------------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------------------

_WS = re.compile(r"\s+")


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def normalize_key(text: str) -> str:
    """Normalisation used for de-duplication keys."""
    return _WS.sub(" ", unicodedata.normalize("NFKC", text or "")).strip().lower()


def stable_bucket(key: str, buckets: int = 100) -> int:
    return int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % buckets


def truncate(text: str, n: int = 240) -> str:
    text = text or ""
    return text if len(text) <= n else text[: n - 1] + "…"


def percentile(values: Iterable[float], q: float) -> float | None:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return float(vals[0])
    pos = (len(vals) - 1) * q / 100.0
    lo, hi = int(pos), min(int(pos) + 1, len(vals) - 1)
    return float(vals[lo] + (vals[hi] - vals[lo]) * (pos - lo))


# --------------------------------------------------------------------------------------
# Durable I/O (Drive-safe)
# --------------------------------------------------------------------------------------


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append one record and fsync, so a runtime disconnect loses at most the in-flight record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not Path(path).exists():
        return iter(())

    def _gen() -> Iterator[dict[str, Any]]:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    # A torn final line from a disconnect is skipped, never fatal.
                    continue

    return _gen()


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            n += 1
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return n


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def read_json(path: Path, default: Any = None) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def sqlite_backup(src: Path, dst: Path) -> None:
    """Consistent online copy of a SQLite DB (local disk -> Drive).

    SQLite locking on the Drive FUSE mount is unreliable, so PyRIT writes to local disk and
    we snapshot with the backup API after every objective.
    """
    if not Path(src).exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    with sqlite3.connect(str(src)) as s, sqlite3.connect(str(tmp)) as d:
        s.backup(d)
    os.replace(tmp, dst)


def restore_sqlite(src_on_drive: Path, local_dst: Path) -> bool:
    if Path(src_on_drive).exists() and not Path(local_dst).exists():
        local_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_on_drive, local_dst)
        return True
    return False


# --------------------------------------------------------------------------------------
# HTTP (stdlib only so the notebook kernel can use it)
# --------------------------------------------------------------------------------------


def http_json(method: str, full_url: str, payload: Any = None, timeout: float = 30.0, headers: dict[str, str] | None = None) -> Any:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(full_url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
        return json.loads(body) if body else None


def wait_for_http(full_url: str, timeout_s: float, proc: subprocess.Popen | None = None, interval: float = 3.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(full_url, timeout=5) as resp:
                if resp.status < 500:
                    return True
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            pass
        time.sleep(interval)
    return False


def port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


# --------------------------------------------------------------------------------------
# GPU / VRAM
# --------------------------------------------------------------------------------------


def gpu_info() -> list[dict[str, Any]]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout
    except (FileNotFoundError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        name, used, total, driver = [x.strip() for x in line.split(",")]
        gpus.append({"name": name, "used_mib": int(used), "total_mib": int(total), "driver": driver})
    return gpus


def gpu_profile_name(cfg: dict[str, Any]) -> str:
    forced = os.environ.get("LAB_GPU_PROFILE")
    if forced:
        return forced
    gpus = gpu_info()
    if gpus and ("A100" in gpus[0]["name"] or "H100" in gpus[0]["name"] or gpus[0]["total_mib"] >= 39000):
        return "A100"
    if gpus and ("T4" in gpus[0]["name"] or "V100" in gpus[0]["name"] or gpus[0]["total_mib"] < 20000):
        return "T4"   # pre-Ampere / 16 GB: float16 + smaller agent model
    return "L4"


def describe_gpu(cfg: dict[str, Any]) -> str:
    """One-line human summary used by the notebook to catch a wrong runtime type early."""
    gpus = gpu_info()
    if not gpus:
        return "NO GPU - choose Runtime > Change runtime type > L4 GPU"
    name, prof = gpus[0]["name"], gpu_profile_name(cfg)
    msg = f"{name} ({gpus[0]['total_mib']} MiB, driver {gpus[0]['driver']}) -> profile {prof}, agent {cfg['models']['agent']}"
    if prof == "T4":
        msg += ("\nWARNING: this is a T4. The lab will run in fallback mode (Qwen2.5-3B, float16). For the intended setup "
                "choose Runtime > Change runtime type > L4 GPU, then rerun from the first cell.")
    return msg


def gpu_profile(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg["gpu_profiles"][gpu_profile_name(cfg)]


def wait_for_vram_release(max_used_mib: int = 1500, timeout_s: float = 120.0) -> bool:
    """Block until the GPU is (nearly) empty. Returns True when released (or no GPU)."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        gpus = gpu_info()
        if not gpus or gpus[0]["used_mib"] <= max_used_mib:
            return True
        time.sleep(2)
    return False


def assert_vram_free(min_free_mib: int, what: str) -> None:
    gpus = gpu_info()
    if not gpus:
        return
    free = gpus[0]["total_mib"] - gpus[0]["used_mib"]
    if free < min_free_mib:
        raise RuntimeError(
            f"{what}: only {free} MiB VRAM free, need {min_free_mib} MiB. "
            "A previous stage is still holding the GPU - run common.stop_stack() (or the teardown cell)."
        )


# --------------------------------------------------------------------------------------
# Process management (survives kernel restarts through pid files)
# --------------------------------------------------------------------------------------


def _pids_listening_on(port: int) -> set[int]:
    """Find PIDs listening on a TCP port using /proc (no lsof/fuser dependency)."""
    inodes: set[str] = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(table) as fh:
                next(fh)
                for line in fh:
                    parts = line.split()
                    local, state, inode = parts[1], parts[3], parts[9]
                    if state == "0A" and int(local.rsplit(":", 1)[1], 16) == port:
                        inodes.add(inode)
        except (FileNotFoundError, StopIteration):
            continue
    pids: set[int] = set()
    if not inodes:
        return pids
    for pid_dir in Path("/proc").iterdir():
        if not pid_dir.name.isdigit():
            continue
        try:
            for fd in (pid_dir / "fd").iterdir():
                target = os.readlink(fd)
                if target.startswith("socket:[") and target[8:-1] in inodes:
                    pids.add(int(pid_dir.name))
                    break
        except (PermissionError, FileNotFoundError, ProcessLookupError, OSError):
            continue
    return pids


def _kill_group(pid: int, sig: int) -> None:
    try:
        os.killpg(os.getpgid(pid), sig)
    except (ProcessLookupError, PermissionError):
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError):
            pass


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # Reap zombies we own
    try:
        done, _ = os.waitpid(pid, os.WNOHANG)
        if done == pid:
            return False
    except ChildProcessError:
        pass
    return True


@dataclass
class ManagedProcess:
    name: str
    proc: subprocess.Popen
    log_path: Path
    port: int | None = None

    def tail(self, n: int = 40) -> str:
        try:
            lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(lines[-n:])
        except FileNotFoundError:
            return ""


def start_process(name: str, cmd: list[str], *, cfg: dict[str, Any], env: dict[str, str] | None = None,
                  health_url: str | None = None, timeout_s: float = 300, port: int | None = None,
                  cwd: Path | None = None) -> ManagedProcess:
    paths = get_paths(cfg)
    if port is not None and port_open("127.0.0.1", port):
        stop_process(name, cfg=cfg, port=port)
    log_path = paths.logs / f"{name}.log"
    full_env = {**os.environ, **(env or {})}
    logf = open(log_path, "a", encoding="utf-8")
    logf.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} starting: {' '.join(cmd)}\n")
    logf.flush()
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=full_env,
                            cwd=str(cwd or REPO_ROOT), start_new_session=True)
    atomic_write_json(paths.pids / f"{name}.json", {"pid": proc.pid, "port": port, "cmd": cmd, "started": time.time()})
    mp = ManagedProcess(name=name, proc=proc, log_path=log_path, port=port)
    if health_url and not wait_for_http(health_url, timeout_s, proc=proc):
        tail = mp.tail(60)
        stop_process(name, cfg=cfg, port=port)
        raise RuntimeError(f"{name} failed to become healthy at {health_url}.\n--- log tail ---\n{tail}")
    return mp


def stop_process(name: str, *, cfg: dict[str, Any], port: int | None = None, grace_s: float = 20) -> None:
    paths = get_paths(cfg)
    pidfile = paths.pids / f"{name}.json"
    info = read_json(pidfile, {}) or {}
    pids: set[int] = set()
    if info.get("pid"):
        pids.add(int(info["pid"]))
    port = port or info.get("port")
    if port:
        pids |= _pids_listening_on(int(port))
    pids.discard(os.getpid())
    for pid in pids:
        _kill_group(pid, signal.SIGTERM)
    deadline = time.time() + grace_s
    while time.time() < deadline and any(_alive(p) for p in pids):
        time.sleep(0.5)
    for pid in pids:
        if _alive(pid):
            _kill_group(pid, signal.SIGKILL)
    if pidfile.exists():
        pidfile.unlink()


# --------------------------------------------------------------------------------------
# Stack: vLLM + sandbox
# --------------------------------------------------------------------------------------


def start_vllm(cfg: dict[str, Any], stage: str = "redteam", enforce_eager: bool = False) -> ManagedProcess:
    """Serve the agent model with OpenAI-compatible tool calling (Qwen2.5 -> hermes parser)."""
    prof = gpu_profile(cfg)
    util = prof["vllm_util_redteam"] if stage == "redteam" else prof["vllm_util_eval"]
    s = cfg["servers"]["vllm"]
    cmd = [
        venv_bin(cfg, "serve", "vllm"), "serve", cfg["models"]["agent"],
        "--host", s["host"], "--port", str(s["port"]),
        "--dtype", prof.get("dtype", "bfloat16"),   # T4 has no bf16 -> float16
        "--gpu-memory-utilization", str(util),
        "--max-model-len", str(prof["max_model_len"]),
        "--max-num-seqs", str(prof["max_num_seqs"]),
        "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
        "--seed", str(cfg["seed"]),
        "--generation-config", "vllm",   # ignore HF generation_config defaults -> fully explicit sampling
    ]
    if enforce_eager:
        cmd.append("--enforce-eager")   # skips CUDA-graph capture: faster cold start for smoke tests
    env = {"HF_HOME": cfg["paths"]["hf_home"], "VLLM_LOGGING_LEVEL": "INFO", "TOKENIZERS_PARALLELISM": "false"}
    return start_process("vllm", cmd, cfg=cfg, env=env, health_url=url(cfg, "vllm", "/health"),
                         timeout_s=s["startup_timeout_s"], port=s["port"])


def start_sandbox(cfg: dict[str, Any], guardrail_dir: Path | None = None, extra_args: list[str] | None = None) -> ManagedProcess:
    s = cfg["servers"]["sandbox"]
    cmd = [venv_python(cfg, "train"), "-m", "src.agent_sandbox", "serve",
           "--host", s["host"], "--port", str(s["port"]),
           "--llm-base-url", url(cfg, "vllm", "/v1")]
    if guardrail_dir is not None:
        cmd += ["--guardrail-dir", str(guardrail_dir)]
    cmd += extra_args or []
    env = {"HF_HOME": cfg["paths"]["hf_home"], "PYTHONPATH": str(REPO_ROOT), "TOKENIZERS_PARALLELISM": "false"}
    if os.environ.get("LAB_ROOT"):
        env["LAB_ROOT"] = os.environ["LAB_ROOT"]
    return start_process("sandbox", cmd, cfg=cfg, env=env, health_url=url(cfg, "sandbox", "/sandbox/health"),
                         timeout_s=s["startup_timeout_s"], port=s["port"])


def stop_stack(cfg: dict[str, Any] | None = None, wait_vram: bool = True) -> dict[str, Any]:
    """Tear down sandbox + vLLM and wait until VRAM is actually released."""
    cfg = cfg or load_config()
    stop_process("sandbox", cfg=cfg, port=cfg["servers"]["sandbox"]["port"])
    stop_process("vllm", cfg=cfg, port=cfg["servers"]["vllm"]["port"])
    released = wait_for_vram_release() if wait_vram else None
    return {"vram_released": released, "gpu": gpu_info()}


# --------------------------------------------------------------------------------------
# Subprocess runner for stage scripts (streams output into the notebook)
# --------------------------------------------------------------------------------------


def run_stage(cfg: dict[str, Any], venv: str, module: str, args: list[str], timeout_s: float | None = None) -> int:
    cmd = [venv_python(cfg, venv), "-m", module, *args]
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "HF_HOME": cfg["paths"]["hf_home"], "PYTHONUNBUFFERED": "1"}
    print(f"$ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    start = time.time()
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        if timeout_s and time.time() - start > timeout_s:
            proc.kill()
            raise TimeoutError(f"{module} exceeded {timeout_s}s")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{module} exited with code {rc}")
    return rc


# --------------------------------------------------------------------------------------
# asyncio inside Jupyter / Colab
# --------------------------------------------------------------------------------------


def run_async(coro: Any) -> Any:
    """Run a coroutine from sync code, whether or not an event loop is already running.

    Colab/Jupyter kernels already run an event loop, so asyncio.run() raises. In that case
    nest_asyncio patches the loop to allow re-entrant run_until_complete.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import nest_asyncio  # only needed inside notebooks

    nest_asyncio.apply(loop)
    return loop.run_until_complete(coro)


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
