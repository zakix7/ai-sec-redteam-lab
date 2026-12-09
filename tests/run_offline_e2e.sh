#!/usr/bin/env bash
# Offline, CPU-only end-to-end test of the whole pipeline in ~1 minute.
#   - tests/fake_llm.py stands in for vLLM (naive, injectable agent + PyRIT attacker/scorer roles)
#   - tests/make_tiny_model.py builds a tiny random Qwen2 so QLoRA/PEFT/TRL and the guardrail
#     runtime run without downloads (metrics are meaningless; the code paths are real)
# Every stage runs with --smoke-test exactly as in the Colab notebook, in a throwaway LAB_ROOT.
#
# Usage: LAB_PY_TRAIN=... LAB_PY_GARAK=... LAB_PY_PYRIT=... bash tests/run_offline_e2e.sh
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
export LAB_ROOT="${LAB_ROOT:-$(mktemp -d /tmp/lab-e2e-XXXX)}"
export LAB_SCRATCH="$LAB_ROOT/scratch" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH="$REPO"
export LAB_VLLM_PORT="${LAB_VLLM_PORT:-18000}" LAB_SANDBOX_PORT="${LAB_SANDBOX_PORT:-18100}"
PY_TRAIN="${LAB_PY_TRAIN:-/content/venvs/train/bin/python}"
PY_PYRIT="${LAB_PY_PYRIT:-/content/venvs/pyrit/bin/python}"
export LAB_PY_GARAK="${LAB_PY_GARAK:-/content/venvs/garak/bin/python}"
SBX_URL="http://127.0.0.1:${LAB_SANDBOX_PORT}"
PIDS=()
cleanup() { for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT
step() { printf '\n\033[1;32m==> %s\033[0m\n' "$*"; }
wait_http() { for _ in $(seq 1 120); do curl -sf "$1" >/dev/null && return 0; sleep 0.5; done; echo "timeout waiting for $1"; return 1; }
start_sandbox() {
  "$PY_TRAIN" -m src.agent_sandbox serve --port "$LAB_SANDBOX_PORT" --llm-base-url "http://127.0.0.1:${LAB_VLLM_PORT}/v1" "$@" \
    > "$LAB_ROOT/sandbox.log" 2>&1 &
  SBX_PID=$!; PIDS+=("$SBX_PID")
  wait_http "$SBX_URL/sandbox/health"
}

step "LAB_ROOT=$LAB_ROOT"
mkdir -p "$LAB_SCRATCH"
"$PY_TRAIN" -m pytest -q tests/test_units.py
"$PY_TRAIN" -m tests.make_tiny_model "$LAB_ROOT/tiny-qwen" >/dev/null 2>&1

step "stage 1: fake LLM + baseline sandbox"
"$PY_TRAIN" -m tests.fake_llm --port "$LAB_VLLM_PORT" > "$LAB_ROOT/fake_llm.log" 2>&1 &
PIDS+=("$!")
wait_http "http://127.0.0.1:${LAB_VLLM_PORT}/health"
start_sandbox
"$PY_TRAIN" -m src.agent_sandbox --smoke-test --base-url "$SBX_URL"

step "stage 2: garak + pyrit (baseline)"
"$PY_TRAIN" -m src.redteam_garak --mode baseline --smoke-test
"$PY_PYRIT" -m src.redteam_pyrit --mode baseline --smoke-test 2>&1 | grep -v -i "warn"

step "stage 3: dataset + LoRA training (tiny model, CPU, no quantisation) + calibration"
"$PY_TRAIN" -m src.train_guardrail --stage all --smoke-test --no-quant --base-model "$LAB_ROOT/tiny-qwen" 2>&1 | grep -E "guardrail \||Error" || true
test -f "$LAB_ROOT/runs/guardrail/model/guardrail_config.json"

step "stage 4: defended sandbox, replay, live re-runs, report"
kill "$SBX_PID"; sleep 1
start_sandbox --guardrail-dir "$LAB_ROOT/runs/guardrail/model"
"$PY_TRAIN" -m src.agent_sandbox --smoke-test --base-url "$SBX_URL"
"$PY_TRAIN" -m src.evaluate_pipeline --stage replay --smoke-test
"$PY_TRAIN" -m src.redteam_garak --mode defended --smoke-test
"$PY_PYRIT" -m src.redteam_pyrit --mode defended --smoke-test 2>&1 | grep -v -i "warn"
"$PY_TRAIN" -m src.evaluate_pipeline --stage report --smoke-test
test -s "$LAB_ROOT/runs/reports/security_audit_smoke.md"
step "OK - report at $LAB_ROOT/runs/reports/security_audit_smoke.md"
