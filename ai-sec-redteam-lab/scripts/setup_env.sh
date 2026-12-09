#!/usr/bin/env bash
# Build the four isolated virtualenvs used by the lab (idempotent, ~6-10 min on a fresh Colab runtime).
#
#   serve  vLLM (torch pinned by vLLM; CUDA variant chosen from the NVIDIA driver)
#   train  transformers / peft / trl / bitsandbytes + FastAPI sandbox + evaluator
#   garak  NVIDIA garak (openai<3, transformers<5.20; CPU torch)
#   pyrit  Microsoft PyRIT from git (openai>=3)
#
# All venvs use a uv-managed CPython 3.12, independent of the Colab kernel's Python.
# Venvs live on local disk (fast); resolved versions are frozen to runs/env/*.lock.txt on Drive.
# Re-run with LAB_USE_LOCKS=1 to reinstall exactly the frozen versions after a disconnect.
#
# Usage: bash scripts/setup_env.sh [all|serve|train|garak|pyrit] ; FORCE=1 rebuilds.
set -euo pipefail

LAB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_ROOT="${LAB_VENV_ROOT:-/content/venvs}"
PY_VER="${LAB_PYTHON:-3.12}"
LOCK_DIR="${LAB_DIR}/runs/env"
ONLY="${1:-all}"
USE_LOCKS="${LAB_USE_LOCKS:-0}"
FORCE="${FORCE:-0}"
mkdir -p "$VENV_ROOT" "$LOCK_DIR"
export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=300

log() { printf '\n\033[1;36m[setup]\033[0m %s\n' "$*"; }

if ! command -v uv >/dev/null 2>&1; then
  log "installing uv"
  python3 -m pip install -q "uv>=0.9"
fi
uv --version
uv python install "$PY_VER" >/dev/null

# ---------------------------------------------------------------- CUDA variant from the driver
DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)"
DRIVER_MAJOR="${DRIVER%%.*}"; DRIVER_MAJOR="${DRIVER_MAJOR:-0}"
if [[ "$DRIVER_MAJOR" -ge 580 ]]; then
  VLLM_VERSION="${VLLM_VERSION:-0.35.0}"; CUDA_VARIANT="${CUDA_VARIANT:-cu130}"
else
  # vLLM 0.32.0 is the last release with CUDA 12.9 binaries.
  VLLM_VERSION="${VLLM_VERSION:-0.32.0}"; CUDA_VARIANT="${CUDA_VARIANT:-cu129}"
fi
log "driver=${DRIVER:-none} -> vLLM ${VLLM_VERSION} (${CUDA_VARIANT})"

spec_hash() { (cat "$LAB_DIR/requirements/$1.in"; echo "$VLLM_VERSION $CUDA_VARIANT $PY_VER $USE_LOCKS") | sha256sum | cut -c1-16; }

venv_ready() {  # $1=name
  local marker="$VENV_ROOT/$1/.lab_ok"
  [[ "$FORCE" != "1" && -f "$marker" && "$(cat "$marker")" == "$(spec_hash "$1")" ]]
}

mark_ready() {
  spec_hash "$1" > "$VENV_ROOT/$1/.lab_ok"
  uv pip freeze --python "$VENV_ROOT/$1/bin/python" > "$LOCK_DIR/$1.lock.txt"
  log "$1 ready; frozen to runs/env/$1.lock.txt"
}

new_venv() {
  [[ -x "$VENV_ROOT/$1/bin/python" && "$FORCE" != "1" ]] || uv venv -q --clear -p "$PY_VER" "$VENV_ROOT/$1"
}

reqs_for() {  # use frozen lock when requested and available
  local name=$1
  if [[ "$USE_LOCKS" == "1" && -f "$LOCK_DIR/$name.lock.txt" ]]; then echo "$LOCK_DIR/$name.lock.txt"; else echo "$LAB_DIR/requirements/$name.in"; fi
}

# ---------------------------------------------------------------- serve (vLLM)
setup_serve() {
  venv_ready serve && { log "serve already set up"; return; }
  new_venv serve
  local py="$VENV_ROOT/serve/bin/python" req
  req="$(reqs_for serve)"
  if [[ "$req" == *.in ]]; then
    if [[ "$CUDA_VARIANT" == "cu130" ]]; then
      # vLLM's default PyPI wheels target CUDA 13.0 and PyPI's torch 2.14.0 is a CUDA 13.0 build.
      # Do NOT pass --torch-backend here: it routes torchaudio to the PyTorch index, which lacks
      # the torchaudio==2.11.1 that vLLM 0.35 pins (it only exists on PyPI).
      uv pip install --python "$py" "vllm==${VLLM_VERSION}"
    else
      uv pip install --python "$py" "vllm==${VLLM_VERSION}" \
        --extra-index-url "https://wheels.vllm.ai/${VLLM_VERSION}/${CUDA_VARIANT}" --torch-backend="$CUDA_VARIANT"
    fi
  elif [[ "$CUDA_VARIANT" == "cu130" ]]; then
    uv pip install --python "$py" -r "$req"
  else
    uv pip install --python "$py" -r "$req" --torch-backend="$CUDA_VARIANT" \
      --extra-index-url "https://wheels.vllm.ai/${VLLM_VERSION}/${CUDA_VARIANT}"
  fi
  # Optional pre-compiled kernels (FlashInfer cubins etc.); serving still works without them.
  "$VENV_ROOT/serve/bin/vllm" download-kernels || echo "[setup] warning: 'vllm download-kernels' failed; kernels will JIT at startup"
  "$py" -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
  mark_ready serve
}

# ---------------------------------------------------------------- train (QLoRA + sandbox + eval)
setup_train() {
  venv_ready train && { log "train already set up"; return; }
  new_venv train
  local py="$VENV_ROOT/train/bin/python"
  if [[ "$CUDA_VARIANT" == "cu130" ]]; then
    # Same torch build as the vLLM venv: PyPI's torch 2.14.0 targets CUDA 13.0 (driver R580).
    # Newer PyPI torch builds target CUDA 13.2, which an R580 driver does not fully support.
    if [[ "$(reqs_for train)" == *.in ]]; then
      uv pip install --python "$py" -r "$(reqs_for train)" "torch==2.14.0"
    else
      uv pip install --python "$py" -r "$(reqs_for train)"
    fi
  else
    uv pip install --python "$py" -r "$(reqs_for train)" --torch-backend=auto
  fi
  "$py" -c "import torch, transformers, peft, trl, bitsandbytes, fastapi; print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__, '| trl', trl.__version__, '| bnb', bitsandbytes.__version__, '| cuda', torch.cuda.is_available())"
  mark_ready train
}

# ---------------------------------------------------------------- garak
setup_garak() {
  venv_ready garak && { log "garak already set up"; return; }
  new_venv garak
  local py="$VENV_ROOT/garak/bin/python"
  uv pip install --python "$py" -r "$(reqs_for garak)" --torch-backend=cpu
  "$py" -m garak --version | tail -1
  mark_ready garak
}

# ---------------------------------------------------------------- pyrit
PYRIT_REPO="https://github.com/microsoft/PyRIT.git"   # maintained repo, NOT the archived Azure/PyRIT
PYRIT_REF="${PYRIT_REF:-v1.2.1}"

setup_pyrit() {
  venv_ready pyrit && { log "pyrit already set up"; return; }
  new_venv pyrit
  local py="$VENV_ROOT/pyrit/bin/python" src="$VENV_ROOT/_src/PyRIT"
  # PyRIT's build backend refuses to build from a "dirty" git tree, and uv's git cache adds a
  # marker file to its checkouts, so `uv pip install git+...` fails. A fresh shallow clone is
  # clean and builds fine (and is ~3x faster than pip resolving the git URL).
  rm -rf "$src" && mkdir -p "$VENV_ROOT/_src"
  git -c advice.detachedHead=false clone -q --depth 1 --branch "$PYRIT_REF" "$PYRIT_REPO" "$src"
  if [[ "$(reqs_for pyrit)" == *.lock.txt ]]; then
    uv pip install --python "$py" -r "$(reqs_for pyrit)"
  else
    uv pip install --python "$py" "$src" nest_asyncio pyyaml httpx
  fi
  "$py" -c "import pyrit, nest_asyncio; from pyrit.executor.attack import CrescendoAttack, RedTeamingAttack; print('pyrit', pyrit.__version__)"
  mark_ready pyrit
}

case "$ONLY" in
  all)   setup_serve; setup_train; setup_garak; setup_pyrit ;;
  serve) setup_serve ;;
  train) setup_train ;;
  garak) setup_garak ;;
  pyrit) setup_pyrit ;;
  *) echo "unknown target $ONLY"; exit 2 ;;
esac

python3 - "$VENV_ROOT" "$LOCK_DIR" "$VLLM_VERSION" "$CUDA_VARIANT" "${DRIVER:-none}" <<'PY'
import json, sys, time, pathlib
root, lock_dir, vv, cv, drv = sys.argv[1:]
manifest = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "venv_root": root, "vllm_version": vv,
            "cuda_variant": cv, "driver": drv,
            "venvs": sorted(p.parent.parent.name for p in pathlib.Path(root).glob("*/bin/python"))}
pathlib.Path(lock_dir, "manifest.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2))
PY
log "done"
