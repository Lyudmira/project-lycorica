#!/usr/bin/env bash
# Bootstrap Miniconda (if needed), create/update conda env from environment.yml,
# sync pins from requirements-dflash.lock.txt (same indexes as SETUP_ENVS.md).
#
# Usage (from repo root):
#   bash install.sh
# Env:
#   MINICONDA_DIR   install location (default: $HOME/miniconda3)
#   CONDA_ENV_NAME  conda env name (default: lycorica)
#   LINK_VENV_DFLASH if 1 (default), symlink .venv-dflash -> that conda env for existing scripts

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

MINICONDA_DIR="${MINICONDA_DIR:-$HOME/miniconda3}"
ENV_NAME="${CONDA_ENV_NAME:-lycorica}"
LINK_VENV_DFLASH="${LINK_VENV_DFLASH:-1}"

die() {
  echo "install.sh: $*" >&2
  exit 1
}

detect_installer() {
  local os arch
  os="$(uname -s)"
  arch="$(uname -m)"
  case "$os:$arch" in
    Linux:x86_64)
      echo "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
      ;;
    Linux:aarch64 | Linux:arm64)
      echo "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-aarch64.sh"
      ;;
    Darwin:arm64)
      echo "https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-arm64.sh"
      ;;
    Darwin:x86_64)
      echo "https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-x86_64.sh"
      ;;
    *)
      die "unsupported platform: $os $arch (install Miniconda manually, then re-run)"
      ;;
  esac
}

ensure_miniconda() {
  if [[ -x "$MINICONDA_DIR/bin/conda" ]]; then
    return 0
  fi
  local url sh
  url="$(detect_installer)"
  sh="$(mktemp /tmp/miniconda_install.XXXXXX.sh)"
  echo "Downloading Miniconda -> $MINICONDA_DIR"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$url" -o "$sh"
  elif command -v wget >/dev/null 2>&1; then
    wget -q "$url" -O "$sh"
  else
    die "need curl or wget to fetch Miniconda"
  fi
  bash "$sh" -b -p "$MINICONDA_DIR"
  rm -f "$sh"
}

# shellcheck source=/dev/null
setup_conda() {
  source "$MINICONDA_DIR/etc/profile.d/conda.sh"
}

accept_conda_tos() {
  # Prevents CondaToSNonInteractiveError on fresh Miniconda when solver pulls defaults / r channels.
  echo "Ensuring Anaconda conda channel Terms of Service are accepted (non-interactive safe)"
  conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
  conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
}

create_or_update_env() {
  # Use -p so the env lands under MINICONDA_DIR/envs/$ENV_NAME regardless of global
  # conda envs_dirs (e.g. a user ~/.condarc may prefer /venv and break install.sh paths).
  local env_prefix="$MINICONDA_DIR/envs/$ENV_NAME"
  if [[ -d "$env_prefix" ]]; then
    echo "Updating conda env $ENV_NAME ($env_prefix) from environment.yml"
    conda env update -p "$env_prefix" -f "$ROOT/environment.yml" --prune
  else
    echo "Creating conda env $ENV_NAME at $env_prefix from environment.yml"
    conda env create -p "$env_prefix" -f "$ROOT/environment.yml"
  fi
}

sync_python_lock() {
  local py="$MINICONDA_DIR/envs/$ENV_NAME/bin/python"
  local uvbin="$MINICONDA_DIR/envs/$ENV_NAME/bin/uv"
  [[ -x "$py" ]] || die "missing interpreter: $py"
  [[ -x "$uvbin" ]] || die "missing uv in conda env $ENV_NAME; check environment.yml"

  echo "Syncing requirements-dflash.lock.txt (PyPI release vLLM + PyTorch cu130)"
  "$uvbin" pip sync "$ROOT/requirements-dflash.lock.txt" \
    --python "$py" \
    --extra-index-url https://download.pytorch.org/whl/cu130 \
    --extra-index-url https://pypi.org/simple \
    --index-strategy unsafe-best-match
}

link_venv_dflash() {
  local target="$MINICONDA_DIR/envs/$ENV_NAME"
  if [[ "$LINK_VENV_DFLASH" != "1" ]]; then
    return 0
  fi
  if [[ -e "$ROOT/.venv-dflash" && ! -L "$ROOT/.venv-dflash" ]]; then
    die ".venv-dflash exists and is not a symlink; remove it or set LINK_VENV_DFLASH=0"
  fi
  ln -sfn "$target" "$ROOT/.venv-dflash"
  echo "Symlinked .venv-dflash -> $target"
}

ensure_miniconda
setup_conda
accept_conda_tos
create_or_update_env
sync_python_lock
link_venv_dflash

echo
echo "Done. Activate with:"
echo "  source \"$MINICONDA_DIR/etc/profile.d/conda.sh\" && conda activate $ENV_NAME"
echo "Or use .venv-dflash (symlink) with existing scripts, e.g.:"
echo "  bash scripts/run_dev.sh"
