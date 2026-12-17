#!/usr/bin/env bash
# Restore the NuCLR clone (git-ignored here) at the pinned commit, and optionally create its own Python 3.10 venv.
# Usage, from 2p_classifier/:   bash exp7_NuCLR/setup_nuclr.sh [venv_dir]
#   venv_dir  optional, e.g. $WS/envs/nuclr on NEMO; skipped when not given.
# The venv is separate from the project env on purpose: nuclr/requirements.txt pins torch 2.10, numpy 1.23.5 and
# torch_brain 0.2.1. Not tested on NEMO yet (Python 3.10 and uv availability there are unconfirmed).
set -euo pipefail

COMMIT=e46b3410ee019fd12a343868181c98fc8c32a578
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$HERE/nuclr"

if [ ! -d "$REPO/.git" ]; then
    git clone https://github.com/nerdslab/nuclr.git "$REPO"
fi
git -C "$REPO" fetch --quiet origin
git -C "$REPO" checkout --quiet "$COMMIT"
echo "nuclr at $(git -C "$REPO" rev-parse --short HEAD)"

if [ $# -ge 1 ]; then
    VENV="$1"
    if command -v uv >/dev/null 2>&1; then
        uv venv "$VENV" -p 3.10
        uv pip install --python "$VENV/bin/python" -r "$REPO/requirements.txt"
    else
        python3.10 -m venv "$VENV"
        "$VENV/bin/pip" install -r "$REPO/requirements.txt"
    fi
    "$VENV/bin/python" -c "import torch, torch_brain; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
fi
