#!/usr/bin/env bash
# Restore the NuCLR clone (git-ignored here) at the pinned commit.
# Usage, from 2p_classifier/:   bash exp7_NuCLR/setup_nuclr.sh
# The environment is the separate uv project in exp7_NuCLR/ (pyproject.toml + uv.lock; Python 3.10, torch 2.10,
# numpy 1.23.5, torch_brain 0.2.1), because those pins conflict with the main 2p_classifier project.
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

echo "Next: (cd exp7_NuCLR && uv sync --locked)   # builds exp7_NuCLR/.venv from pyproject.toml + uv.lock"
