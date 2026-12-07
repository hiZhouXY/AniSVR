#!/usr/bin/env bash
# Shared helpers for AniSVR dataset runners. Source from a dataset script.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON:-python}"

init_run() {
    if [[ $# -lt 1 || "$1" == --help || "$1" == -h ]]; then
        echo "Usage: DATA_ROOT=/path/to/dataset bash $0 OUTPUT_DIR [training arguments ...]"
        echo "Optional: PYTHON=/path/to/python; checkpoints are retained."
        if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then return 0; fi
        return 2
    fi
    : "${DATA_ROOT:?Set DATA_ROOT to the dataset root}"
    DATA_ROOT="$(cd "$DATA_ROOT" && pwd)"
    mkdir -p "$1"
    OUTPUT_ROOT="$(cd "$1" && pwd)"
    cd "$PROJECT_ROOT"
}

run_nvs_scene() {
    local scene="$1" config="$2"
    shift 2
    local model_path="$OUTPUT_ROOT/$scene"
    "$PYTHON_BIN" train.py --cfg_files "$config" \
        --source_path "$DATA_ROOT/$scene" --model_path "$model_path" "$@"
    "$PYTHON_BIN" render.py "$model_path" --skip_train --eval_fps
    "$PYTHON_BIN" render.py "$model_path" --skip_train
    "$PYTHON_BIN" eval.py "$model_path"
}

latest_mesh_dir() {
    "$PYTHON_BIN" -c 'from pathlib import Path; import sys; paths=[p for p in (Path(sys.argv[1])/"mesh").glob("iter[0-9]*") if p.is_dir() and p.name[4:].isdigit()]; assert paths, "No iteration-specific mesh directory found"; print(max(paths, key=lambda p: int(p.name[4:])))' "$1"
}
