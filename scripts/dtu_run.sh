#!/usr/bin/env bash
# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
init_run "$@"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then exit 0; fi
shift

 : "${OFFICIAL_DTU_ROOT:?Set OFFICIAL_DTU_ROOT to the official DTU evaluation dataset}"
OFFICIAL_DTU_ROOT="$(cd "$OFFICIAL_DTU_ROOT" && pwd)"
run_dtu_scene() {
    local scan_id="$1"
    shift
    local scene="scan$scan_id" model_path="$OUTPUT_ROOT/scan$scan_id"
    "$PYTHON_BIN" train.py --cfg_files cfg/dtu_mesh.yaml --source_path "$DATA_ROOT/dtu_$scene" --model_path "$model_path" "$@"
    "$PYTHON_BIN" render.py "$model_path" --skip_test --eval_fps
    "$PYTHON_BIN" render.py "$model_path" --skip_test --rgb_only --use_jpg
    "$PYTHON_BIN" extract_mesh.py "$model_path" --save_gpu --use_vert_color --mesh_fname mesh_dense --progressive
    local mesh_dir
    mesh_dir="$(latest_mesh_dir "$model_path")"
    mkdir -p "$mesh_dir/evaluation"
    "$PYTHON_BIN" scripts/dtu_clean_for_eval.py "$DATA_ROOT/dtu_$scene" "$mesh_dir/mesh_dense.ply"
    "$PYTHON_BIN" scripts/dtu_eval/eval.py --data "$mesh_dir/mesh_dense_cleaned_for_eval.ply" \
        --scan "$scan_id" --dataset_dir "$OFFICIAL_DTU_ROOT" --vis_out_dir "$mesh_dir/evaluation"
}
for scene in 24 37 40 55 63 65 69 83 97 105 106 110 114 118 122; do
    run_dtu_scene "$scene" "$@" 2>&1 | tee -a "$OUTPUT_ROOT/results.txt"
done

"$PYTHON_BIN" scripts/dtu_stat.py "$OUTPUT_ROOT"
