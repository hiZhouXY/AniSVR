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

 : "${OFFICIAL_TNT_ROOT:?Set OFFICIAL_TNT_ROOT to the official Tanks and Temples dataset}"
OFFICIAL_TNT_ROOT="$(cd "$OFFICIAL_TNT_ROOT" && pwd)"
ulimit -n 2048
run_tnt_scene() {
    local scene="$1"
    shift
    local model_path="$OUTPUT_ROOT/$scene"
    "$PYTHON_BIN" train.py --cfg_files cfg/tnt_mesh.yaml --source_path "$DATA_ROOT/TrainingSet/$scene" --model_path "$model_path" "$@"
    "$PYTHON_BIN" render.py "$model_path" --skip_test --eval_fps
    "$PYTHON_BIN" render.py "$model_path" --skip_test --rgb_only --use_jpg
    "$PYTHON_BIN" extract_mesh.py "$model_path" --save_gpu --use_vert_color --mesh_fname mesh_svr \
        --bbox_path "$OFFICIAL_TNT_ROOT/$scene/${scene}_mesh_bbox.txt" --final_lv 11
    local mesh_dir
    mesh_dir="$(latest_mesh_dir "$model_path")"
    "$PYTHON_BIN" scripts/eval_tnt/run.py --dataset-dir "$OFFICIAL_TNT_ROOT/$scene" \
        --traj-path "$DATA_ROOT/TrainingSet/$scene/${scene}_COLMAP_SfM.log" --ply-path "$mesh_dir/mesh_svr.ply"
}
for scene in Courthouse Caterpillar Meetingroom Barn Truck Ignatius; do
    run_tnt_scene "$scene" "$@" 2>&1 | tee -a "$OUTPUT_ROOT/results.txt"
done

"$PYTHON_BIN" scripts/tnt_stat.py "$OUTPUT_ROOT"
