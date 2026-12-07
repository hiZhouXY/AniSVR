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

for scene in train truck; do
    run_nvs_scene "$scene" cfg/mipnerf360.yaml --res_downscale 1.0 "$@" 2>&1 | tee -a "$OUTPUT_ROOT/results.txt"
done
for scene in drjohnson playroom; do
    run_nvs_scene "$scene" cfg/deep_blending.yaml --res_downscale 1.0 "$@" 2>&1 | tee -a "$OUTPUT_ROOT/results.txt"
done

"$PYTHON_BIN" scripts/tandt_db_stat.py "$OUTPUT_ROOT"
