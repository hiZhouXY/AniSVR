#!/usr/bin/env python3
"""Shared result aggregation for AniSVR experiments.

The command-line wrappers in this directory only provide a dataset's scene
list and metric kind.  This module writes a machine-readable summary.csv and
summary.json, and prints the same compact Markdown table used by the 3DGS
experiments.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Iterable


NVS_FIELDS = [
    "FPS", "Model Size (GB)", "Peak GPU mem. (GB)", "Time (min)",
    "PSNR", "SSIM", "LPIPS", "LPIPS*", "#vox. (M)",
]
MESH_FIELDS = [
    "FPS", "Model Size (GB)", "Peak GPU mem. (GB)", "Time (min)",
    "#vox. (M)",
]
DTU_FIELDS = ["CF-dist", *MESH_FIELDS]
TNT_FIELDS = ["F-score", "Precision", "Recall", *MESH_FIELDS]

TANDT_DB_GROUPS = {
    "T&T AVG": ("train", "truck"),
    "DB AVG": ("drjohnson", "playroom"),
}


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def parse_kv(path: Path) -> dict:
    values = {}
    if not path.is_file():
        return values
    for line in path.read_text(errors="replace").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        number = _number(value.strip())
        values[key.strip()] = number if number is not None else value.strip()
    return values


def _iteration_from_stat(path: Path):
    try:
        return int(path.stem.removeprefix("iter"))
    except ValueError:
        return None


def latest_stat(scene_dir: Path):
    paths = sorted((p for p in scene_dir.glob("test_stat/iter*.json")
                    if _iteration_from_stat(p) is not None),
                   key=_iteration_from_stat)
    if not paths:
        return None, None, {}
    path = paths[-1]
    return _iteration_from_stat(path), path, json.loads(path.read_text())


def _protocol(scene_dir: Path, iteration: int, suffix, metric: str):
    """Select one iteration/protocol for both FPS and quality, without mixing splits."""
    split = "train" if metric in ("dtu", "tnt") else "test"
    pattern = re.compile(rf"^ours_{iteration}(?:_|$)")
    render_root = scene_dir / split
    archived_root = scene_dir / "render_stats" if split == "test" else None
    candidates = {p.stem for p in render_root.glob("ours_*.txt")
                  if pattern.match(p.stem)}
    if archived_root is not None:
        candidates.update(p.stem for p in archived_root.glob("ours_*.txt")
                          if pattern.match(p.stem))
    path = scene_dir / "results.json"
    results = json.loads(path.read_text()) if path.is_file() and metric == "nvs" else {}
    candidates.update(key for key in results if pattern.match(key))
    if suffix is not None:
        key = f"ours_{iteration}{suffix}"
    elif len(candidates) > 1:
        raise ValueError(f"Ambiguous render protocols in {scene_dir}: {sorted(candidates)}. "
                         "Select one explicitly with --suffix (use --suffix '' for unsuffixed).")
    else:
        key = next(iter(candidates), f"ours_{iteration}")
    render_path = render_root / f"{key}.txt"
    if not render_path.is_file() and archived_root is not None:
        render_path = archived_root / f"{key}.txt"
    return (parse_kv(render_path), render_path if render_path.is_file() else None,
            results.get(key, {}), key)


def _checkpoint_size(scene_dir: Path, iteration: int):
    path = scene_dir / "checkpoints" / f"iter{iteration:06d}_model.pt"
    return path.stat().st_size / (1024 ** 3) if path.is_file() else None


def _mesh_metric(scene_dir: Path, iteration: int, metric: str):
    mesh_root = scene_dir / "mesh"
    mesh_dir = mesh_root / f"iter{iteration:06d}"
    # Old extract_mesh.py calls without --iteration wrote mesh/latest.
    # Only use that legacy layout if there are no iteration-specific meshes;
    # otherwise a missing metric must not pick up another iteration's result.
    if not mesh_dir.is_dir() and not any(mesh_root.glob("iter[0-9]*")):
        mesh_dir = mesh_root / "latest"
    if metric == "dtu":
        paths = [mesh_dir / "mesh_dense_cleaned_for_eval.ply.json",
                 mesh_dir / "evaluation/results.json",
                 mesh_root / "tsdf" / "results.json"]
        for path in paths:
            if path.is_file():
                value = json.loads(path.read_text())
                return {"CF-dist": _number(value.get("overall"))}
    if metric == "tnt":
        paths = [mesh_dir / "evaluation/result.json"]
        for path in paths:
            if path.is_file():
                value = json.loads(path.read_text())
                return {
                    "F-score": _number(value.get("f-score")),
                    "Precision": _number(value.get("precision")),
                    "Recall": _number(value.get("recall")),
                }
        csv_path = mesh_root / "tsdf" / "evaluation" / "result.csv"
        if csv_path.is_file():
            with csv_path.open(newline="") as stream:
                value = next(csv.DictReader(stream), {})
            return {
                "F-score": _number(value.get("fscore")),
                "Precision": _number(value.get("precision")),
                "Recall": _number(value.get("recall")),
            }
    return {}


def load_scene(root: Path, scene: str, suffix: str, metric: str):
    scene_dir = root / scene
    iteration, stat_path, stat = latest_stat(scene_dir)
    if iteration is None:
        return None
    render, render_path, results, protocol = _protocol(scene_dir, iteration, suffix, metric)
    ft_report = scene_dir / "finetune_report.json"
    row = {"Scene": scene, "Iteration": iteration,
           "Phase": stat.get("phase", "ft" if ft_report.is_file() else "train"),
           "Protocol": protocol}
    row.update({field: None for field in NVS_FIELDS + ["CF-dist", "F-score",
                                                       "Precision", "Recall"]})
    # Never substitute training-loop FPS or PSNR for formal render/test metrics.
    row["FPS"] = _number(render.get("fps"))
    row["Peak GPU mem. (GB)"] = _number(render.get("peak_mem"))
    row["Time (min)"] = _number(stat.get("elapsed"))
    if row["Time (min)"] is not None:
        row["Time (min)"] /= 60000.0
    row["#vox. (M)"] = _number(stat.get("n_voxels"))
    if row["#vox. (M)"] is not None:
        row["#vox. (M)"] /= 1_000_000.0
    # eval.py historically attached the latest checkpoint size to every iteration.
    # Prefer the checkpoint matching this row's iteration.
    row["Model Size (GB)"] = _checkpoint_size(scene_dir, iteration)
    if row["Model Size (GB)"] is None:
        row["Model Size (GB)"] = _number(results.get("model_size_gb"))
    if row["Model Size (GB)"] is None:
        # Runners persist this value before deleting checkpoints.
        row["Model Size (GB)"] = _number(stat.get("model_size_gb"))

    if metric == "nvs":
        row["PSNR"] = _number(results.get("PSNR"))
        row["SSIM"] = _number(results.get("SSIM"))
        row["LPIPS"] = _number(results.get("LPIPS"))
        row["LPIPS*"] = _number(results.get("LPIPS-corrected"))
    else:
        row.update(_mesh_metric(scene_dir, iteration, metric))
    row["_render_file"] = str(render_path) if render_path else None
    row["_stat_file"] = str(stat_path)
    row["_timing"] = {
        "elapsed_ms": _number(stat.get("elapsed")),
        "raw_elapsed_ms": _number(stat.get("raw_elapsed")),
        "thermal_pause_observed_ms": _number(
            stat.get("thermal_pause_observed")),
        "thermal_pause_excluded_ms": _number(
            stat.get("thermal_pause_excluded")),
        "pause_accounting": stat.get("pause_accounting", "legacy-untracked"),
    }
    return row


def mean(rows: Iterable[dict], field: str):
    values = [_number(row.get(field)) for row in rows]
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def average_row(label: str, rows: list[dict], fields: list[str]):
    row = {"Scene": label, "Iteration": None, "Phase": "aggregate"}
    for field in fields:
        row[field] = mean(rows, field)
    return row


def display(value, field: str):
    if value is None:
        return "N/A"
    if field in ("FPS", "Time (min)"):
        digits = 1
    elif "GB" in field:
        digits = 2
    elif field in ("#vox. (M)", "CF-dist"):
        digits = 3
    else:
        digits = 4
    return f"{value:.{digits}f}"


def _json_row(row, fields):
    return {key: row.get(key) for key in ["Scene", "Iteration", "Phase", "Protocol", *fields]}


def write_summary(root: Path, rows: list[dict], fields: list[str], missing: list[str],
                  groups: list[dict]):
    root.mkdir(parents=True, exist_ok=True)
    output_rows = [_json_row(row, fields) for row in rows + groups]
    with (root / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["Scene", "Iteration", "Phase", "Protocol", *fields])
        writer.writeheader()
        writer.writerows(output_rows)
    with (root / "summary.json").open("w") as stream:
        json.dump({"scenes": [_json_row(row, fields) for row in rows],
                   "aggregates": output_rows[len(rows):],
                   "average": output_rows[-1], "missing": missing,
                   "coverage": {f: sum(row.get(f) is not None for row in rows) for f in fields},
                   "sources": {row["Scene"]: {"stat": row["_stat_file"], "render": row["_render_file"],
                                                   "timing": row["_timing"]}
                               for row in rows}},
                  stream, indent=2, allow_nan=False)

    headers = ["Scene", "Iteration", *fields]
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows + groups:
        values = [row["Scene"], "" if row.get("Iteration") is None else str(row["Iteration"])]
        values.extend(display(row.get(field), field) for field in fields)
        lines.append("| " + " | ".join(values) + " |")
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if missing:
        print(f"\nWarning: missing completed scenes: {', '.join(missing)}")
    incomplete = [row["Scene"] for row in rows if any(row.get(f) is None for f in fields)]
    if incomplete:
        print(f"\nWarning: incomplete metrics: {', '.join(incomplete)}; AVG uses available values per column.")
    print(f"\nSaved {root / 'summary.csv'}")
    print(f"Saved {root / 'summary.json'}")
    print(f"Saved {root / 'summary.md'}")


def run(default_scenes, metric="nvs"):
    parser = argparse.ArgumentParser(description="Aggregate AniSVR experiment results")
    parser.add_argument("result_root", type=Path)
    parser.add_argument("--scenes", nargs="+", default=default_scenes)
    parser.add_argument("--suffix", default=None, help="Exact render suffix; default auto-detects a unique protocol")
    parser.add_argument("--output-dir", type=Path, help="Write summaries here instead of result_root")
    args = parser.parse_args()
    fields = {"nvs": NVS_FIELDS, "dtu": DTU_FIELDS, "tnt": TNT_FIELDS}[metric]
    try:
        rows = [load_scene(args.result_root, scene, args.suffix, metric)
                for scene in args.scenes]
    except (ValueError, OSError) as error:
        parser.error(str(error))
    missing = [scene for scene, row in zip(args.scenes, rows) if row is None]
    rows = [row for row in rows if row is not None]
    if not rows:
        raise SystemExit(f"No completed scenes found under {args.result_root}")
    groups = []
    if metric == "nvs":
        loaded = {row["Scene"]: row for row in rows}
        for label, group_scenes in TANDT_DB_GROUPS.items():
            if set(group_scenes).issubset(args.scenes) and all(
                    scene in loaded for scene in group_scenes):
                groups.append(average_row(label,
                                           [loaded[s] for s in group_scenes], fields))
    groups.append(average_row("AVG", rows, fields))
    write_summary(args.output_dir or args.result_root, rows, fields, missing, groups)


def main():
    # Dataset wrappers pass their own default scene list; this direct entry
    # point is intentionally useful for ad-hoc NVS result roots.
    run(["bonsai", "counter", "kitchen", "room", "bicycle", "garden",
         "stump", "treehill", "flowers"])


if __name__ == "__main__":
    main()
