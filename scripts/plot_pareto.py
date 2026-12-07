#!/usr/bin/env python3
"""Plot AniSVR/SVRaster scheduler sweeps using only summary.csv AVG rows.

Both result roots contain fast_train (0.3x), sche_0.4 (0.4x),
sche_0.6 (0.6x), and baseline (1x). Write a two-panel figure,
two standalone figures (PDF/PNG), and the eight source points (CSV).
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


RUNS = ((0.3, "fast_train"), (0.4, "sche_0.4"),
        (0.6, "sche_0.6"), (1.0, "baseline"))
METRICS = {"psnr": "PSNR", "model_size": "Model Size (GB)",
           "peak_memory": "Peak GPU mem. (GB)"}
STYLES = {
    "SVRaster": dict(color="#1f77b4", marker="o", linestyle="-"),
    "AniSVR": dict(color="#ff7f0e", marker="X", linestyle="--"),
}
PANELS = (
    ("model_size", r"Model size (GB)$\downarrow$", "Storage"),
    ("peak_memory", r"Peak GPU memory (GB)$\downarrow$", "Inference memory"),
)


@dataclass(frozen=True)
class Point:
    method: str
    sche_mult: float
    psnr: float
    model_size: float
    peak_memory: float
    source: Path


def load_point(method: str, sche_mult: float, path: Path) -> Point:
    """Use the supplied aggregate directly, without re-averaging scenes."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"Scene", *METRICS.values()}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        rows = [row for row in reader if row["Scene"].strip() == "AVG"]
    if len(rows) != 1:
        raise ValueError(f"{path}: expected exactly one AVG row, found {len(rows)}")
    values = {}
    for field, column in METRICS.items():
        try:
            value = float(rows[0][column])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{path}: AVG {column!r} must be numeric") from error
        if not math.isfinite(value) or (field != "psnr" and value <= 0):
            raise ValueError(f"{path}: invalid AVG {column!r}: {value}")
        values[field] = value
    return Point(method=method, sche_mult=sche_mult, source=path, **values)


def load_points(roots: dict[str, Path]) -> dict[str, list[Point]]:
    points = {}
    errors = []
    for method, root in roots.items():
        points[method] = []
        for mult, run in RUNS:
            try:
                points[method].append(load_point(method, mult, root / run / "summary.csv"))
            except (OSError, ValueError, csv.Error) as error:
                errors.append(f"{method} {mult:g}x: {error}")
    if errors:
        raise ValueError("Cannot plot all eight points:\n  " + "\n  ".join(errors))
    return points


def write_plot_data(points: dict[str, list[Point]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Method", "sche_mult", *METRICS.values(), "Source"])
        for method_points in points.values():
            for point in method_points:
                writer.writerow([point.method, point.sche_mult,
                                 *(getattr(point, field) for field in METRICS),
                                 point.source])
    print(f"[saved] {path}")


def draw_panel(ax, points: dict[str, list[Point]], field: str, label: str) -> None:
    # Connect in scheduler multiplier order.
    for method, method_points in points.items():
        style = STYLES[method]
        ax.plot([getattr(point, field) for point in method_points],
                [point.psnr for point in method_points], label=method,
                **style, markersize=5, linewidth=1.8,
                markerfacecolor="white", markeredgewidth=1.3)
        for point in method_points:
            offsets = {0.3: (0, -17), 0.4: (-8, 5),
                       0.6: (-9, 10), 1.0: (9, 3)}
            dx, dy = offsets[point.sche_mult]
            ax.annotate(f"{point.sche_mult:g}$\\times$",
                        (getattr(point, field), point.psnr),
                        xytext=(dx, dy), textcoords="offset points",
                        ha="right" if dx < 0 else "left" if dx > 0 else "center",
                        color=style["color"], fontsize=8,
                        arrowprops=dict(arrowstyle="-", color=style["color"],
                                        linewidth=0.5, shrinkA=2, shrinkB=4))
    ax.set_xlabel(label)
    ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.55)
    ax.margins(x=0.22, y=0.24)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.ticklabel_format(axis="both", style="plain", useOffset=False)


def save_figure(fig, stem: Path, dpi: int) -> None:
    for extension in ("pdf", "png"):
        path = Path(f"{stem}.{extension}")
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(f"[saved] {path}")
    plt.close(fig)


def plot(points: dict[str, list[Point]], output: Path, dpi: int) -> None:
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 10,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, len(PANELS), figsize=(8, 3.5), sharey=True)
    for index, (ax, (field, label, title)) in enumerate(zip(axes, PANELS)):
        draw_panel(ax, points, field, label)
        ax.set_title(f"({chr(97 + index)}) {title}")
    axes[0].set_ylabel(r"PSNR (dB)$\uparrow$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=[0, 0.10, 1, 1], w_pad=2)
    axes[0].set_ylim(26.6, 27.8)

    save_figure(fig, output, dpi)

    for field, label, title in PANELS:
        fig, ax = plt.subplots(figsize=(4.5, 3.7))
        draw_panel(ax, points, field, label)
        ax.set_title(title)
        ax.set_ylabel(r"PSNR (dB)$\uparrow$")
        ax.legend(frameon=False, loc="upper left")
        fig.tight_layout()
        save_figure(fig, output.with_name(f"{output.name}_{field}_psnr"), dpi)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anisvr-root", type=Path,
                        default=Path("output/mipnerf360"),
                        help="AniSVR root containing the four run directories.")
    parser.add_argument("--svraster-root", type=Path,
                        default=Path("../svraster/output/mipnerf360"),
                        help="SVRaster root containing the four run directories.")
    parser.add_argument("--output", type=Path,
                        default=Path("fig/mipnerf360_pareto"),
                        help="Output filename stem (without an extension).")
    parser.add_argument("--dpi", type=int, default=600, help="PNG resolution (default: 600).")
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    return args


def main() -> None:
    args = parse_args()
    try:
        points = load_points({"SVRaster": args.svraster_root, "AniSVR": args.anisvr_root})
    except ValueError as error:
        raise SystemExit(str(error)) from error
    for method_points in points.values():
        for point in method_points:
            print(f"{point.method:8s} {point.sche_mult:g}x: PSNR={point.psnr:.4f}, "
                  f"size={point.model_size:.4f} GB, memory={point.peak_memory:.4f} GB")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_plot_data(points, args.output.with_name(f"{args.output.name}_data.csv"))
    plot(points, args.output, args.dpi)


if __name__ == "__main__":
    main()
