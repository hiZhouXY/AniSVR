# AniSVR

Training, rendering and evaluation code for AniSVR, built on
[SVRaster](https://github.com/NVlabs/svraster).

## Repository layout

- `train.py`: scene optimization with anisotropic sparse voxels.
- `render.py`, `eval.py`: held-out rendering and PSNR / SSIM / LPIPS evaluation.
- `extract_mesh.py`: mesh extraction.
- `render_fly_through.py`, `render_by_trace_sdf.py`, `viz.py`: additional rendering and optional viewer.
- `src/`: model, data readers, configuration and utilities.
- `cuda/`: source code for the `anisvr_cuda` extension.
- `cfg/`: dataset configurations.
- `scripts/`: dataset runners, preprocessing, evaluation and result aggregation.

## Installation

Use Linux, an NVIDIA GPU, a compatible C++ compiler, and a CUDA toolkit that matches the selected PyTorch build. Python 3.10 with PyTorch 2.6.0 + CUDA 12.4 was used in the development environment; a fresh installation of this release snapshot still needs end-to-end verification.

```bash
conda create -n anisvr python=3.10 -y
conda activate anisvr
# Example CUDA 12.4 PyTorch build; select a compatible build for your machine.
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
# Install a matching CUDA toolkit/compiler if nvcc is not already available.
pip install -r requirements.txt
pip install -e cuda/ --no-build-isolation
```

Build `anisvr_cuda` from this repository. Compiled libraries, local environments, datasets and checkpoints are not included. Viewer and mesh-culling dependencies are included in the single root `requirements.txt`.

Optional monocular priors require additional dependencies: Depth Anything V2 uses `transformers`; MASt3R requires a separate MASt3R checkout and its dependencies, selected with `--mast3r_repo_path`. Neither is needed for the default NVS setup.

## Data preparation

For Mip-NeRF 360, download the dataset from
[the dataset website](https://jonbarron.info/mipnerf360/). Each scene directory should contain COLMAP camera data and the provided image directories.
Use `images_2` for indoor scenes and `images_4` for outdoor scenes, following SVRaster.
Generic COLMAP captures must use the pinhole camera model.

Other retained dataset entry points follow SVRaster's layouts:

| Runner | `DATA_ROOT` contents | Additional variable |
| --- | --- | --- |
| `mipnerf360_run.sh` | Nine scene directories | — |
| `tandt_db_run.sh` | `train`, `truck`, `drjohnson`, `playroom` | — |
| `dtu_run.sh` | Preprocessed `dtu_scan*` directories | `OFFICIAL_DTU_ROOT` |
| `tnt_run.sh` | `TrainingSet/<scene>` with camera logs | `OFFICIAL_TNT_ROOT` |

The DTU preprocessing helper is `scripts/dtu_preproc.py`; see its `--help` output. DTU mesh evaluation requires the official DTU evaluation files. Tanks and Temples evaluation requires the official scene files, camera logs and per-scene mesh bounding boxes; the retained `scripts/eval_tnt/` tools document the evaluation conventions. The mesh-culling dependencies are already included in the root `requirements.txt`.

## Train, render and evaluate one scene

Run commands from the repository root:

```bash
python train.py --cfg_files cfg/mipnerf360.yaml \
  --source_path /path/to/360_v2/bonsai \
  --image_dir_name images_2 --model_path output/bonsai
python render.py output/bonsai --skip_train --eval_fps
python render.py output/bonsai --skip_train
python eval.py output/bonsai
```

`--eval_fps` records rendering speed and peak GPU memory; the second render call saves the images needed by `eval.py`. LPIPS is reported using both the inherited input convention and the corrected convention. The saved `config.yaml` and checkpoints are used by subsequent rendering commands.

The default anisotropic configuration is defined in `src/config.py`; dataset YAML files and command-line arguments override it. Mesh extraction is available with `python extract_mesh.py MODEL_PATH --help`.

## Mip-NeRF 360 experiments

```bash
# Original 1.0x baseline configuration.
DATA_ROOT=/path/to/360_v2 bash scripts/mipnerf360_run.sh output/mipnerf360/baseline

# Fast setting from the main experiments.
DATA_ROOT=/path/to/360_v2 bash scripts/mipnerf360_run.sh output/mipnerf360/fast_train --sche_mult 0.3

# Additional settings for the appendix.
DATA_ROOT=/path/to/360_v2 bash scripts/mipnerf360_run.sh output/mipnerf360/sche_0.4 --sche_mult 0.4
DATA_ROOT=/path/to/360_v2 bash scripts/mipnerf360_run.sh output/mipnerf360/sche_0.6 --sche_mult 0.6
```

The reduced settings scale the iteration-related hyperparameters by the specified factor relative to the original 1.0x baseline. The inherited implementation also rescales the geometry and spherical-harmonic learning rates inversely with the factor; see the scheduler-scaling block in `train.py` for the exact behavior.
No scheduler behavior has been changed during release preparation.

Batch runners retain checkpoints, stop on errors, and write logs and summaries.
They do not shut down the host. `PYTHON=/path/to/python` selects the interpreter.
To regenerate a summary separately:

```bash
python scripts/mipnerf360_stat.py output/mipnerf360/baseline --suffix ''
```

Use an explicit render suffix when a result directory contains multiple render protocols; `--suffix ''` selects the original unsuffixed protocol.

The shared aggregator writes `summary.csv`, `summary.json` and `summary.md`. `AVG` is the arithmetic mean over available scenes for each metric; check missing scenes and metric coverage in `summary.json` before making comparisons.

## Appendix trade-off figures

Prepare the corresponding SVRaster result summaries separately. Both result roots must contain `fast_train`, `sche_0.4`, `sche_0.6`, and `baseline` directories.

```bash
python scripts/plot_pareto.py \
  --anisvr-root output/mipnerf360 \
  --svraster-root /path/to/svraster/output/mipnerf360 \
  --output fig/mipnerf360_pareto
```

The plotting script reads only the `AVG` rows and writes a two-panel quality–storage / quality–memory figure, standalone panels, and the eight source points. Figures are exported as PDF and PNG. No FPS or CSVR-ft panel is generated.

## Attribution and license

AniSVR builds on [SVRaster](https://github.com/NVlabs/svraster), which incorporates code from [Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and [diff-gaussian-rasterization](https://github.com/graphdeco-inria/diff-gaussian-rasterization).
See [LICENSE](LICENSE) and [LICENSE_inria.md](LICENSE_inria.md). The inherited licenses restrict use to non-commercial research and evaluation; existing source notices are retained.

The DTU evaluation code is adapted from [DTUeval-python](https://github.com/jzhangbs/DTUeval-python). Tanks and Temples evaluation utilities retain their source notices and acknowledgements. External dependencies and datasets remain subject to their respective licenses.

This source release does not contain datasets or pretrained checkpoints.
