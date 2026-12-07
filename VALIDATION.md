# Initial snapshot validation

Validation was performed on 2026-12-07 during source-release preparation.

Passed:

- Python syntax and shell syntax for retained source files.
- Referenced local C++/CUDA headers are present.
- Snapshot hashes match the exported development source, and the development
  files were not modified by preparation.
- Six dataset runners exercised with a mock Python executable: scene counts,
  paths with spaces, training argument forwarding, result aggregation calls,
  retained checkpoints and iteration-specific mesh evaluation paths.
- A simulated training failure propagates through the logging pipeline and
  prevents subsequent rendering.
- Dataset-runner and summary-CLI help entry points.
- Shared result aggregation on the actual nine-scene Mip-NeRF 360 baseline,
  writing to temporary outputs with complete coverage for the plotted metrics.
- Appendix plotting on the actual eight AVG rows, producing two-panel and
  standalone figures (three PDFs and three PNGs) in temporary outputs.
- Evaluation entry point (`eval.py --help`) in the development Python environment.

Not verified:

- A clean environment installation and rebuild of `anisvr_cuda`.
- GPU training, rendering, mesh extraction or viewer operation. The current host
  reports no available CUDA GPU. The inherited `octree_utils` module initializes
  CUDA at import time, so even `--help` for model-dependent entry points is blocked
  by this environment condition.
- Full dataset runs or reproduction of all reported paper metrics.

Original license files and inherited source notices are preserved byte-for-byte;
upstream trailing whitespace is intentionally retained.
