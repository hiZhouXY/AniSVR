# Release preparation notes

This is an initial source snapshot for further curation, not a declaration that
all paper experiments have been reproduced from a fresh installation.

## Scope

Retained the training, rendering, model/CUDA implementation, dataset configurations,
mesh extraction and evaluation utilities found in the development codebase.
The retained file set follows SVRaster's runtime layout. Additional retained
AniSVR utilities are the shared result aggregator and the two-panel appendix plot.

Excluded experiment outputs, figures, checkpoints, cached/build files, compiled
extensions, temporary statistics scripts, ordering/debug/profiling experiments,
local analysis documents, old upstream paper assets, and the unused custom
COLMAP conversion directory. Dataset files and symlinks are not packaged.

## Release-only edits

- Added AniSVR installation/usage documentation and explicit upstream attribution.
- Replaced server-specific batch runners with configurable dataset paths, quoted
  arguments, failure propagation and retained checkpoints; removed host shutdowns.
- Updated mesh runners to use iteration-specific extraction directories.
- Unified dataset summaries through the existing result aggregator.
- Made appendix plotting paths relative/configurable.
- Removed the training entry point's accidental tutorial-output configuration
  fallback and the import-path diagnostic print. Runtime model/CUDA source and
  scheduler behavior were otherwise preserved.
- Consolidated runtime, viewer and mesh-culling dependencies in a single root requirements.txt.

## Before public publication

Add the final paper metadata, project/model links and citation. Verify installation
in a clean environment and run representative scene training, rendering and
quantitative/mesh evaluation. Review exact dataset configurations against the
final paper experiments. Pin dependency versions/commits after that validation,
and complete a third-party license review for bundled evaluation utilities.

No GitHub remote is configured by release preparation. A directory named AniSVR
has been prepared for continued work; add the intended hosting remote when ready.
