# Evaluation Tools

This folder contains the public evaluation tooling for LiveNoiseGuard.

Included:

- expression-preservation evaluation scripts
- optional descriptor extraction helpers
- parameter-search scripts and batch configuration templates
- lightweight documentation for the render/evaluate/ingest workflow

Excluded:

- rendered WAV files
- original/source datasets
- NPZ analysis artifacts
- generated plots
- large per-round telemetry folders
- capstone listening packages

The intended workflow is:

```text
render with plugin or offline renderer
  -> run expression-preservation evaluation
  -> ingest CSV results
  -> compare mode/parameter candidates
  -> translate useful findings back into deterministic runtime rules
```

Runtime audio processing must remain real-time safe and explainable. Offline ML or parameter optimization is used only as an analysis aid.
