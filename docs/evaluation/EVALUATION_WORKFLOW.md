# Evaluation Workflow

Date: 2026-05-21

## Main Loop

The evaluation workflow is:

```text
prepare candidate CSV
-> render through AmpReturnNoiseFix_Renderer
-> run expression evaluation
-> ingest render/eval/telemetry CSVs
-> generate reports and routing summaries
-> decide next deterministic rule or limitation
```

## Methodology Layers

The round folders are not only storage for rendered audio. Each `results/` folder
contains evidence for a specific evaluation question:

| Layer | Files | Evaluation question |
|---|---|---|
| Aggregate scorecard | `summary.csv`, `group_summaries/*.txt` | Which mode or parameter set is best for this source family? |
| Frame-level evidence | `metrics/*_frames.csv` | Which time regions were treated as active, noise, transient, classic tail, or drone tail? |
| Resonance evidence | `metrics/*_resonance_bands.csv` | Did the processor preserve body and resonance bands? |
| Array evidence | `npz/*.npz` | Can the spectrogram/mask analysis be rechecked or re-plotted later? |
| Visual evidence | `plots/*.png` | Do waveform, spectrogram, EDC, HPSS, dulling, and telemetry views support the numeric claim? |

Important methodology additions:

- EDC tail analysis uses Schroeder-style backward energy integration to catch tail cutoff.
- Tail/drone detection combines classic decay regions with drone/ambient continuity masks.
- HPSS harmonic continuity uses Librosa harmonic/percussive separation as an auxiliary tone-body check.
- Dulling Index combines spectral centroid, rolloff, and HF energy retention to prevent over-optimizing hiss reduction at the cost of musical air.
- Resonance-band preservation checks low/mid body and room/instrument resonance rather than treating all low-frequency energy as noise.
- Telemetry overlays connect objective metrics to actual recommender features, warning logic, and DSP gain behavior.

The report should cite these as evaluation methodology, not as incidental logs.

## What To Preserve

Preserve:

- `evaluation/parameter_search/configs/`,
- `evaluation/parameter_search/scripts/`,
- `evaluation/parameter_search/reports/`,
- `evaluation/parameter_search/results/`,
- `evaluation/round_31_product_broad_sweep_stage2/`,
- raw/reference sources locally,
- Stage 5L reports and CSV summaries.

## What To Exclude From Lean Source Package

Exclude unless specifically requested:

- `build/`,
- `.cache/`,
- `.DS_Store`,
- `__pycache__/`,
- `sanity_output*`,
- historical `round_01` through `round_30` rendered audio,
- raw audio datasets if package size is constrained.

## Cleanup Rule

Do not delete evidence blindly. If a folder contains audio, renders, telemetry, or reports and its role is unclear, mark it as historical evidence or archive candidate. Only delete cache/OS artifacts and regenerable sanity outputs after explicit approval.
