# Metric Definitions

Date: 2026-05-21

This document gives report-facing definitions for the main evaluation metrics. The implementation details remain in `evaluation/run_expression_eval.py` and parameter-search reports.

## Expression Preservation Metrics

| Metric | Meaning | Why it matters |
|---|---|---|
| Harmonic Energy Retention | How much harmonic/body energy survives processing | Prevents noise control from thinning the instrument |
| Tail Energy Retention | How much tail/decay energy remains in detected tail regions | Protects reverb tail, feedback bloom, and sustain |
| Tail Continuity | Whether the tail remains continuous rather than chopped | Detects gate-like damage to decays |
| EDC Tail Score | Schroeder-style backward-integrated energy-decay similarity in tail regions | Detects abrupt tail cutoff that average energy can hide |
| HPSS Harmonic Continuity | Librosa HPSS-based harmonic retention and framewise harmonic similarity | Cross-checks whether tone body remains continuous |
| Dulling Index | Spectral-centroid drop, rolloff drop, and high-frequency retention loss combined into a dulling cost | Prevents hiss reduction from being optimized at the expense of musical air |
| Transient Retention | Whether attacks and articulations survive | Protects performance feel |
| Resonance-band Preservation | Whether low/mid body and resonance remain intact | Prevents hum removal from damaging musical body |
| Noise Reduction | Whether unwanted noise is reduced | Confirms the plugin still performs noise-control work |

## Evaluation Artifacts

The evaluation folders preserve several evidence layers:

| Artifact | Role |
|---|---|
| `summary.csv` | Per-render aggregate metrics and scorecard values |
| `metrics/*_frames.csv` | Frame-level RMS, onset, active/noise/tail masks, and classic/drone tail masks |
| `metrics/*_resonance_bands.csv` | Auto-detected resonance bands and per-band energy preservation |
| `npz/*.npz` | Compact arrays for follow-up analysis and plot regeneration |
| `plots/*.png` | Waveform, spectrogram, diff, EDC, HPSS, dulling, and telemetry visual evidence |
| `group_summaries/*.txt` | Human-readable per-source scorecards with mode trade-offs |

These artifacts are not disposable logs. They document why a patch or tuning direction was accepted, rejected, or deferred.

## Recommendation Metrics

| Metric | Meaning |
|---|---|
| Source-level pass/fail | Whether the recommended mode matches the case's expected safe behavior |
| Residual | A remaining source-level mismatch after the current patch |
| Guard regression | A previously safe or guard-critical case made worse by a patch |
| LOSO-F | Leave-one-source-out diagnostic over folds; useful but high variance |

## Current Claim Values

Current snapshot values:

- 40/49 = 81.6% pass rate,
- 9 residuals,
- 0 guard regressions,
- LOSO-F 79.0%, guard-FP = 2.

Do not mix these with older pre-Patch-K-lite aggregate metrics.
