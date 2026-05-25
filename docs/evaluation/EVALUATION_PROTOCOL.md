# Evaluation Protocol — AmpReturnNoiseFix

**Version:** 1.0
**Status:** Active
**Applies to:** All evaluation rounds, all plugin modes

---

## 1. Purpose

This evaluation measures **expression preservation** alongside noise suppression. It does not treat maximum denoising as the success criterion.

A mode that removes all noise but truncates a reverb tail, dulls pick attack, kills harmonic body, or strips high-frequency air is considered a failure on the primary criterion of this project.

Expression dimensions this protocol explicitly tracks:

| Dimension | Example musical content |
|-----------|------------------------|
| Attack | Pick transients, bow attack, hammer-on onset |
| Sustain | Held note body, chord decay, bowed tone |
| Resonance | Room ring, instrument body resonance, sympathetic strings |
| Reverb tail | Natural or induced reverb, spring/plate trail |
| Drone | Sustained fundamental, open-string pedal, organ pad |
| Harmonic body | Overtone structure, spectral character, timbre |
| HF air | Pick shimmer, cymbal texture, breath, rosin noise-but-music |

Unwanted content this protocol tracks for reduction:

- 50/60 Hz mains hum and harmonics
- Broadband high-frequency hiss
- Burst/click noise
- Low-level room steady-state noise floor

A valid result shows that unwanted content is reduced while expression dimensions are retained above an acceptable threshold. The evaluation is not considered successful if only one side is measured.

---

## 2. Evaluation Sequence

Each evaluation round follows this order. Steps marked (optional) may be skipped if not applicable.

```
1. Prepare source WAV
   └── capture or synthesize test material
   └── (optional) prepend sync pulse

2. Render through plugin modes
   └── DAW or Standalone app
   └── one render per mode: bypass, peg, humsafe, hisssafe, tailsafe, balanced
   └── export each as flat stereo WAV at session sample rate

3. Export telemetry CSV
   └── plugin writes timestamped feature/state log during render
   └── one CSV per session or render

4. Run Python evaluation
   └── evaluation/run_expression_eval.py
   └── input: source + render pairs
   └── outputs: metrics JSON, alignment_report.csv, plots

5. Inspect with Sonic Visualiser
   └── load source + renders side by side
   └── load or create .svl annotation layer
   └── mark events using the label vocabulary (Section 6)

6. (Optional) Essentia descriptor pass
   └── run offline Essentia analysis on source and renders
   └── extract pitch stability, spectral centroid, onset density, etc.
   └── append to analysis/ folder

7. Produce scorecard and report
   └── complete round_NN/results/scorecard.csv
   └── complete round_NN/listening_notes/notes.md using template (Section 10)

8. Repeat for 2–3 rounds
   └── round_01: initial controlled listening/evaluation
   └── round_02: targeted correction after round_01 findings
   └── round_03: (optional) final correction and re-evaluation
```

---

## 3. Folder Structure

Each round is a self-contained directory. Do not mix material across rounds.

```
evaluation/
  round_01/
    sources/            # original unprocessed WAV files
    renders/            # plugin-processed WAV files (one per mode)
    telemetry/          # CSV logs exported from plugin
    annotations/        # Sonic Visualiser .svl annotation files
    analysis/           # Python outputs, optional Essentia outputs
    results/            # scorecard.csv, metrics JSON, plots
    listening_notes/    # notes.md, free-form observations
  round_02/
    ...
  round_03/
    ...
```

Source files in `sources/` should not be modified once a round begins. If a source needs revision, begin a new round.

---

## 4. Render Naming Convention

All renders within a round must use these exact base names. File extensions are lowercase `.wav`.

| Filename | Mode |
|----------|------|
| `reference.wav` | Clean/dry reference (if available; not plugin-processed) |
| `bypass.wav` | Plugin loaded, Bypass mode active |
| `peg.wav` | PEG Baseline mode |
| `humsafe.wav` | Hum-safe mode |
| `hisssafe.wav` | Hiss-safe mode |
| `tailsafe.wav` | Tail-safe mode |
| `balanced.wav` | Balanced mode |

If multiple source clips are evaluated in a round, use a prefix:

```
clip01_bypass.wav
clip01_tailsafe.wav
clip02_bypass.wav
clip02_tailsafe.wav
```

The prefix must match the source filename in `sources/` without extension. Python evaluation will use this prefix to pair sources with renders.

---

## 5. Alignment and Sync Policy

Temporal alignment between source and render is required before any metric computation. Unaligned comparisons produce misleading results.

### Sync Pulse (Preferred for Controlled Sources)

Prepend a brief sync pulse to the source before capture:

- Recommended: 1 kHz sine tone, 20–50 ms, full amplitude, silence-gapped before musical content
- The pulse must be present in both the source file and all renders
- The Python evaluator uses pulse detection as the primary alignment anchor

### Telemetry Latency Metadata

The plugin must report its estimated latency in the telemetry CSV header (field: `est_latency_ms`). Python evaluation reads this as a coarse alignment hint before fine correction.

### Cross-Correlation Fine Alignment

After pulse detection or latency-hint coarse alignment, Python applies cross-correlation on a short pre-music window to resolve sub-sample offsets. This step is mandatory even when a sync pulse is present.

### Alignment Report

Python evaluation outputs `analysis/alignment_report.csv` with the following fields per render:

| Field | Description |
|-------|-------------|
| `render_file` | Filename of the render |
| `coarse_offset_ms` | Offset from pulse detection or latency hint |
| `fine_offset_samples` | Sub-sample correction from cross-correlation |
| `total_offset_ms` | Applied total offset |
| `alignment_confidence` | Low / Medium / High |
| `notes` | Any alignment warning or failure |

Do not proceed to metric computation if `alignment_confidence` is Low without manual inspection.

---

## 6. Sonic Visualiser Annotation Workflow

### Purpose

Sonic Visualiser annotations provide ground-truth region labels on the source recording. These labels allow metric computation to be segmented by content type — e.g., tail retention measured only during `tail_intended` regions.

### Annotation Source

Annotations are placed on the **source** recording, not on renders. A single `.svl` annotation file covers all renders for that clip within a round.

### .svl Reuse Across Plugin Versions

If a source clip is re-rendered in a later round, copy the `.svl` file from the earlier round's `annotations/` folder. Do not re-annotate unless the source file itself changed.

### Label Vocabulary

Use only the following labels in annotation layers. Labels are lowercase with underscores.

**Content type labels (mark what the region is):**

| Label | Meaning |
|-------|---------|
| `tail_intended` | Region where reverb tail, sustain, or drone is the primary musical content |
| `attack` | Region containing a transient onset or pick attack |
| `sustain` | Held tone, bowed note, or chord body |
| `hiss_only` | Region that is clearly hiss with no musical content |
| `hum_only` | Region that is clearly mains hum with no musical content |
| `noise_only` | Generic noise floor; no musical content |

**Artifact labels (mark problems found in renders):**

| Label | Meaning |
|-------|---------|
| `musical_noise_artifact` | Spectral grain or bubbling artifact introduced by processing |
| `dulling` | Perceived loss of HF brightness, air, or harmonic presence |
| `pumping` | Gain-riding artifact; noise gate breath or modulation |
| `bad_cutoff` | Abrupt or audible tail truncation |

Artifact labels are applied to the **render** being inspected, not the source. Use a separate annotation layer per render if annotating artifacts.

### Workflow Steps

1. Open source WAV in Sonic Visualiser
2. Add a Time Instants or Time Regions layer
3. Label regions using the vocabulary above
4. Save as `annotations/<clip_name>_source.svl`
5. (For artifact annotation) duplicate the layer, switch to the render, add artifact labels, save as `annotations/<clip_name>_<mode>.svl`

---

## 7. Telemetry CSV Schema

The plugin exports a CSV log during processing. Each row is one analysis frame.

### Metadata Header

The first rows of the file use a `# key: value` comment format before the data header row.

```
# plugin_version: 0.3.0
# session_id: <uuid or timestamp>
# sample_rate: 48000
# block_size: 512
# fft_size: 2048
# hop_size: 512
# est_latency_ms: 21.3
# routing_mode: Auto
# os: macOS 14.4
```

### Body Fields

| Field | Type | Description |
|-------|------|-------------|
| `time_sec` | float | Frame start time in seconds from session start |
| `sample_index` | int | Corresponding sample index in the render |
| `selected_mode` | string | Active processing mode at this frame |
| `recommended_mode` | string | Mode recommended by the recommendation layer |
| `recommendation_confidence` | float | 0.0–1.0 confidence of recommendation |
| `do_not_overclean` | bool | Protection flag active |
| `risk_overclean_tail` | bool | Tail overclean risk detected |
| `risk_overclean_transient` | bool | Transient overclean risk detected |
| `risk_overclean_hf` | bool | HF overclean risk detected |
| `risk_uncertain_scene` | bool | Scene uncertainty flag |
| `hum_ratio` | float | Estimated hum-band energy ratio |
| `hiss_level` | float | Estimated broadband HF hiss level |
| `transient_density` | float | Transient density in recent window |
| `tail_energy_ratio` | float | Tail/sustain energy relative to signal |
| `resonance_band_energy` | float | Energy in resonance tracking bands |
| `spectral_flatness` | float | Spectral flatness of current frame |
| `flatness_delta` | float | Change in spectral flatness frame-to-frame |
| `zero_crossing_rate` | float | ZCR of current frame |
| `decay_slope` | float | Estimated energy decay slope |
| `tail_score` | float | Composite tail/drone preservation evidence score |
| `structure_persistence` | float | Structured sustain/drone/feedback-bloom persistence score |
| `v2_mean_gain` | float | Mean spectral gain applied by v2 backend |
| `v2_seed_weight` | float | Prior seed weight used in v2 noise estimate |
| `v2_fft_size` | int | FFT size active in v2 backend |
| `v2_onset_active` | bool | Onset detection active flag in v2 backend |
| `est_latency_ms` | float | Plugin-reported latency at this frame (repeat of header) |

Fields not yet implemented in the plugin should be written as empty strings. Do not omit the column.

---

## 8. Core Metrics

All metrics are computed by the Python evaluation pipeline from aligned source/render pairs. Definitions below are the target behavior; see `evaluation/run_expression_eval.py` for implementation.

### Noise Suppression

| Metric | Definition |
|--------|-----------|
| **Noise Reduction (dB)** | Reduction in estimated noise floor energy between source and render, measured in `noise_only` / `hiss_only` / `hum_only` annotated regions |

### Expression Preservation

| Metric | Definition |
|--------|-----------|
| **Harmonic Retention** | Ratio of harmonic-band energy in render vs. source across `sustain` and `attack` regions |
| **Transient Retention** | Ratio of onset-peak amplitude in render vs. source across `attack` regions |
| **Tail Energy Retention** | Ratio of energy in render vs. source across `tail_intended` regions |
| **Tail Continuity** | Temporal smoothness of energy decay in `tail_intended` regions; penalizes abrupt cutoffs |
| **Resonance Preservation** | Energy retention in tracked resonance bands during `sustain` and `tail_intended` regions |

### Derived / Composite

| Metric | Definition |
|--------|-----------|
| **EDC Tail Score** | Energy Decay Curve comparison between source and render in `tail_intended` regions; measures tail shape fidelity |
| **HPSS Harmonic Continuity** | HPSS-derived harmonic component energy retention across full clip |
| **Dulling Index** | Spectral centroid shift in render vs. source across `sustain` regions; positive values indicate HF loss |
| **Overall Expression Score** | Weighted composite of Harmonic Retention, Transient Retention, Tail Energy Retention, Tail Continuity, and Resonance Preservation |

Weights for the Overall Expression Score are defined in `run_expression_eval.py` and should be documented when adjusted.

### Metric Targets

Thresholds below are directional targets, not hard pass/fail criteria. They should be reviewed after round_01 and adjusted if the test material has characteristics that make them unrealistic.

| Metric | Minimum Acceptable |
|--------|-------------------|
| Tail Energy Retention | ≥ 0.80 |
| Transient Retention | ≥ 0.85 |
| Harmonic Retention | ≥ 0.80 |
| Tail Continuity | ≥ 0.75 |
| Dulling Index | < 200 Hz centroid shift |
| Overall Expression Score | ≥ 0.78 |

---

## 9. Scorecard Definition

The scorecard summarizes all modes for a given clip in a single table. It is produced per round and per clip.

### Structure

```
clip:          <clip name>
round:         <round number>
source:        <source filename>
date:          <ISO 8601>
evaluator:     <name or "automated">
```

| Mode | NR (dB) | HarmRet | TransRet | TailRet | TailCont | ResPres | Dulling | ExprScore | vs PEG ExprΔ | vs Bypass ExprΔ |
|------|---------|---------|----------|---------|----------|---------|---------|-----------|--------------|-----------------|
| bypass | — | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.0 | 1.00 | — | — |
| peg | … | … | … | … | … | … | … | … | (baseline) | … |
| humsafe | … | … | … | … | … | … | … | … | Δ vs peg | Δ vs bypass |
| hisssafe | … | … | … | … | … | … | … | … | Δ vs peg | Δ vs bypass |
| tailsafe | … | … | … | … | … | … | … | … | Δ vs peg | Δ vs bypass |
| balanced | … | … | … | … | … | … | … | … | Δ vs peg | Δ vs bypass |

### Rules

- Bypass is the identity reference. Its expression metrics must equal 1.00 by definition (modulo alignment error). If they do not, check alignment before proceeding.
- PEG Baseline is the algorithm comparison target. All other modes are compared against it.
- A mode that improves NR but degrades ExprScore below PEG does **not** earn a positive result. Both columns must be considered together.
- Do not sort modes by NR alone.
- Delta values are signed: positive means improvement over baseline, negative means degradation.

---

## 10. Listening Note Template

Complete one note file per clip per round: `round_NN/listening_notes/<clip_name>_notes.md`.

```markdown
# Listening Notes — <clip name> — Round <NN>

**Date:** YYYY-MM-DD
**Evaluator:**
**Playback system:**
**Reference level (dBFS or monitoring level):**

---

## Overall Impression

[2–3 sentences. What was the overall character of each mode?]

---

## Per-Mode Observations

### bypass
[Baseline description. Is it clean? Any existing noise visible/audible?]

### peg
[Noise reduction effectiveness. Expression cost.]

### humsafe
[Hum removal effectiveness. Low-end thinning? Body loss?]

### hisssafe
[Hiss reduction. HF dulling? Pick attack loss? Air loss?]

### tailsafe
[Tail protection quality. Any residual noise? Acceptable?]

### balanced
[Overall naturalness. Overcleaning? Safe?]

---

## Artifact Checklist

For each mode, note presence (Y/N) and severity (mild/moderate/severe):

| Artifact | bypass | peg | humsafe | hisssafe | tailsafe | balanced |
|----------|--------|-----|---------|---------|---------|---------|
| Tail truncation | | | | | | |
| Residual noise | | | | | | |
| Musical noise | | | | | | |
| Dulling | | | | | | |
| Pumping | | | | | | |
| Latency feel | | | | | | |

---

## Mode Usefulness Ranking

Rank modes for this specific clip/scene from most to least useful for a live performer:

1.
2.
3.
4.
5.

---

## Recommended Next Action

[What should change based on this round? Which mode needs the most attention?]
```

---

## Appendix A: Quick Reference — Per-Round Checklist

```
[ ] Source WAV prepared and placed in round_NN/sources/
[ ] Sync pulse prepended (if controlled source)
[ ] All 6 modes rendered and named correctly in round_NN/renders/
[ ] Telemetry CSV exported to round_NN/telemetry/
[ ] Python evaluation run; alignment_report.csv reviewed
[ ] Sonic Visualiser annotations saved to round_NN/annotations/
[ ] Optional Essentia pass run and outputs saved to round_NN/analysis/
[ ] Scorecard CSV completed in round_NN/results/
[ ] Listening notes completed in round_NN/listening_notes/
[ ] Summary added to TASK_STATUS.md or session notes
```

---

## Appendix B: Python Evaluation Quick Start

```bash
cd evaluation/

# Single clip, all modes
python run_expression_eval.py \
  --source ../evaluation/round_01/sources/clip01.wav \
  --renders ../evaluation/round_01/renders/ \
  --annotations ../evaluation/round_01/annotations/clip01_source.svl \
  --telemetry ../evaluation/round_01/telemetry/session.csv \
  --output ../evaluation/round_01/analysis/

# Results are written to:
#   round_01/analysis/clip01_metrics.json
#   round_01/analysis/alignment_report.csv
#   round_01/analysis/clip01_plots/
```

---

## Appendix C: Metric Weight Reference

Default weights for Overall Expression Score (subject to revision after round_01):

| Component | Default Weight |
|-----------|---------------|
| Harmonic Retention | 0.25 |
| Transient Retention | 0.20 |
| Tail Energy Retention | 0.25 |
| Tail Continuity | 0.20 |
| Resonance Preservation | 0.10 |

Tail and harmonic components together account for 0.80 of the score, consistent with the project's expression-preservation priority.

---

## Appendix D: Evaluation Telemetry Logger

### Overview

`EvaluationTelemetryLogger` captures a CSV of per-FFT-frame plugin state during a recording session. It is disabled by default and adds no overhead when inactive.

Architecture:
- Audio thread → `pushFrame()` → lock-free `AbstractFifo` ring (4096 frames)
- Message thread Timer (2 Hz) → `drainToFile()` → CSV

### How to Start / Stop Logging

Call from the message thread (UI or test harness):

```cpp
// Start: open file, write header, arm timer
processor.startEvaluationLog(
    juce::File("/path/to/telemetry/my_session.csv"),
    "case_01",          // case_id (can be empty)
    "guitar_dry.wav",   // source_file (can be empty)
    false               // syncPulseExpected
);

// Stop: flush remaining frames, close file
processor.stopEvaluationLog();

// Query
bool active = processor.isEvaluationLogging();
```

`releaseResources()` calls `haltLogging()` automatically (safe from any thread).

### Expected CSV Path

Recommended layout for use with the Python evaluator:

```
evaluation/round_00_plugin_sanity/
  renders/<case_id>/<mode>.wav
  telemetry/<case_id>/<mode>.csv    ← one CSV per render
```

### CSV Metadata Header

Each CSV begins with `# key: value` comment lines:

```
# plugin_name: AmpReturnNoiseFix
# sample_rate: 44100.0
# block_size: 512
# plugin_reported_latency_samples: 256
# mode_at_start: TailSafe
# source_file: guitar_dry.wav
# case_id: case_01
# sync_pulse_expected: 0
# est_latency_ms: 5.805
# logging_cadence: one frame per FFT analysis window (~43 Hz at 44100/1024)
time_sec,sample_index,...
```

`plugin_reported_latency_samples` is read by the Python evaluator to compensate for plugin-induced alignment offset.

### CSV Body Columns

| Column | Source |
|--------|--------|
| `time_sec` | totalSamplesProcessed / sampleRate |
| `sample_index` | running sample counter |
| `selected_mode` | currentMode (Bypass/HumSafe/HissSafe/TailSafe/Balanced) |
| `recommended_mode` | ModeRecommender output |
| `recommendation_confidence` | [0, 1] |
| `do_not_overclean` | RecommendationState.doNotOverClean |
| `hum_risk` … `resonance_risk` | RecommendationState risk flags |
| `hum_ratio` … `structure_persistence` | FeatureExtractor snapshot |
| `v2_mean_gain` | V2DiagReport.meanGain |
| `v2_seed_weight` | V2DiagReport.seedWeight |
| `v2_fft_size` | V2DiagReport.activeFftSize |
| `v2_onset_active` | V2DiagReport.onsetActive |
| `est_latency_ms` | derived from v2_fft_size and sample_rate |
| `has_noise_profile` | whether a noise profile is active |
| `capturing_noise` | whether capture mode is armed |
| `dropped_frames_count` | ring-full drops since previous written frame |

### Dropped-Frame Behavior

If the ring buffer fills (audio thread producing faster than the message thread drains), frames are dropped without file IO. `dropped_frames_count` in each written row shows how many frames were dropped immediately before that row. Under normal operation (44100 Hz, 1024-sample hop, 2 Hz drain) the ring holds ≈ 90 seconds of frames — overflow is unlikely except during extreme CPU load.

### Pairing with the Python Evaluator

```bash
python evaluation/run_expression_eval.py \
  --input-root evaluation/round_00_plugin_sanity/renders \
  --output-root evaluation/round_00_plugin_sanity/results \
  --telemetry-root evaluation/round_00_plugin_sanity/telemetry \
  --recursive \
  --score-profile shoegaze
```

The evaluator matches `telemetry/<case_id>/<mode>.csv` to `renders/<case_id>/<mode>.wav` by path structure. Missing telemetry files do not fail evaluation, but when `--telemetry-root` is explicitly provided the evaluator emits `TELEMETRY_MISSING` warnings. The `plugin_reported_latency_samples` header field is used for alignment when present.

---

### Runtime Logging via UI (Pass 6R)

The Standalone app and plugin host now expose a logging button in the **Diagnostics tab**.

**Steps for a real runtime evaluation round:**

1. Open `AmpReturnNoiseFix.app` (Standalone) or load the plugin in a DAW.
2. Navigate to the **Diagnostics** tab.
3. Select the processing mode you want to evaluate (e.g. TailSafe).
4. Click **Start Telemetry Log**.
   - A file picker opens. The default path is:
     `~/Documents/AmpReturnNoiseFix/Telemetry/AmpReturnNoiseFix_<YYYYMMDD_HHMMSS>.csv`
   - Accept the default or choose a custom path.
   - Status label shows **Telemetry: logging** (orange).
5. Play or route audio through the plugin. Record a render in your DAW (or capture from Standalone output).
6. Click **Stop Telemetry Log**.
   - Status label returns to **Telemetry: off**.
   - CSV is flushed and closed.
7. Place the render WAV and telemetry CSV in the evaluation folder:

```
evaluation/round_01_real_runtime/
  renders/<case_id>/<mode>.wav    ← your recorded render
  telemetry/<case_id>/<mode>.csv  ← the saved telemetry CSV
  results/
```

8. Run the evaluator:

```bash
python evaluation/run_expression_eval.py \
  --input-root evaluation/round_01_real_runtime/renders \
  --output-root evaluation/round_01_real_runtime/results \
  --telemetry-root evaluation/round_01_real_runtime/telemetry \
  --recursive \
  --score-profile shoegaze \
  --npz-mode light
```

**Button states:**

| State | Button text | Status label |
|-------|-------------|--------------|
| Idle | Start Telemetry Log | Telemetry: off (blue) |
| Logging | Stop Telemetry Log | Telemetry: logging (orange) |
| Failed to open file | Start Telemetry Log | Telemetry: failed to start (red) |

**Metadata defaults when logging from UI:**
- `case_id`: `manual_session`
- `source_file`: _(empty — fill manually if needed)_
- `sync_pulse_expected`: `0`

These can be changed by calling `startEvaluationLog()` directly from a test harness with explicit values.
