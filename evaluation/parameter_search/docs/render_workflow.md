# Offline Render Workflow

Render candidate batches, run evaluation, ingest results, generate Pareto report,
produce ML-ready table, and recommend the next batch — without opening a DAW.

---

## 0. Build the renderer

```bash
cmake -B build -G Xcode -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64"
cmake --build build --config Release --target AmpReturnNoiseFix_Renderer
```

The binary lands at `build/Release/AmpReturnNoiseFix_Renderer`.

Re-run `cmake -B build` whenever `CMakeLists.txt` changes.

---

## 1. Renderer equivalence validation (required before optimization)

Before using offline-renderer output for parameter optimization, verify it matches
the live plugin. Obtain one known-good DAW or Standalone render, then:

```bash
python evaluation/parameter_search/scripts/validate_renderer.py \
  --reference path/to/known_good_daw_render.wav \
  --offline   evaluation/round_06_hiss_prescription_sweep/renders/HS001_tape_hiss_44k/hisssafe_wet088_thr_m38.wav \
  --output-md  evaluation/parameter_search/reports/renderer_validation.md \
  --output-csv evaluation/parameter_search/reports/renderer_validation.csv
```

**Metrics checked:**

| Metric | Pass criterion | Meaning |
|---|---|---|
| `sample_rate_match` | yes | same sample rate |
| `length_diff_samples` | ≤ ±2 | output length must match |
| `rms_ratio_db` | ±1.0 dB | global loudness match |
| `active_rms_ratio_db` | ±1.0 dB | active-frame loudness match |
| `correlation` | > 0.99 | waveform similarity |
| `residual_rms_ratio_db` | < −20 dBr | residual after scalar alignment |
| `coarse_lag_samples` | ≤ ±4 | no alignment offset |

Exit 0 = PASS, exit 1 = REVIEW (soft), exit 2 = error.

---

## 2. Render a candidate batch

### Single candidate (manual)

```bash
build/Release/AmpReturnNoiseFix_Renderer \
  --input   evaluation/round_01_freesound/01_sources_curated/HS001_tape_hiss_44k/reference.wav \
  --output  evaluation/round_06_hiss_prescription_sweep/renders/HS001_tape_hiss_44k/hisssafe_wet088_thr_m38.wav \
  --telemetry evaluation/round_06_hiss_prescription_sweep/telemetry/HS001_tape_hiss_44k/hisssafe_wet088_thr_m38.csv \
  --mode hisssafe \
  --wet-mix 0.88 \
  --threshold-db -38.0 \
  --high-band-gain-db -10.5
```

### HS001 threshold sweep (the current active sweep)

```bash
python evaluation/parameter_search/scripts/run_parameter_batch.py \
  --config    evaluation/parameter_search/configs/hisssafe_stage2_threshold_sweep.csv \
  --renderer  build/Release/AmpReturnNoiseFix_Renderer \
  --guardrails evaluation/parameter_search/configs/hisssafe_stage1_guardrails.json \
  --score-profile hiss \
  --priority  high \
  --eval-root .
```

Add `--dry-run` to print commands without executing.

### Full batch (all priorities)

```bash
python evaluation/parameter_search/scripts/batch_render.py \
  --config   evaluation/parameter_search/configs/hisssafe_stage2_threshold_sweep.csv \
  --renderer build/Release/AmpReturnNoiseFix_Renderer \
  --eval-root .
```

Renders land at:
- `evaluation/<round_id>/renders/<case_id>/<render_name>`
- `evaluation/<round_id>/telemetry/<case_id>/<render_stem>.csv`

Source WAVs are read from:
- `evaluation/round_01_freesound/01_sources_curated/<case_id>/reference.wav`

`batch_render.py` also symlinks `reference.wav` into each `renders/<case_id>/` dir
so the evaluator can compare each render against the source.

---

## 3. Run the expression evaluator

The evaluator compares each render against `reference.wav` in the same folder.

```bash
python evaluation/run_expression_eval.py \
  --input-root      evaluation/round_06_hiss_prescription_sweep/renders \
  --output-root     evaluation/round_06_hiss_prescription_sweep/results \
  --telemetry-root  evaluation/round_06_hiss_prescription_sweep/telemetry \
  --reference-name  reference.wav \
  --score-profile   hiss \
  --recursive
```

This writes a `summary.csv` per case to `results/<case_id>/`.

**Score profiles:** `default`, `tail`, `hiss`, `hum`, `transient`, `shoegaze`.
Choose the profile that matches the noise type of the case being evaluated.

### Per-case score_profile (optional)

Add a `score_profile` column to the candidate CSV to evaluate each case with a
different profile. `run_parameter_batch.py` detects this automatically:

- **Homogeneous batch** (all same profile, or no column): single recursive evaluator pass.
- **Mixed profiles**: one evaluator pass per (case_id, profile) pair.

If all candidates in the sweep share one profile, the column is unnecessary.

---

## 4. Ingest sweep results

Joins candidate config, evaluator summaries, and telemetry into one flat table.

```bash
python evaluation/parameter_search/scripts/ingest_sweep_results.py \
  --config        evaluation/parameter_search/configs/hisssafe_stage2_threshold_sweep.csv \
  --results-root  evaluation/round_06_hiss_prescription_sweep/results \
  --telemetry-root evaluation/round_06_hiss_prescription_sweep/telemetry \
  --output        evaluation/parameter_search/results/hisssafe_stage2_threshold_sweep_joined.csv
```

Optional: add `--listening-notes <path.csv>` to include listening scores.

**Offline vs live telemetry format differences:**

The offline renderer (`AmpReturnNoiseFix_Renderer`) and the live plugin's
`EvaluationTelemetryLogger` produce compatible but not identical CSV files.

| Column | Offline renderer | EvaluationTelemetryLogger |
|---|---|---|
| `level_match_ref_rms` | ✓ present | absent (NaN) |
| `pre_levelmatch_rms`  | ✓ present | absent (NaN) |
| `post_levelmatch_rms` | ✓ present | absent (NaN) |
| `# actual_wet_mix_arg: …` | ✓ in header | absent |
| `# actual_threshold_db_arg: …` | ✓ in header | absent |
| `# actual_release_ms_arg: …` | ✓ in header | absent |
| `# actual_high_band_gain_db_arg: …` | ✓ in header | absent |
| Cadence | block-rate (512 samples) | FFT-frame rate (~43 Hz) |

`ingest_sweep_results.py` handles both formats gracefully: extra columns produce
NaN, and missing header comment keys produce empty strings. The `time_sec > 1.0`
and `v2_dry_path_rms > 0.001` filters work correctly for both.

---

## 5. Generate Pareto report

```bash
python evaluation/parameter_search/scripts/pareto_report.py \
  --input     evaluation/parameter_search/results/hisssafe_stage2_threshold_sweep_joined.csv \
  --guardrails evaluation/parameter_search/configs/hisssafe_stage1_guardrails.json \
  --output    evaluation/parameter_search/reports/hisssafe_stage2_pareto.md
```

---

## 6. Generate ML-ready model table

Produces a clean flat table with clearly labelled sections for future model development.
No model is trained here.

```bash
python evaluation/parameter_search/scripts/make_model_table.py \
  --input      evaluation/parameter_search/results/hisssafe_stage2_threshold_sweep_joined.csv \
  --guardrails evaluation/parameter_search/configs/hisssafe_stage1_guardrails.json \
  --output     evaluation/parameter_search/results/hisssafe_stage2_model_table.csv
```

Output sections:

| Section | Example columns |
|---|---|
| identifiers | `candidate_id`, `case_id`, `source_role`, `mode` |
| parameters | `wet_mix`, `threshold_db`, `release_ms`, `high_band_gain_db` |
| telemetry actuals | `telemetry_actual_wet_mix_mean`, `telemetry_actual_threshold_db_arg` |
| features | `telemetry_hiss_level_mean`, `telemetry_hf_mid_flatness_mean` |
| objectives | `summary_hf_hiss_active_reduction_db`, `summary_dulling_index` |
| guardrails | `guardrail_flags`, `guardrail_pass`, `ready_for_listening` |
| listening | `listening_score`, `listening_notes` (if notes joined) |

---

## 7. Recommend next batch

Rule-based recommender that reads the joined table and proposes the next candidate
CSV with a markdown rationale. No ML is used.

```bash
python evaluation/parameter_search/scripts/recommend_next_batch.py \
  --input      evaluation/parameter_search/results/hisssafe_stage2_threshold_sweep_joined.csv \
  --config     evaluation/parameter_search/configs/hisssafe_stage2_threshold_sweep.csv \
  --guardrails evaluation/parameter_search/configs/hisssafe_stage1_guardrails.json \
  --axis       threshold_db \
  --benefit    summary_hf_hiss_active_reduction_db \
  --cost       summary_dulling_index \
  --output-md  evaluation/parameter_search/reports/next_batch_rationale.md \
  --output-csv evaluation/parameter_search/configs/next_batch_candidates.csv
```

**Decision rules (applied in order):**
1. If data is incomplete, recommend fixing renders/evaluations before expanding.
2. If benefit column is all-NaN, recommend checking the score_profile and evaluator.
3. If guardrail violations detected, recommend guard-source validation first.
4. If benefit range < 0.3 dB across the axis, recommend an orthogonal or diagnostic axis.
5. If benefit is monotone with diminishing returns, recommend narrowing or stopping.
6. If benefit is monotone and still increasing, recommend extending the axis.
7. If benefit peaks in the interior, recommend midpoint refinement.

---

## Renderer: how it works

The renderer instantiates `AmpReturnNoiseFixAudioProcessor` directly (same class used
by the plugin), calls `prepareToPlay`, sets APVTS parameters via raw atomic writes, and
feeds audio through `processBlock` in a loop.

**Latency compensation**: The processor has `kGlobalLatencySamples` of latency
(= `TailSafeBackend::kTailSafeFftSize - 1`). The renderer pads the input with that many
zeros, discards the first `kGlobalLatencySamples` output samples, and writes the
remaining `numSrcSamples` samples. The output WAV is the same length as the input.

**Telemetry**: After each block, the renderer samples V2 diagnostic atomics
(`v2MeanGain`, `v2ActualWetMix`, `v2DryPathRms`, `diagLevelMatchGain`, etc.) and feature
state (`hissLevel`, `hfMidFlatness`, `hfAirFlatness`). These are written to a CSV
compatible with `ingest_sweep_results.py`. The header also echoes the CLI parameter
arguments as comment lines (`# actual_wet_mix_arg: 0.88` etc.) for traceability.

**Parameter defaults**: If a candidate CSV field is `hold`, the parameter is not passed.
The APVTS default is used:

| Parameter | APVTS default |
|---|---|
| `wetMix` | 0.7 |
| `thresholdDb` | −42.0 dB |
| `releaseMs` | 150 ms |
| `highBandGainDb` | −3.0 dB |

---

## Known limitations

- **EvaluationTelemetryLogger not used**: The renderer uses per-block atomic sampling
  (block-rate, ~86 Hz at 512/44100) rather than FFT-frame rate (~43 Hz). The 1-second
  warm-up filter still works correctly.
- **level_match_gain**: Now exposed via `diagLevelMatchGain` public atomic and included
  in telemetry. Pre- and post-level-match RMS are also logged.
- **Mono input**: Mono WAVs are up-mixed to stereo (L=R). Output is always 24-bit
  stereo at the source file's sample rate.
- **GUI headers linked**: `juce_audio_utils` pulls in `juce_gui_basics`. Renderer links
  these but never creates windows. Safe on macOS headless.
- **DSP is identical to the plugin**: `RENDERER_BUILD` only suppresses the editor
  include and `createEditor()` — no DSP differences.
- **No ML yet**: `recommend_next_batch.py` is rule-based. Surrogate / Optuna
  optimization is not implemented. Collect ≥30 data points across 2–3 rounds
  before considering a surrogate model.
