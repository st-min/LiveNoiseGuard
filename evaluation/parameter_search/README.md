# Parameter Search

Offline parameter-search and DSP-diagnostic pipeline for AmpReturnNoiseFix.

The goal is to replace open-ended manual render comparison with small, designed batches:

```text
candidate config -> offline render -> expression evaluation -> ingest -> Pareto/report -> next batch
```

The realtime plugin remains deterministic and explainable. Offline optimization may explore
parameter regions, but final runtime behavior should become bounded rules, not an opaque audio-thread model.

## Folder Layout

| Path | Purpose |
|---|---|
| `configs/` | candidate CSVs and guardrail configs |
| `results/` | joined render/eval/telemetry CSVs |
| `reports/` | Pareto reports, diagnostic notes, listening notes |
| `scripts/` | render/evaluate/ingest/report/recommend utilities |
| `docs/` | workflow notes |

## Main Workflow

Typical batch command:

```bash
env NUMBA_CACHE_DIR=/private/tmp/ampreturn_numba_cache \
    MPLCONFIGDIR=/private/tmp/ampreturn_mpl_cache \
    XDG_CACHE_HOME=/private/tmp/ampreturn_xdg_cache \
    python3 evaluation/parameter_search/scripts/run_parameter_batch.py \
      --config evaluation/parameter_search/configs/<batch>.csv \
      --renderer build/Release/AmpReturnNoiseFix_Renderer \
      --guardrails evaluation/parameter_search/configs/hisssafe_stage1_guardrails.json \
      --score-profile hiss \
      --priority high \
      --eval-root . \
      --overwrite \
      --python python3
```

Use `--dry-run` before real renders when adding a new config.

## Snapshot Hierarchy

This folder preserves experiment history as well as the final capstone snapshot. Stage-numbered
configuration files are not separate current product versions.

Use the following order when interpreting repository claims:

1. `docs/evaluation/FINAL_EVALUATION_SNAPSHOT.md` — current public result and validation boundary.
2. `docs/evaluation/stage5l_case_results.csv` — compact case-level Stage 5L routing evidence.
3. `docs/evaluation/PARAMETER_SEARCH_SUMMARY.md` — method and historical summary.
4. Stage-numbered configs and scripts — development history and reproducibility scaffolding.

## Final Capstone Snapshot

The authoritative capstone result is Stage 5L / Patch K-lite:

| Metric | Value |
|---|---:|
| Candidate rows | 74 |
| Unique rendered cases | 53 |
| Included or scope-limited cases | 49 |
| Source-level routing passes | 40/49 |
| Pass rate | 81.6% |
| Residual mismatches | 9 |
| New guard regressions | 0 |

Patch K-lite is a narrow deterministic post-selection predicate. It changed the RM003a
room-bleed case from a false TailSafe recommendation to Balanced without introducing a new
guard regression in the evaluated set. It is not the broader, deferred Full Patch K.

## Historical HissSafe Experiment Chain

The included Stage 1-11A configurations document how the current implementation was reached:

1. Wet mix, threshold, and high-band sweeps did not solve the hiss-versus-musical-air trade-off.
2. Scalar `hfAirFlatness` tuning was exhausted.
3. HF-air versus HF-mid energy-ratio evidence reduced structured-HF false activation.
4. Candidate-A hysteresis and conditional upward-slew experiments investigated audible gain-bed instability.
5. Stage 11A event-aware stabilization became the practical HissSafe freeze candidate, with residual HH001a wobble documented as a limitation.
6. The later broad-sweep and rule-extraction stages produced bounded runtime rules and Patch K-lite.

These stages are evidence of the engineering process, not competing current claims.

## Important Metrics

Do not use a single metric as the full objective.

Useful HissSafe metrics:

- `hf_hiss_active_reduction_db` — post-level-match, useful but not sufficient.
- `suppression_before_lm_db` — broadband pre-level-match RMS suppression.
- `level_match_compensation_db` — how much output level matching boosted the result.
- `net_suppression_db` — broad net after compensation.
- `hf_mid_gain_blend_db` — HF-mid wet/dry blend estimate.
- `telemetry_v2_mean_gain_hf_mid_mean`
- `telemetry_v2_mean_gain_hf_air_mean`
- `telemetry_v2_mean_xi_hf_mid_mean`
- `telemetry_v2_mean_xi_hf_air_mean`
- `telemetry_v2_mean_gamma_hf_mid_mean`
- `telemetry_v2_mean_gamma_hf_air_mean`
- guardrail status for TS003 and other musical-HF cases.

Older CSVs may have `NaN` for newer telemetry columns. The ingestion path should tolerate missing columns.

## Candidate Config Contract

Each row should identify:

- `candidate_id`
- `round_id`
- `case_id`
- `source_role`
- `mode`
- parameter values such as `wet_mix`, `threshold_db`, `release_ms`, `high_band_gain_db`
- `render_name`
- `priority`
- `reason`

See `configs/candidate_schema.md` for the detailed schema.

## Public Snapshot Boundary

The public repository includes scripts and representative candidate configurations, but excludes
source audio, rendered WAV files, full joined telemetry tables, NPZ arrays, generated plots, and
listening packages. The compact Stage 5L case table allows the reported routing arithmetic to be
checked, but it does not make the full audio experiment independently reproducible.
