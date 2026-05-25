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

## Current HissSafe Status

HissSafe has moved beyond simple parameter prescription sweeps. The recent chain:

1. Stage 1 wet-mix sweep: wet alone did not solve the HS001/TS003 tradeoff.
2. Stage 2 `thresholdDb` sweep: non-binding for the core issue.
3. Stage 3 `highBandGainDb` / floor diagnostics: exposed protection-stack and DD/MMSE bottlenecks.
4. Candidate B `prevPosteriorSnr` cap: broke DD `xi` feedback but did not fully solve evaluation outcome.
5. Candidate A-expanded tracker fix: improved flat-HF tracking but exposed TS003 HfAir false positives.
6. Stage 4 HfAir threshold `0.65`: current operating point.
7. Stage 5 HfAir threshold `0.62`: failed by collapsing HS001 HfAir tracking.
8. Stage 6 smoothed HfAir gate: failed due to silence pre-warm and TS003 onset behavior.

Current conclusion:

> Scalar `hfAirFlatness` tuning is exhausted. The next HissSafe experiment should use a structural gate, especially HfAir-vs-HfMid energy ratio, for Candidate A-expanded tracker activation.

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

## Current Next Experiment

Do not continue scalar HfAir threshold or smoothing-time sweeps as the primary path.

Next design target:

```text
Candidate A-expanded HfAir tracker gate =
    flatness evidence
    AND energy-ratio / structural evidence
```

The first question for the next thread is whether existing `FeatureState` / telemetry already exposes HfMid and HfAir energy, or whether a minimal feature/telemetry addition is required.
