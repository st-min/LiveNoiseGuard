# Parameter Search Scripts

Scripts stay small and data-oriented. No runtime plugin dependencies.
Python analysis dependencies currently used: numpy and pandas.

## Implemented Scripts

### `ingest_sweep_results.py`

Joins candidate config, evaluator `summary.csv`, telemetry CSVs, and optional listening notes
into one flat result CSV. One output row per candidate.

New status columns produced:

| Column | Meaning |
|---|---|
| `wet_mix_check` | `ok`, `mismatch`, `missing`, `hold`, or `unparseable` |
| `data_completeness` | `complete`, `missing_telemetry`, `missing_summary`, or `missing_both` |
| `ready_for_listening` | `True` when summary and telemetry are present and wet_mix_check passes |
| `actual_wet_mix_error` | `actual - intended` wet mix; NaN when `wet_mix` is `hold` |

Missing summary or telemetry rows are reported as `WARNING` lines to stderr, not silently
dropped. The output CSV still includes one row per candidate even when data is missing.

Telemetry means are computed after `time_sec > 1.0` and, when available,
`v2_dry_path_rms > 0.001`. This prevents pre-roll/silence frames from diluting HissSafe
diagnostics such as `level_match_gain`, `hiss_level`, and sub-band gain means.

### `pareto_report.py`

Takes the flat result CSV and produces a markdown report. Sections:

1. **Prevalidation** — checks whether the primary metric (`hf_hiss_active_reduction_db`)
   responds to the wet-mix range before trusting it as an optimization objective. Uses
   `prevalidation` block from the guardrails JSON. Reports PASS/FAIL and explains what a
   FAIL means for metric trust.

2. **Ranked Candidates** — full candidate table sorted by Pareto frontier, then guardrail
   flags, then benefit.

3. **Guardrail Violations** — candidates that regress on TS003 harmonic/transient/dulling
   thresholds or have a wet-mix mismatch. Must be reviewed before rule extraction.

4. **Recommended Listening Candidates** — a short list of candidates worth auditioning,
   selected by: best Pareto-frontier candidate per case, guardrail suspects, and the
   candidate nearest the dose-response knee. Listening is a gate and metric-falsification
   check, not a score weight.

New columns in the ranked table when available:

| Column | Meaning |
|---|---|
| `wet_mix_check` | From ingestion: engineering check for actual vs intended wet mix |
| `data_completeness` | From ingestion: completeness status |
| `ready_for_listening` | From ingestion: whether this candidate is safe to audition |
| `metric_listening_disagreement` | `metric_underreports` or `metric_overreports` when listening notes exist |

## Usage

Run after Round 06 renders and evaluations exist:

```bash
# Step 1: join config + evaluator results + telemetry + listening notes
python3 evaluation/parameter_search/scripts/ingest_sweep_results.py \
  --config evaluation/parameter_search/configs/hisssafe_stage1_wet_sweep.csv \
  --results-root evaluation/round_06_hiss_prescription_sweep/results \
  --telemetry-root evaluation/round_06_hiss_prescription_sweep/telemetry \
  --listening-notes evaluation/parameter_search/configs/listening_notes_template.csv \
  --output evaluation/parameter_search/results/hisssafe_stage1_wet_sweep_results.csv

# Step 2: generate Pareto / guardrail / listening report
python3 evaluation/parameter_search/scripts/pareto_report.py \
  --input evaluation/parameter_search/results/hisssafe_stage1_wet_sweep_results.csv \
  --guardrails evaluation/parameter_search/configs/hisssafe_stage1_guardrails.json \
  --output evaluation/parameter_search/reports/hisssafe_stage1_wet_sweep_pareto.md
```

## Prevalidation Step (Run First)

Before rendering all 12 candidates, render HS001 at wet=0.00 and wet=0.88 only. Run ingest
and pareto with just those two rows. Check the prevalidation section:

- **PASS**: metric responds to wet-mix change → proceed with full sweep.
- **FAIL + listening agrees with metric**: metric is simply not sensitive enough in this
  range; still proceed but treat the primary metric as weak.
- **FAIL + listening shows clear improvement at high wet**: metric is not perceptually
  aligned; fix or replace `hf_hiss_active_reduction_db` before running Stage 2.

## Planned Scripts

- `recommend_next_batch.py`: propose the next small render batch from uncertain or
  high-value regions of the parameter space.
