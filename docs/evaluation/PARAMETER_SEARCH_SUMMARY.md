# Parameter Search Summary

Date: 2026-05-21

## Purpose

The parameter-search pipeline replaced open-ended manual render comparison with a repeatable loop:

```text
candidate config -> offline render -> expression evaluation -> ingest -> report -> next-batch decision
```

Offline optimization is used for exploration and rule extraction. Final runtime behavior remains deterministic and explainable.

## Public Snapshot Directories

| Path | Role |
|---|---|
| `evaluation/parameter_search/configs/` | Candidate CSVs and guardrail configs |
| `evaluation/parameter_search/scripts/` | Render/evaluate/ingest/report utilities |
| `evaluation/parameter_search/docs/` | Batch-render workflow notes |
| `docs/evaluation/` | Public method and metric summaries |

## Current Stage 5L Result

| Metric | Value |
|---|---|
| Candidate rows | 74 |
| Unique cases | 53 |
| Included/scope-limited sources | 49 |
| Pass rate | 40/49 = 81.6% |
| Residuals | 9 |
| Guard regressions | 0 |
| LOSO-F diagnostic | 79.0%, guard-FP = 2 |

The routing arithmetic and residual grouping are published in:

- [`FINAL_EVALUATION_SNAPSHOT.md`](FINAL_EVALUATION_SNAPSHOT.md)
- [`stage5l_case_results.csv`](stage5l_case_results.csv)

The case table is a compact public evidence layer derived from the final Stage 5L routing
summary. Full telemetry, rendered audio, NPZ arrays, and generated plots remain excluded.

## Historical Experiment Chain

The older HissSafe rounds are important as design history, but they should not be exposed as the current result:

- scalar wet/threshold/HF flatness sweeps were insufficient,
- Candidate A/B and HfAir gate work exposed structural feature needs,
- energy-ratio and event-aware experiments informed later recommender logic,
- Stage 5L is the current snapshot claim source.

Large round folders and joined result tables are excluded from this public repository. Keep them in a separate archive or regenerate them locally when needed.
