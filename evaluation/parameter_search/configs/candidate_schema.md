# Candidate Schema

This schema describes rows in parameter-search candidate CSV files.

## Required Fields

| Field | Meaning |
|---|---|
| `candidate_id` | Stable unique row id. Use this to join render, telemetry, evaluation, and listening notes. |
| `round_id` | Experiment round folder name. |
| `case_id` | Source case id. |
| `source_role` | Why this source is included, such as positive control or false-positive guard. |
| `mode` | Plugin mode used for the render. |
| `render_name` | Expected output WAV filename. |
| `priority` | `high`, `medium`, or `low`. |
| `reason` | One-line hypothesis for this candidate. |

## Parameter Fields

Use numeric values when intentionally set. Use `hold` when the value should remain at the
current baseline/session setting.

| Field | Meaning |
|---|---|
| `wet_mix` | Intended wet/dry dose. Telemetry must later confirm `actual_wet_mix`. |
| `threshold_db` | Intended threshold/sensitivity prescription. |
| `release_ms` | Intended smoothing/release value. |
| `high_band_gain_db` | Intended HF protection/suppression-depth value. |

## Listening Note Join

Listening notes should use the same `candidate_id` so they can be joined with objective
metrics.

Initial listening fields:

| Field | Scale |
|---|---|
| `hiss_reduction_audible_0_5` | 0 = none, 5 = strong reduction |
| `hf_air_preserved_0_5` | 0 = very dulled, 5 = fully preserved |
| `attack_preserved_0_5` | 0 = damaged, 5 = fully preserved |
| `pumping_or_musical_noise_0_5` | 0 = clean, 5 = severe artifacts |
| `preferred_over_bypass` | `yes`, `no`, or `uncertain` |

## Rule Extraction Requirement

No parameter value should be promoted into runtime prescription until:

- telemetry confirms the actual parameter value,
- objective metrics show benefit/cost,
- at least one guard source does not regress,
- and listening notes do not contradict the objective interpretation.

Guardrails for Stage 1 are defined in:

```text
evaluation/parameter_search/configs/hisssafe_stage1_guardrails.json
```
