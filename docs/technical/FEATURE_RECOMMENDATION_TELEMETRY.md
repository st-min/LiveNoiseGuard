# Feature, Recommendation, And Telemetry Notes

Date: 2026-05-21

## Feature Clusters

The project should describe features in clusters:

| Cluster | Examples | Product meaning |
|---|---|---|
| Noise character | hum ratio, hiss level, HF flatness, HF-air ratio | What should be reduced |
| Preservation | tail score, structure persistence, tail ratio, resonance energy | What should be protected |
| Motion | transient density, decay slope | Whether processing may clip attacks or tails |
| Recommendation confidence | mode, confidence, risk flags | How strongly the system recommends action |
| Evidence/debug | raw fields and telemetry | Explanation and reproducibility |

## Telemetry Role

Telemetry is evidence, not the product itself. It is used to:

- catch implementation bugs such as OLA gain problems,
- distinguish level-match artifacts from true suppression,
- inspect HissSafe high-frequency behavior,
- support reproducible parameter-search reports,
- justify why broad claims are limited.

## Report Wording

Use:

- "expression-preserving live noise-control assistant",
- "OM-LSA-inspired practical approximation" where applicable,
- "minimum-statistics-inspired / IMCRA-like tracker" where applicable,
- "bounded deterministic recommender rules".

Avoid:

- "strongest denoiser",
- "exact OM-LSA" unless implementation proves it,
- "exact IMCRA" unless implementation proves it,
- "ML runtime recommender" for the current realtime plugin snapshot.
