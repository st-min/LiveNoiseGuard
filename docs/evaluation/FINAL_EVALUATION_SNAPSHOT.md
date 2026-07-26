# Final Evaluation Snapshot

Snapshot: Stage 5L / Patch K-lite

Measured: May 2026

Public summary prepared: July 2026

## Result

| Metric | Value |
|---|---:|
| Planned Stage 2 labels | 79 |
| Candidate rows | 74 |
| Unique acquired and rendered cases | 53 |
| Included or scope-limited routing denominator | 49 |
| Source-level routing passes | 40 |
| Pass rate | 40/49 = 81.6% |
| Residual mismatches | 9 |
| New guard regressions after Patch K-lite | 0 |
| Acoustic families represented | 14 |

The 81.6% value is a source-level routing pass rate. It measures whether the modal recommendation
matched an accepted primary or secondary safe mode for each included case. It is not an audio-quality
score, a claim of broad generalization, or proof that every recommended render sounds better.

The arithmetic can be checked in [`stage5l_case_results.csv`](stage5l_case_results.csv).

## Patch K-lite

Patch K-lite is a narrow post-selection predicate in the deterministic runtime recommender. It blocks
a false TailSafe interpretation when low structure persistence, high tail-energy ratio, high
zero-crossing rate, weak hum evidence, and weak HF-air evidence jointly indicate room bleed.

In the evaluated set it changed RM003a from a false TailSafe recommendation to Balanced:

| Snapshot | Routing passes |
|---|---:|
| Pre-Patch-K-lite baseline | 39/49 = 79.6% |
| Stage 5L / Patch K-lite | 40/49 = 81.6% |

Full Patch K was not accepted. The broader tail-heavy and bowed-sustain rescue rules lacked enough
independent evidence to keep the guard set clean.

## Residuals

| Group | Cases | Interpretation |
|---|---|---|
| Known feature limitation | HH001b, RM001, WA001b | Current features do not reliably separate hiss-plus-harmonics, mains hum from room/body resonance, or low-frequency ambient texture |
| Bowed sustain | VL002a, VL002b, VL002c, VL003a | Harmonicity, partial stability, and pitch/modulation structure are not represented strongly enough |
| Tail-heavy evidence gap | TS001f, TS005c | More independent positive and negative tail-heavy sources are required before adding a rescue predicate |

`Guard regression = 0` means Patch K-lite introduced no newly unsafe guard-case routing within this
evaluated set. It does not mean zero classification errors or guarantee expression preservation in
unseen live environments.

## Two Evidence Layers

The evaluation deliberately separates two questions:

1. **Routing alignment:** did the recommender choose an accepted safe mode?
2. **Processing effect:** did the rendered output reduce unwanted noise while retaining tails,
   harmonic body, transients, resonance, and high-frequency musical air?

The second layer used expression-focused metrics including EDC tail analysis, HPSS harmonic
continuity, tail energy/continuity, transient retention, resonance-band preservation, dulling,
high-frequency retention, and level-match-aware telemetry. Those full artifacts are not included in
this lean public snapshot.

## Reproducibility and Runtime Boundary

- The Release renderer was rebuilt and four representative cases matched the stored Stage 5L renders:
  HS001, TS003, RM003a, and TR001a.
- This confirms the checked offline render/evaluate path for those cases.
- A Standalone HS001 capture met sample-rate, length, level, and coarse-lag checks.
- Strict correlation/residual equivalence between the complete Standalone/DAW host path and the
  offline renderer remains open.
- Source audio, rendered WAV files, complete telemetry, joined result tables, NPZ arrays, and
  listening packages are excluded from the public repository.

## Scope

The current dataset is small and includes synthetic derivatives, so family-held-out and
source-held-out diagnostics have high variance. The result should be read as an honest capstone
prototype snapshot with documented residuals, not as production validation.
