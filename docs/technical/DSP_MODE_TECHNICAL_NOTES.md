# DSP Mode Technical Notes

Date: 2026-05-21

## Mode Roles

| Mode | Technical role | Report framing |
|---|---|---|
| PEG Baseline | Captured-profile baseline and comparison path | Baseline/comparison only |
| Hum-safe | Hum-oriented reduction path | Useful when hum evidence dominates, with body cautions |
| Hiss-safe | HF noise handling path | Research-heavy, not fully solved by scalar thresholds |
| Tail-safe | Tail/drone/decay-preserving path | Highest-priority product identity |
| Balanced | Conservative fallback | Useful for mixed or ambiguous cases |

## HissSafe Technical Finding

The project should not continue presenting scalar `hfAirFlatness` tuning as the main future path. Recent stages showed the scalar threshold axis is exhausted. The stronger future direction is structural/multidimensional evidence, such as HF-air vs HF-mid energy ratio and event-aware stabilization.

## TailSafe Technical Finding

TailSafe is the core expression-preservation mode. Patch K-lite adds a narrow room-bleed guard to avoid false TailSafe routing when evidence suggests room bleed rather than musical tail/drone. This keeps TailSafe as the preferred mode for true tail/drone material while reducing one measured false positive.

## Build/Runtime Boundary

No new external C++ dependencies should be added for realtime plugin code without explicit risk review. Offline analysis may use Python libraries as needed.
