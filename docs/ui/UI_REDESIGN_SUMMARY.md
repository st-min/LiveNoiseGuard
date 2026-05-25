# UI Redesign Summary

Date: 2026-05-21

## Summary

The UI redesign track reframes AmpReturnNoiseFix from a debug-heavy analysis window into a productization-oriented operator surface. The work is scoped to the UI layer and should be treated separately from DSP/recommender metric claims.

The current public snapshot includes the redesigned UI in `Source/PluginEditor.h`.

## Original UI Problem

The previous interface emphasized raw numbers, spectrum display, and debug labels. That made it hard for a performer or small-venue operator to understand:

- what type of noise was present,
- whether high-frequency content was hiss or musical air,
- what musical material needed protection,
- whether the current mode matched the recommendation,
- whether do-not-over-clean was a current safety issue or just a permanent warning.

## Product Translation

The redesign maps technical evidence into operator-facing states:

| Technical evidence | Product-facing interpretation |
|---|---|
| `humRatio`, hum risk | Hum elevated / watch / low |
| `hissLevel`, HF flatness, HF-air ratio | Hiss active / unclear / low |
| tail score, structure persistence | Tail, drone, decay preservation |
| transient and resonance risk | Attack/body protection |
| recommender confidence | Apply/Keep action with confidence |
| over-clean reasons | Warning policy instead of always-on fear text |

## Design Principles

- Use content-aware gate judgment rather than level-only display.
- Separate what should be preserved from what should be reduced.
- Keep Live Assist as the performer/operator surface.
- Keep Diagnostics as the advanced evidence layer.
- Do not add fake automation, fake Delta/Monitor controls, or hidden parameter changes.
- Keep user confirmation explicit through Apply/Keep actions.

## Verification Boundary

The redesign is a UI-layer change: it does not replace DSP backends or recommender rules. Before this public snapshot was prepared, the merged UI was checked with the Standalone target and bundle signing verification. Visual QA in host DAWs remains a follow-up task.
