# LiveNoiseGuard

LiveNoiseGuard is a JUCE/C++ real-time audio plugin prototype for expression-preserving live noise control.

The project is not designed to be the strongest possible denoiser. Its goal is to reduce unwanted live-performance noise while preserving the musical parts that usually get damaged by aggressive cleanup:

- attack and transient shape
- sustain and harmonic body
- resonance
- reverb tails, drones, feedback-like bloom, and spatial decay
- high-frequency musical air

## Current Status

This repository is a clean public snapshot prepared after the initial project-completion phase. The internal JUCE target, bundle identifier, and build artifact names still use `AmpReturnNoiseFix`; the public-facing project name is `LiveNoiseGuard`.

The current processing modes are:

| Mode | Role |
|---|---|
| Bypass | Reference path |
| PEG Baseline | Baseline/comparison path, not the main product direction |
| Hum-safe | Hum-oriented reduction with tone-preservation safeguards |
| Hiss-safe | HF hiss reduction with musical-air protection |
| Tail-safe | Highest-priority preservation mode for tails, drones, and decay |
| Balanced | Conservative mixed-situation fallback |

ABSC is deprecated and intentionally not part of the public snapshot.

## Architecture

At runtime the plugin performs:

```text
audio input
  -> live feature extraction
  -> environment / situation interpretation
  -> mode recommendation and warning logic
  -> mode-specific DSP backend
  -> diagnostics and optional evaluation telemetry
```

The spectral modes share a common STFT-based suppression core. The system favors bounded, explainable rules over opaque audio-thread ML models.

## Build

Requirements:

- macOS with Xcode
- CMake 3.22+
- JUCE submodule initialized

Configure:

```bash
git submodule update --init --recursive
cmake -B build -G Xcode -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64"
```

Build the plugin targets:

```bash
cmake --build build --config Release
```

Quick standalone build:

```bash
cmake --build build --config Release --target AmpReturnNoiseFix_Standalone
```

The CMake project currently pins the macOS deployment target to `26.2` to avoid bundle/signing instability seen after SDK/OS updates.

## Evaluation Tools

The public snapshot includes the evaluation scripts and parameter-search tooling, but not the generated datasets, rendered audio, NPZ files, plots, or large CSV batches.

This keeps the repository small and avoids publishing source audio or capstone packaging artifacts. See:

- `evaluation/README.md`
- `evaluation/parameter_search/README.md`
- `docs/evaluation/`

## Documentation

Start with:

- `docs/technical/DSP_MODE_TECHNICAL_NOTES.md`
- `docs/technical/FEATURE_RECOMMENDATION_TELEMETRY.md`
- `docs/evaluation/METRIC_DEFINITIONS.md`
- `docs/ui/UI_REDESIGN_SUMMARY.md`

## License

No open-source license is granted in this snapshot. The code is visible for review, but reuse, redistribution, or incorporation into other projects requires explicit permission from the author.
