# LiveNoiseGuard

> **한국어 요약**
>
> LiveNoiseGuard는 험·히스·룸 노이즈를 제어하면서 어택, 서스테인, 공명, 리버브 테일과 드론 같은 저레벨 표현을 보존하는 JUCE/C++ 실시간 오디오 DSP 포트폴리오 프로젝트입니다. 네 가지 보존 중심 처리 모드, 입력 라우팅, 규칙 기반 추천, CPU·텔레메트리 진단, 오프라인 렌더링·CSV 평가 파이프라인을 구현했습니다. 상용 제품이 아닌 검증 가능한 프로토타입이며, 현재 결과와 한계를 함께 공개합니다.

LiveNoiseGuard is a JUCE/C++ real-time audio plugin prototype for expression-preserving live noise control. It is designed to reduce unwanted hum, hiss, and room noise without treating low-level musical detail as disposable noise.

This is a portfolio prototype, not a commercial audio product or a claim to be the strongest possible denoiser. The internal JUCE target, bundle identifier, and build artifact names still use `AmpReturnNoiseFix`; `LiveNoiseGuard` is the public-facing project name.

![LiveNoiseGuard main control and diagnostics views](docs/images/live-noise-guard-ui.png)

_Standalone main control view and diagnostic/analysis view._

## Problem

Live noise control has a difficult trade-off: aggressive suppression can remove noise, but it can also damage the parts of a performance that make it feel natural.

The project therefore treats the following as preservation targets:

- attack and transient shape
- sustain and harmonic body
- resonance
- reverb tails, drones, feedback-like bloom, and spatial decay
- high-frequency musical air

The design goal is controlled cleanup, not maximum suppression.

## What I Built

I implemented a deterministic, real-time audio path that combines:

- live FFT-based feature extraction
- rule-based signal, noise, and over-cleaning risk interpretation
- explainable mode recommendation and bounded parameter suggestions
- modular DSP backends with mode-specific preservation policies
- input-routing normalization for stereo and one-sided mono sources
- CPU, latency, backend, and recommendation diagnostics
- real-time-safe CSV telemetry with dropped-frame accounting
- a headless renderer and Python evaluation/parameter-search pipeline

Offline optimization and lightweight ML tools are used only to inspect evidence and extract rules. No opaque model runs in the audio callback.

## Core Features

### Processing modes

| Mode | Role |
|---|---|
| Bypass | Reference path |
| PEG Baseline | Profile-energy-gate baseline/comparison path |
| Hum-safe | Hum-oriented reduction with low-end and resonance safeguards |
| Hiss-safe | High-frequency hiss reduction with musical-air protection |
| Tail-safe | Highest-priority preservation mode for tails, drones, sustain, and decay |
| Balanced | Conservative fallback for mixed or uncertain situations |

PEG is retained as a baseline rather than the main product direction. The earlier ABSC path is deprecated and intentionally excluded from this public snapshot.

### Input routing

- Auto
- Stereo
- Mono L -> LR
- Mono R -> LR
- Sum to Mono

Routing is applied as input normalization before backend processing. Auto mode uses channel-energy evidence and a holdoff period to avoid rapid routing changes.

### Diagnostics and telemetry

- CPU processing time: average, maximum, and p95
- active processing and routing mode
- backend FFT and spectral-gain diagnostics
- feature and recommendation state
- level-match diagnostics
- CSV evaluation telemetry
- `dropped_frames_count` for ring-buffer overflow visibility

Telemetry is produced without file I/O on the real-time audio thread. Frames are queued in a fixed-capacity ring buffer and written outside the callback.

## Tech Stack

| Area | Technology |
|---|---|
| Real-time plugin and DSP | C++17, JUCE 8.0.9 |
| Build system | CMake 3.22+, Xcode generator |
| Plugin targets | VST3, AUv3, Standalone |
| Offline rendering | C++ command-line renderer using the plugin processor and DSP sources |
| Evaluation | Python, NumPy, SciPy, pandas, matplotlib, librosa, soundfile |
| Offline rule exploration | scikit-learn in selected parameter-search scripts |

JUCE is pinned as a Git submodule at commit `f72bad64d29715216226685810c5196bd0d79d77`.

## Architecture

```text
host audio input
  -> pre-routing FFT analysis
  -> feature extraction
  -> rule-based risk interpretation and recommendation
  -> input-routing normalization
  -> selected DSP backend
  -> level matching and output safety
  -> diagnostics and optional telemetry
```

The main implementation boundaries are:

| Component | Responsibility |
|---|---|
| `PluginProcessor` | Real-time orchestration, routing, backend dispatch, diagnostics, and telemetry snapshots |
| `FeatureExtractor` / `FeatureState` | FFT-derived hum, hiss, transient, tail, resonance, and structural evidence |
| `ModeRecommender` | Explainable mode recommendation, confidence, warnings, and bounded suggestions |
| `IProcessingBackend` | Common backend interface |
| `HumSafeBackend` | Hum-oriented processing |
| `HissSafeBackend` | High-frequency hiss-oriented processing |
| `TailSafeBackend` | Tail, sustain, and drone-preserving processing |
| `BalancedBackend` | Conservative mixed-condition processing |
| `SpectralSuppressionCore` | Shared STFT/OLA suppression core used by Hiss-safe, Tail-safe, and Balanced |
| `EvaluationTelemetryLogger` | Fixed-capacity real-time-safe telemetry queue and CSV writer |
| `AmpReturnNoiseFix_Renderer` | Headless rendering for repeatable evaluation batches |

The spectral suppressor is an OM-LSA-inspired practical approximation with online noise tracking. It should not be read as a claim of exact OM-LSA or IMCRA implementation.

## Evaluation

The evaluation pipeline measures both noise control and expression preservation. Its main metrics include:

- harmonic energy retention
- transient retention
- tail energy retention and continuity
- resonance-band preservation
- dulling and high-frequency retention
- low-signal noise reduction
- source-level mode-routing behavior

### Current routing result

The current public snapshot documents the following Stage 5L result:

| Metric | Result |
|---|---:|
| Candidate rows | 74 |
| Unique rendered cases | 53 |
| Included or scope-limited cases evaluated | 49 |
| Source-level routing passes | 40/49 |
| Pass rate | 81.6% |
| Residual mismatches | 9 |
| New guard regressions after Patch K-lite | 0 |

The 81.6% figure is a source-level mode-routing pass rate, not an audio-quality score or a generalization claim. It is below the project target of 90%, and synthetic derivatives are included in the current rendered subset.

See:

- [Parameter Search Summary](docs/evaluation/PARAMETER_SEARCH_SUMMARY.md)
- [Metric Definitions](docs/evaluation/METRIC_DEFINITIONS.md)
- [Evaluation Workflow](docs/evaluation/EVALUATION_WORKFLOW.md)
- [Evaluation Protocol](docs/evaluation/EVALUATION_PROTOCOL.md)

Large datasets, rendered audio, joined telemetry tables, NPZ files, generated plots, and listening packages are excluded from this public snapshot.

## Build Environment

The project is configured for:

- macOS with Xcode
- CMake 3.22 or newer
- C++17
- JUCE 8.0.9 through the pinned submodule
- universal `arm64;x86_64` builds
- default macOS deployment target `26.2`

The plugin uses the sample rate provided by the host. The offline renderer uses the input file's sample rate by default and also accepts an explicit `--sample-rate` option.

## How to Build

Clone with the JUCE submodule:

```bash
git clone --recurse-submodules https://github.com/st-min/LiveNoiseGuard.git
cd LiveNoiseGuard
```

If the repository was cloned without submodules:

```bash
git submodule update --init --recursive
```

Configure an Xcode universal build:

```bash
cmake -B build -G Xcode -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64"
```

Build all plugin targets and the renderer:

```bash
cmake --build build --config Release
```

Useful individual targets:

```bash
cmake --build build --config Release --target AmpReturnNoiseFix_Standalone
cmake --build build --config Release --target AmpReturnNoiseFix_Renderer
```

Expected Release artifacts include:

```text
build/AmpReturnNoiseFix_artefacts/Release/Standalone/AmpReturnNoiseFix.app
build/AmpReturnNoiseFix_artefacts/Release/VST3/AmpReturnNoiseFix.vst3
build/AmpReturnNoiseFix_artefacts/Release/AUv3/AmpReturnNoiseFix.appex
build/Release/AmpReturnNoiseFix_Renderer
```

The CMake project currently defaults to a macOS `26.2` deployment target because that was the known-good local configuration after an SDK/OS update. A different compatible target can be supplied explicitly:

```bash
cmake -B build -G Xcode \
  -DAMPRETURN_MACOS_DEPLOYMENT_TARGET="<compatible-version>" \
  -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64"
```

## Repository Structure

```text
LiveNoiseGuard/
├── Source/
│   ├── PluginProcessor.*
│   ├── PluginEditor.*
│   ├── backends/          # mode-specific processing backends
│   ├── dsp/               # features, recommendation, routing, DSP core, telemetry
│   └── Renderer/          # headless offline renderer
├── evaluation/
│   ├── run_expression_eval.py
│   └── parameter_search/  # configs and render/evaluate/ingest/report scripts
├── docs/
│   ├── technical/
│   ├── evaluation/
│   └── ui/
├── JUCE                   # pinned Git submodule
└── CMakeLists.txt
```

## Current Limitations

- This is a portfolio prototype, not a production-ready or commercially supported product.
- The 40/49 result is below the project's 90% routing target; nine documented residual mismatches remain.
- The current dataset is limited and includes synthetic derivative cases, so the result is not evidence of broad generalization.
- Source audio, rendered outputs, and large generated result tables are not published, so the complete evaluation cannot be reproduced from this repository alone.
- A current-snapshot DAW/Standalone versus offline-renderer equivalence artifact remains an open validation item.
- There is no automated C++ unit-test suite; validation has used builds, Standalone/DAW checks, offline rendering, metrics, and controlled listening.
- The build configuration and artifact names still use the original internal name `AmpReturnNoiseFix`.

## Documentation

Start with:

- [DSP Mode Technical Notes](docs/technical/DSP_MODE_TECHNICAL_NOTES.md)
- [Feature, Recommendation, and Telemetry](docs/technical/FEATURE_RECOMMENDATION_TELEMETRY.md)
- [Metric Definitions](docs/evaluation/METRIC_DEFINITIONS.md)
- [Parameter Search Summary](docs/evaluation/PARAMETER_SEARCH_SUMMARY.md)
- [UI Redesign Summary](docs/ui/UI_REDESIGN_SUMMARY.md)
- [Documentation Index](docs/README.md)

## License

No open-source license is granted in this snapshot. The code is visible for review, but reuse, redistribution, or incorporation into other projects requires explicit permission from the author.
