# LiveNoiseGuard

> **한국어 요약**
>
> LiveNoiseGuard는 기존 노이즈 게이트가 침묵과 낮은 레벨의 리버브 테일·드론·서스테인을 구분하지 못하는 문제에서 출발한 JUCE/C++ 실시간 오디오 DSP 프로젝트입니다. 험·히스를 제어하면서 어택, 공명과 공간적 감쇠를 보존하도록 네 가지 처리 모드, 규칙 기반 추천, 실시간 진단, 오프라인 평가 파이프라인을 단독으로 구현했습니다. 상용 제품이 아닌 캡스톤·포트폴리오용 프로토타입이며, 검증 결과와 한계를 함께 공개합니다.

LiveNoiseGuard is a JUCE/C++ real-time audio plugin prototype for expression-preserving live noise control. It is designed to reduce unwanted hum, hiss, and room noise without treating low-level musical detail as disposable noise.

This is a portfolio prototype, not a commercial audio product or a claim to be the strongest possible denoiser. The internal JUCE target, bundle identifier, and build artifact names still use `AmpReturnNoiseFix`; `LiveNoiseGuard` is the public-facing project name.

## At a Glance

| Item | Scope |
|---|---|
| Period | September 2025 - May 2026; capstone completed, repository maintained as a portfolio snapshot |
| Role | Solo project: planning, DSP architecture, recommendation logic, JUCE implementation, UI/UX, evaluation pipeline, experiments, and report |
| Main targets | Standalone and VST3; AUv3 build target is included with validation limits documented below |
| Runtime approach | Deterministic C++ feature analysis, recommendation rules, and mode-specific DSP |
| Evaluation snapshot | Stage 5L / Patch K-lite: 40/49 source-level routing passes, nine residuals, zero new guard regressions |

![LiveNoiseGuard main control and diagnostics views](docs/images/live-noise-guard-ui.png)

_Standalone main control view and diagnostic/analysis view._

## Problem

Traditional noise gates work well when the input is clearly active or silent. Live music also contains a third state: a low-level tail that carries musical information. Reverb decay, sustain bloom, drone, feedback-like resonance, and spatial ambience can sit near the noise floor without being disposable noise.

Aggressive suppression can therefore remove noise while also damaging the parts of a performance that make it feel natural.

The project therefore treats the following as preservation targets:

- attack and transient shape
- sustain and harmonic body
- resonance
- reverb tails, drones, feedback-like bloom, and spatial decay
- high-frequency musical air

The design goal is controlled cleanup, not maximum suppression.

## What I Built

I designed and implemented the project end to end. The current snapshot combines:

- live FFT-based extraction of 15 signal-character features
- rule-based signal, noise, and over-cleaning risk interpretation
- explainable mode recommendation and bounded parameter suggestions
- modular DSP backends with mode-specific preservation policies
- input-routing normalization for stereo and one-sided mono sources
- CPU, latency, backend, and recommendation diagnostics
- real-time-safe CSV telemetry with dropped-frame accounting
- a headless renderer and Python evaluation/parameter-search pipeline

Offline optimization and lightweight ML tools are used only to inspect evidence and extract rules. No opaque model runs in the audio callback.

## Key Engineering Work

- **Expression-aware decision design:** mapped hum, hiss, tail, drone, resonance, transient, and HF-structure evidence to four explainable processing policies instead of optimizing a single denoising score.
- **STFT/OLA fault diagnosis:** traced a Round 3 wet-path level collapse from dry/wet RMS and level-match telemetry to a duplicated inverse-FFT normalization layer, then restored the expected spectral-path scale.
- **Offline-to-runtime rule translation:** used parameter sweeps and offline ML diagnostics to investigate boundaries, then translated accepted findings into bounded, deterministic runtime predicates.
- **Separated evidence layers:** evaluated whether the recommender selected the expected safe mode separately from whether rendered audio preserved tails, harmonics, transients, resonance, and HF air.
- **Observable real-time behavior:** added CPU average/maximum/p95 diagnostics and a fixed-capacity telemetry queue with dropped-frame accounting so failures and tuning decisions could be traced.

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

Hiss-safe, Tail-safe, and Balanced preallocate their STFT/OLA working buffers during preparation. Telemetry file I/O is also kept outside the audio callback. PEG remains a legacy comparison baseline and has not yet been brought to the same strict allocation-free standard; this boundary is documented rather than hidden.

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

The 81.6% figure is a source-level mode-routing pass rate, not an audio-quality score or a generalization claim. A pass means that the modal recommendation matched an accepted primary or secondary safe mode for the case. It is below the project target of 90%, and synthetic derivatives are included in the current rendered subset.

The nine residuals are grouped by the evidence that is still missing:

| Residual group | Cases | Next evidence needed |
|---|---:|---|
| Known feature limitation | 3 | Better mains-line concentration and room/body separation |
| Bowed sustain | 4 | Harmonicity, partial stability, and pitch/modulation structure |
| Tail-heavy evidence gap | 2 | Additional independent positive and negative tail-heavy sources |

`Guard regression = 0` means that Patch K-lite introduced no newly unsafe guard-case routing within this evaluated set. It does not mean zero errors or prove general safety.

See:

- [Final Evaluation Snapshot](docs/evaluation/FINAL_EVALUATION_SNAPSHOT.md)
- [Stage 5L Case Results](docs/evaluation/stage5l_case_results.csv)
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

### Target validation boundary

| Target | Verified scope |
|---|---|
| Standalone | Release build and launch sanity check completed |
| VST3 | Plugin shell and Release artifact built; broad host-specific validation is not claimed |
| AUv3 | Build artifact generated; component registration and host validation remain open |
| Offline renderer | Release renderer rebuilt; four representative Stage 5L cases matched stored renders |
| Runtime-host equivalence | Initial HS001 capture met length, level, and lag checks; strict correlation/residual equivalence remains open |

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
- AUv3 output exists, but component registration and host validation are not complete.
- PEG is retained as a comparison baseline and still contains legacy per-block scratch allocation; the strict preallocation claim applies to the main spectral backends, not every path in the repository.
- Recommendation confidence is an evidence-margin diagnostic. A conservative post-selection guard can change the final recommended mode after the raw evidence ranking.
- There is no automated C++ unit-test suite; validation has used builds, Standalone/DAW checks, offline rendering, metrics, and controlled listening.
- The build configuration and artifact names still use the original internal name `AmpReturnNoiseFix`.

## Documentation

Start with:

- [Final Evaluation Snapshot](docs/evaluation/FINAL_EVALUATION_SNAPSHOT.md)
- [DSP Mode Technical Notes](docs/technical/DSP_MODE_TECHNICAL_NOTES.md)
- [Feature, Recommendation, and Telemetry](docs/technical/FEATURE_RECOMMENDATION_TELEMETRY.md)
- [Metric Definitions](docs/evaluation/METRIC_DEFINITIONS.md)
- [Parameter Search Summary](docs/evaluation/PARAMETER_SEARCH_SUMMARY.md)
- [UI Redesign Summary](docs/ui/UI_REDESIGN_SUMMARY.md)
- [Documentation Index](docs/README.md)

## License

No open-source license is granted in this snapshot. The code is visible for review, but reuse, redistribution, or incorporation into other projects requires explicit permission from the author.
