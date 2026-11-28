# LiveNoiseGuard

- **수행 시기(YYYY.MM)**: 2025.09 ~ 2026.05 *(캡스톤디자인1 2025.11~12 마감, 캡스톤디자인2 2026.05~06 최종 제출; 포트폴리오 정리 2026.07)*
- **출처/맥락**: 서울과학기술대학교 4학년 캡스톤디자인1·2 **단독 프로젝트** (`2025_4_1 /캡스톤디자인1` → `final_4_2/캡스톤디자인2`). 기준본: GitHub `st-min/LiveNoiseGuard` 브랜치 `agent/portfolio-readme` 커밋 `593167e776b7373e44f92b35831cc7cae47cd825` ([기준본 README](https://github.com/st-min/LiveNoiseGuard/blob/593167e776b7373e44f92b35831cc7cae47cd825/README.md), [Draft PR #1](https://github.com/st-min/LiveNoiseGuard/pull/1))
- **한 줄 요약**: 어택·서스테인·리버브 테일·드론·공명 등 음악적 표현을 보존하면서 라이브 환경의 험·히스·룸 노이즈를 제어하는 JUCE/C++17 실시간 오디오 DSP 플러그인 및 오프라인 평가 파이프라인
- **기술 스택**: C++17, JUCE 8.0.9, CMake 3.22+, Xcode (Standalone / VST3 / AUv3), Python 3 (NumPy, SciPy, pandas, matplotlib, librosa, soundfile, scikit-learn)
- **주요 구조 및 실행 방법**: `Source/`(DSP·백엔드·추천·UI·헤드리스 오프라인 렌더러), `docs/`(기술·평가·UI 문서), `evaluation/`(표현 보존 지표·파라미터 탐색 파이프라인), `assets/`(UI 및 스펙트로그램·가드 효과 시각 자료). 상세 빌드 절차는 아래 **How to Build** 참조 *(스테이징 사본 기준 클린 재빌드 및 오디오 실행 재검증: `미확인`)*

---

> **한국어 핵심 요약 (캡스톤2 최종 보고서 통합)**
>
> **LiveNoiseGuard**는 기존 노이즈 게이트·강한 디노이저가 침묵과 낮은 레벨의 리버브 테일·드론·서스테인을 구분하지 못해 연주 표현을 손상시키는 문제에서 출발한 **단독 캡스톤 프로젝트**입니다.
> - **이론·DSP 설계**: `SpectralSuppressionCore`는 **STFT/OLA**(Tail-safe $N_{\text{fft}}=1024$, Hiss-safe/Balanced $N_{\text{fft}}=512$, Hop $H=N_{\text{fft}}/2$) 위에서 온라인 노이즈 PSD 추적, 결정 지향 선험적 SNR, **OM-LSA-inspired 스펙트럴 이득**과 최소 이득 하한·음악 인식 보호 정책을 결합하며, `Hum-safe`는 별도 고조파 노치 필터로 처리합니다. 개발 중 Parseval/COLA 기반 중복 IFFT 정규화($1/N_{\text{fft}}$) 스칼라 손실 버그를 텔레메트리로 규명·교정했습니다.
> - **추천·평가 분리 설계**: 15개 FFT 특징 벡터로 `Hum-safe`/`Hiss-safe`/`Tail-safe`/`Balanced` 4개 모드를 추천하되 `do-not-over-clean` 경고와 보수적 post-selection predicate(**Patch K-lite**)를 적용했습니다. 최종 평가(Stage 5L)에서 **40/49(81.6%) 라우팅 통과율, guard regression 0건**을 기록했으며, 슈뢰더 역적분 에너지 곡선(EDC)·HPSS 배음 연속성·Dulling Index로 표현 보존 효과를 별도 검증했습니다. 오프라인 ML 진단을 통해 원시 특징 가중치의 천장(49.1%)과 결정론적 post-selection 가드 계층의 실효성을 정량 비교했습니다.

LiveNoiseGuard is a JUCE/C++ real-time audio plugin prototype for expression-preserving live noise control. It is designed to reduce unwanted hum, hiss, and room noise without treating low-level musical detail as disposable noise.

This is a portfolio prototype, not a commercial audio product or a claim to be the strongest possible denoiser. The internal JUCE target, bundle identifier, and build artifact names still use `AmpReturnNoiseFix`; `LiveNoiseGuard` is the public-facing project name.

---

## At a Glance

| Item | Scope |
| :--- | :--- |
| **Period** | September 2025 – May 2026; capstone completed, repository maintained as a portfolio snapshot |
| **Role (Solo)** | Solo project: planning, DSP theory & architecture, STFT/OLA core, recommendation rules, JUCE UI/UX, evaluation pipeline, experiments, and final academic report |
| **Main Targets** | Standalone and VST3; AUv3 build target included with validation boundaries documented below |
| **Runtime Approach** | Deterministic C++17 feature analysis, explainable recommendation rules, and allocation-free STFT/OLA DSP backends |
| **Evaluation Snapshot** | Stage 5L / Patch K-lite: **40/49 (81.6%)** source-level routing passes, 9 documented residuals, **0 new guard regressions**; Release renderer reproducibility `corr = 1.0000`, `lag = 0`, residual RMS `-151 ~ -165 dBr` |

![LiveNoiseGuard main control and diagnostics views](./assets/ui_overview.png)
*Standalone main control view and real-time diagnostic/analysis view.*

---

## Problem & Motivation

Traditional noise gates work well when the input is clearly active or silent. Live music, however, contains a critical third state: a **low-level musical tail** carrying essential expressive detail. Reverb decay, sustain bloom, guitar drone, feedback-like resonance, and room ambience often sit right near the noise floor without being disposable noise.

Aggressive suppression removes noise while collapsing the very cues that make a live performance feel organic. LiveNoiseGuard therefore elevates five preservation targets:

- **Attack & transient shape**
- **Sustain & harmonic body**
- **Resonance**
- **Reverb tails, drones, feedback-like bloom, and spatial decay**
- **High-frequency musical air**

The design objective is **controlled, expression-safe cleanup** — not maximum SNR suppression.

---

## Theoretical Background & Architecture Design

```mermaid
flowchart LR
    A["Host Audio Input"] --> B["Pre-Routing FFT Analysis\n(15 Signal-Character Features)"]
    B --> C["ModeRecommender\n(Risk Rules + Patch K-lite Guard\n+ do-not-over-clean Warning)"]
    A --> D["Input Routing Normalization\n(Auto / Stereo / Mono L/R / Sum)"]
    C --> E["Mode-Specific DSP Backend\n(Hum-safe / Hiss-safe / Tail-safe / Balanced / PEG)"]
    D --> E
    E --> F["Level Matching &\nOutput Safety"]
    F --> G["Diagnostics & Lock-Free\nCSV Telemetry Queue"]
```

### 1. STFT/OLA & OM-LSA-Inspired Spectral Core (`SpectralSuppressionCore`)
- **Dual-Resolution STFT/OLA**: `Tail-safe` operates at $N_{\text{fft}} = 1024$ for finer low/mid-frequency harmonic & decay resolution; `Hiss-safe` and `Balanced` share $N_{\text{fft}} = 512$ with 50% overlap ($H = N_{\text{fft}} / 2$) satisfying the Constant Overlap-Add (COLA) reconstruction constraint.
- **Gain Estimation**: Combines online noise PSD tracking, Decision-Directed a priori SNR estimation, and an **OM-LSA-inspired practical spectral gain** bounded by mode-specific minimum gain floors and musical-structure safeguards (not claimed as an exact academic IMCRA/OM-LSA reference). `Hum-safe` uses dedicated harmonic notch filtering rather than broadband spectral attenuation.
- **Parseval/COLA Normalization Bug Resolution**: Round 3/4 dry-vs-wet RMS telemetry diagnosed a duplicated $1/N_{\text{fft}}$ inverse-FFT normalization layer causing wet-path level collapse, restoring unity spectral-path scaling.

### 2. Explainable Mode Recommendation & Post-Selection Guard (`ModeRecommender`)
- Maps 15 live FFT features (hum ratio, hiss level, tail score, structure persistence, transient, resonance, HF air) to four explainable policies plus a `do-not-over-clean` warning flag.
- **Why Deterministic Runtime Rules over Opaque ML**: Offline ML surrogate and multi-method classifier benchmarks (Capstone Report §4.7) revealed that raw feature-weight calibration plateaus around **49.1%** due to source/mode identity dominance, whereas adding the deterministic post-selection guard layer (**Patch K-lite**) raised safe routing to **81.6% (40/49)** with **zero guard regressions** and strict real-time predictability.

### 3. Processing Modes & Component Map

| Mode | Policy Role | Core Mechanism |
| :--- | :--- | :--- |
| **Bypass** | Reference dry path | Unity pass-through |
| **PEG Baseline** | Legacy comparison path | Profile-energy gate (retained for baseline comparison only; earlier ABSC path deprecated) |
| **Hum-safe** | Mains hum control | Harmonic notch filtering with low-end & resonance safeguards |
| **Hiss-safe** | High-frequency hiss control | $N_{\text{fft}}=512$ STFT/OLA with musical-air protection |
| **Tail-safe** | **Highest-priority preservation** | $N_{\text{fft}}=1024$ STFT/OLA preserving tails, drones, sustain, and spatial decay |
| **Balanced** | Mixed/uncertain fallback | Conservative $N_{\text{fft}}=512$ STFT/OLA |

| Component | Responsibility |
| :--- | :--- |
| `PluginProcessor` | Real-time orchestration, input routing (`Auto/Stereo/Mono L/Mono R/Sum`), backend dispatch, diagnostics |
| `FeatureExtractor` / `FeatureState` | Pre-routing FFT extraction of 15 hum/hiss/tail/transient/resonance/structure features |
| `ModeRecommender` | Explainable mode recommendation, confidence margin, warnings, Patch K-lite post-selection guard |
| `SpectralSuppressionCore` | Preallocated STFT/OLA suppression core shared by `HissSafeBackend`, `TailSafeBackend`, `BalancedBackend` |
| `EvaluationTelemetryLogger` | Fixed-capacity lock-free ring buffer with `dropped_frames_count` accounting; zero file I/O on audio thread |
| `AmpReturnNoiseFix_Renderer` | Headless C++ CLI renderer for deterministic offline evaluation batches |

---

## Visual & Quantitative Evaluation Results

The evaluation pipeline intentionally separates **mode-routing safety** from **audio expression preservation**, using Schroeder backward-integrated Energy Decay Curves (**EDC**), **HPSS Harmonic Continuity**, **Dulling Index** (spectral centroid/rolloff/HF retention), and **Dual-Track Time-Frequency Region Masking**.

### Stage 5L / Patch K-lite Routing Summary

| Metric | Result | Notes |
| :--- | :---: | :--- |
| Candidate rows / Unique rendered cases | 74 / 53 | Includes controlled synthetic derivatives |
| Evaluated routing denominator | 49 | Included or scope-limited cases |
| **Source-level routing passes** | **40 / 49 (81.6%)** | Below 90% target; improved from 39/49 (79.6%) via Patch K-lite |
| **Residual mismatches** | **9** | Known feature limit (3), Bowed sustain (4), Tail-heavy evidence gap (2) |
| **New guard regressions** | **0** | Zero newly unsafe guard-case routing introduced |
| **Offline renderer reproducibility** | **corr = 1.0000** | 4 representative Stage 5L cases (`lag = 0`, residual RMS `-151 ~ -165 dBr`) |

### Visual Evidence (Spectrogram Diff & Guard Effect)

![Hiss-safe spectrogram difference on HS001 tape hiss](./assets/hisssafe_spectrogram_diff.png)
*Figure 1 (`HS001_tape_hiss_44k` / Hiss-safe): Reference vs Processed spectrogram and ΔdB difference — selective high-frequency (>4 kHz) hiss attenuation while preserving lower-band body and HF musical regions.*

![Tail-safe spectrogram difference on TS003 distorted guitar drone](./assets/tailsafe_spectrogram_diff.png)
*Figure 2 (`TS003_distorted_guitar_drone` / Tail-safe): Reference vs Processed spectrogram and ΔdB difference — harmonic sustain and drone body preserved within narrow ±0.8 dB bounds across 8 seconds.*

![Guard effect telemetry and HPSS harmonic continuity](./assets/guard_effect_evidence.png)
*Figure 3 (`RM003a` telemetry gain trace & `TR001a` HPSS harmonic continuity): Real-time recommendation confidence/gain modulation (top/middle) and near-identical Reference vs Processed harmonic curves on clean guitar bending (bottom).*

---

## Tech Stack & Build Environment

| Area | Technology |
| :--- | :--- |
| **Real-time Plugin & DSP** | C++17, JUCE 8.0.9 (pinned Git submodule `f72bad64d29715216226685810c5196bd0d79d77`) |
| **Build System** | CMake 3.22+, Xcode generator (`arm64;x86_64` universal binary, default deployment target `26.2`) |
| **Targets** | Standalone (verified launch), VST3 (built; broad DAW validation open), AUv3 (built; registration open), `AmpReturnNoiseFix_Renderer` (rebuilt & 4-case matched) |
| **Offline Evaluation** | Python 3, NumPy, SciPy, pandas, matplotlib, librosa, soundfile, scikit-learn (offline rule diagnostics only) |

### How to Build *(스테이징 사본 클린 재빌드: `미확인`; 원본 기준 Xcode Release 빌드 검증 완료)*

```bash
git clone --recurse-submodules https://github.com/st-min/LiveNoiseGuard.git
cd LiveNoiseGuard
# If cloned without submodules:
git submodule update --init --recursive

# Configure Xcode universal build (override deployment target if needed)
cmake -B build -G Xcode -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64"
# Optional explicit deployment target:
# cmake -B build -G Xcode -DAMPRETURN_MACOS_DEPLOYMENT_TARGET="<compatible-version>" -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64"

# Build all targets (Standalone, VST3, AUv3, Offline Renderer)
cmake --build build --config Release

# Or individual targets:
cmake --build build --config Release --target AmpReturnNoiseFix_Standalone
cmake --build build --config Release --target AmpReturnNoiseFix_Renderer
```

Expected Release artifacts:
```text
build/AmpReturnNoiseFix_artefacts/Release/Standalone/AmpReturnNoiseFix.app
build/AmpReturnNoiseFix_artefacts/Release/VST3/AmpReturnNoiseFix.vst3
build/AmpReturnNoiseFix_artefacts/Release/AUv3/AmpReturnNoiseFix.appex
build/Release/AmpReturnNoiseFix_Renderer
```

---

## Repository Structure

```text
LiveNoiseGuard/
├── CMakeLists.txt
├── README.md
├── assets/                    # Curated UI & spectrogram/guard-effect evidence figures
├── Source/
│   ├── PluginProcessor.*
│   ├── PluginEditor.*
│   ├── backends/              # HumSafe, HissSafe, TailSafe, Balanced, PEG baseline
│   ├── dsp/                   # FeatureExtractor, ModeRecommender, SpectralSuppressionCore, Telemetry
│   └── Renderer/              # Headless offline CLI renderer
├── evaluation/
│   ├── run_expression_eval.py
│   └── parameter_search/      # Render / evaluate / ingest / report scripts
├── docs/
│   ├── technical/             # DSP_MODE_TECHNICAL_NOTES.md, FEATURE_RECOMMENDATION_TELEMETRY.md
│   ├── evaluation/            # FINAL_EVALUATION_SNAPSHOT.md, stage5l_case_results.csv, METRIC_DEFINITIONS.md
│   └── ui/                    # UI_REDESIGN_SUMMARY.md
└── JUCE                       # Pinned Git submodule
```

---

## Current Limitations & Documentation

- **Prototype Boundary**: Portfolio/capstone prototype; 40/49 (81.6%) routing pass rate remains below the 90% target with 9 documented residual cases (3 feature limits, 4 bowed sustain, 2 tail-heavy gap).
- **Dataset & Audio Exclusion**: Source audio, rendered WAVs, NPZ tables, and listening packages are excluded from this public repository; full dataset evaluation cannot be rerun from this snapshot alone.
- **Validation Boundaries**: AUv3 component registration, broad third-party DAW host validation, strict DAW-vs-offline residual equivalence, and automated C++ unit tests remain open items. PEG baseline retains legacy per-block scratch allocation (documented boundary).
- **Detailed Docs**: [Final Evaluation Snapshot](docs/evaluation/FINAL_EVALUATION_SNAPSHOT.md) · [DSP Technical Notes](docs/technical/DSP_MODE_TECHNICAL_NOTES.md) · [Feature & Telemetry](docs/technical/FEATURE_RECOMMENDATION_TELEMETRY.md) · [Metric Definitions](docs/evaluation/METRIC_DEFINITIONS.md) · [UI Redesign](docs/ui/UI_REDESIGN_SUMMARY.md) · [Docs Index](docs/README.md)

## License

No open-source license is granted in this snapshot. The code is visible for review; reuse, redistribution, or incorporation into other projects requires explicit permission from the author.
