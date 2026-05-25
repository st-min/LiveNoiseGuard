#pragma once
#include <JuceHeader.h>

#include "dsp/Gate.h"
#include "dsp/HPF.h"
#include "dsp/Limiter.h"
#include "dsp/IProcessingBackend.h"
#include "dsp/ProcessingMode.h"
#include "dsp/FeatureExtractor.h"
#include "dsp/ModeRecommender.h"
#include "backends/ProfileEnergyGate.h"
#include "backends/HumSafeBackend.h"
#include "backends/HissSafeBackend.h"
#include "backends/TailSafeBackend.h"
#include "backends/BalancedBackend.h"
#include "dsp/RoutingMode.h"
#include "dsp/EvaluationTelemetryLogger.h"

class AmpReturnNoiseFixAudioProcessor : public juce::AudioProcessor,
                                         private juce::AsyncUpdater
{
public:
    AmpReturnNoiseFixAudioProcessor();
    ~AmpReturnNoiseFixAudioProcessor() override = default;

    // ===== 기본 식별/포맷 =====
    const juce::String getName() const override { return "AmpReturnNoiseFix"; }
    bool acceptsMidi()   const override { return false; }
    bool producesMidi()  const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }

    // Programs (필수 구현)
    int  getNumPrograms() override                       { return 1; }
    int  getCurrentProgram() override                    { return 0; }
    void setCurrentProgram (int) override                {}
    const juce::String getProgramName (int) override     { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    // Buses: Stereo only
    bool isBusesLayoutSupported (const BusesLayout& layouts) const override;

    // 라이프사이클
    void prepareToPlay (double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;  // defined in .cpp; halts telemetry logging
    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    // 에디터
    bool hasEditor() const override { return true; }
    juce::AudioProcessorEditor* createEditor() override;

    // 상태 저장
    void getStateInformation (juce::MemoryBlock&) override;
    void setStateInformation (const void*, int) override;

    // ===== Analyze / Profile =====
    static constexpr int kFftOrder = 10;                 // 1024
    static constexpr int kFftSize  = 1 << kFftOrder;

    juce::AudioBuffer<float> spectrumFifo;               // [0] bins (dB)
    std::atomic<bool>  spectrumReady { false };

    // 캡처 on/off
    std::atomic<bool>  capturingNoise { false };

    // 노이즈 프로파일 (선형 게인)
    std::vector<float> noiseProfile;                     // size: kFftSize/2
    std::atomic<bool>  hasNoiseProfile { false };

    // 캡처 히스토리(분위수 계산용)
    static constexpr int kHistFrames = 32;
    std::vector<float>  capHist; // [kHistFrames * kFftSize/2]
    int capWrite = 0;  // 0..kHistFrames-1
    int capCount = 0;  // 누적 프레임 수(최대 kHistFrames)

    // ===== PEG 멀티밴드 디버그 =====
    static constexpr int kPegNumBands = 8;               // ProfileEnergyGate와 동일
    std::atomic<bool> pegDebugValid { false };           // 유효 데이터 존재 여부
    float pegBandNoise [kPegNumBands] = { 0.0f };        // 각 밴드 노이즈 플로어(dB)
    float pegBandEnergy[kPegNumBands] = { 0.0f };        // 각 밴드 에너지(dB)
    float pegBandGain  [kPegNumBands] = { 0.0f };        // 각 밴드 게인(dB)

    // Re-export the global ProcessingMode enum into class scope so that existing
    // code referencing AmpReturnNoiseFixAudioProcessor::ProcessingMode continues
    // to compile without modification.
    using ProcessingMode = ::ProcessingMode;
    std::atomic<int> currentMode { static_cast<int> (ProcessingMode::Bypass) };

    using RoutingMode = ::RoutingMode;
    /// Resolved routing in use this block — set by applyRouting(). UI reads this to show
    /// the active Auto state. For non-Auto modes it mirrors the selected mode index.
    std::atomic<int> resolvedRoutingState { 0 };

    // CPU 통계
    std::atomic<float> cpuMsAvg { 0.0f };
    std::atomic<float> cpuMsMax { 0.0f };
    std::atomic<float> cpuMsP95 { 0.0f };
    std::atomic<float> estLatencyMs { 0.0f };

    // V2 backend diagnostics — updated each processBlock from the audio thread.
    std::atomic<float> v2MeanGain    { 1.0f };
    std::atomic<float> v2MeanGainLow { 1.0f };
    std::atomic<float> v2MeanGainHfMid { 1.0f };
    std::atomic<float> v2MeanGainHfAir { 1.0f };
    std::atomic<float> v2FloorDominatedFraction { 0.0f };
    std::atomic<float> v2MeanFloorHfMid { 1.0f };
    std::atomic<float> v2FloorDominatedFractionHfMid { 0.0f };
    std::atomic<float> v2MeanFloorHfAir { 1.0f };
    std::atomic<float> v2FloorDominatedFractionHfAir { 0.0f };
    std::atomic<float> v2FloorWinHfBaseFraction { 0.0f };
    std::atomic<float> v2FloorWinHfStructureFraction { 0.0f };
    std::atomic<float> v2FloorWinHfLowZcrFraction { 0.0f };
    std::atomic<float> v2FloorWinHfDecayFraction { 0.0f };
    std::atomic<float> v2FloorWinHfTonalFraction { 0.0f };
    std::atomic<float> v2FloorWinHfTransientFraction { 0.0f };
    std::atomic<float> v2FloorWinHfThresholdFraction { 0.0f };
    std::atomic<float> v2MeanMmseGainHfMid       { 1.0f };
    std::atomic<float> v2MeanMmseGainHfAir       { 1.0f };
    std::atomic<float> v2MeanSignalPresenceHfMid { 0.0f };
    std::atomic<float> v2MeanSignalPresenceHfAir { 0.0f };
    std::atomic<float> v2MeanXiHfMid             { 0.0f };
    std::atomic<float> v2MeanXiHfAir             { 0.0f };
    std::atomic<float> v2MeanGammaHfMid          { 1.0f };
    std::atomic<float> v2MeanGammaHfAir          { 1.0f };
    std::atomic<float> v2MeanFloorGapHfMid       { 0.0f };
    std::atomic<float> v2MeanFloorGapHfAir       { 0.0f };
    std::atomic<float> v2SmoothedHfAirFlatness    { 0.0f };
    std::atomic<float> v2CandAHfAirActiveFraction { 0.0f };
    std::atomic<float> v2CandAHfAirEnergyRatioBlockedFraction { 0.0f };
    std::atomic<float> v2CandBHfAirEnergyRatioBlockedFraction { 0.0f };
    std::atomic<float> v2HfUpwardSlewLimitedFraction { 0.0f }; // Stage 10: HissSafe HF upward slew
    std::atomic<float> v2EventAwarePenaltyFraction { 0.0f };   // Stage 11A: HissSafe HF event ceiling
    std::atomic<float> v2SeedWeight  { 0.0f };
    std::atomic<int>   v2FftSize     { 0 };
    std::atomic<bool>  v2OnsetActive { false };
    std::atomic<float> v2ActualWetMix { 0.0f };
    std::atomic<float> v2DryPathRms   { 0.0f };
    std::atomic<float> v2WetPathRms   { 0.0f };
    std::atomic<float> v2PostMixRms   { 0.0f };

    // Level-match diagnostics — updated each processBlock; read by renderer and UI.
    std::atomic<float> diagLevelMatchGain    { 1.0f };
    std::atomic<float> diagLevelMatchRefRms  { 0.0f };
    std::atomic<float> diagPreLevelMatchRms  { 0.0f };
    std::atomic<float> diagPostLevelMatchRms { 0.0f };

    // True while the silence-aware CPU bypass is active (input at digital silence
    // for >=2 s with no tail risk).  Read-only from the message thread.
    std::atomic<bool>  cpuSleepActive { false };

    // 파라미터
    juce::AudioProcessorValueTreeState apvts;

    // 체인(Phase 1 레거시)
    NoiseGate     gate;
    HPF           hpf;
    SimpleLimiter limiter;

    // 외부 UI에서 호출
    void requestSaveProfileToFile();
    void requestLoadProfileFromFile();
    void resetNoiseProfile();

    // ===== Evaluation telemetry =====
    // startEvaluationLog / stopEvaluationLog must be called from the message thread.
    // haltLogging (called by releaseResources) is safe from any thread.
    // Logging is disabled by default; no overhead when inactive.
    bool startEvaluationLog (const juce::File& targetFile,
                             const juce::String& caseId = {},
                             const juce::String& sourceFile = {},
                             bool syncPulseExpected = false);
    void stopEvaluationLog();
    bool isEvaluationLogging() const noexcept { return telemetryLogger.isLogging(); }

    /// Current signal-character features, updated ~43 times/sec from the audio thread.
    /// Check FeatureState::valid before use. Read-only from the message thread.
    const FeatureState& getFeatures() const noexcept { return featureExtractor.getFeatures(); }

    /// Latest mode recommendation, risk flags, and parameter suggestions.
    /// Updated once per FFT frame alongside getFeatures().
    /// Check RecommendationState::valid before use. Read-only from the message thread.
    const RecommendationState& getRecommendation() const noexcept { return modeRecommender.getRecommendation(); }

private:
    std::atomic<int> pendingLatencySamples { 0 };

    // APVTS 레이아웃
    static juce::AudioProcessorValueTreeState::ParameterLayout createLayout();
    void handleAsyncUpdate() override;

    // FFT
    juce::dsp::FFT fft { kFftOrder };
    std::unique_ptr<juce::dsp::WindowingFunction<float>> window;
    std::vector<float>  timeDomainBuffer;   // size kFftSize
    std::vector<float>  fifoBuffer;         // size kFftSize
    int fifoIndex = 0;
    std::vector<std::complex<float>> fftFreqBuffer;
    std::vector<float>               fftMagLinBuffer;
    std::vector<float>               capQuantileScratch;
    int                              p95Counter = 0;

    // Silence-aware CPU bypass — all preallocated, no heap in processBlock.
    static constexpr float kSilenceThreshold    = 1.0e-5f;  // ~-100 dBFS peak
    int   silenceHoldoffSamples = 0;  // 2 s × sample rate; set in prepareToPlay
    int   silenceCounter        = 0;  // accumulated samples below threshold; audio thread only
    bool  sleepActive           = false;  // audio thread only; cpuSleepActive mirrors this

    void pushFftAndCompute (const juce::AudioBuffer<float>& in);
    void updateBackendIfNeeded();
    void dispatchProcessing (juce::AudioBuffer<float>&, juce::MidiBuffer&);
    void applyRouting       (juce::AudioBuffer<float>&);
    void applyModeAlignmentDelay (juce::AudioBuffer<float>&, ProcessingMode) noexcept;
    void applyOutputLevelMatch (juce::AudioBuffer<float>&,
                                const juce::AudioBuffer<float>&,
                                ProcessingMode,
                                bool fast) noexcept;

    // CPU 통계
    static constexpr int kCpuWin = 64; // 이미 정의되어 있다면 중복 X
    float cpuRing[kCpuWin] = { 0.0f };
    int   cpuHead = 0, cpuFilled = 0;

    ProfileEnergyGate   backendPeg;
    HumSafeBackend      backendHumSafe;
    HissSafeBackend     backendHissSafe;
    TailSafeBackend     backendTailSafe;
    BalancedBackend     backendBalanced;
    IProcessingBackend*      activeBackend  = nullptr;
    int                      activeMode     = -1;
    IProcessingBackend*      fadeOutBackend = nullptr;
    int                      fadeOutMode    = -1;
    juce::AudioBuffer<float> xfadeScratch;
    int                      xfadePos = 0;
    int                      xfadeLen = 0;

public:
    static constexpr int kGlobalLatencySamples = TailSafeBackend::kTailSafeFftSize - 1;
private:
    juce::AudioBuffer<float> modeAlignDelay;
    int modeAlignWrite[6][2] = {};
    juce::AudioBuffer<float> levelMatchRef;
    float levelMatchGain = 1.0f;

    FeatureExtractor featureExtractor;
    ModeRecommender  modeRecommender;

    // Auto-routing holdoff state (all pre-allocated in prepareToPlay, no heap in processBlock)
    int  autoActiveState   = 0;  // resolved routing index currently applied
    int  autoLastDesired   = 0;  // last desired routing index from energy heuristic
    int  autoHoldoffCount  = 0;  // accumulated samples since desired state last changed
    int  autoHoldoffThresh = 0;  // samples for ~100 ms holdoff; set in prepareToPlay

    // 프로파일 저장/로드 내부 유틸
    void saveNoiseProfile (juce::File f);
    void loadNoiseProfile (juce::File f);

    // Telemetry
    EvaluationTelemetryLogger telemetryLogger;
    bool    telemetryFramePending  = false;  // set once per FFT frame, audio thread only
    int64_t totalSamplesProcessed  = 0;      // running sample counter, audio thread only
    int     lastLoggedMode         = -1;     // audio thread only; detects mode changes for telemetry

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (AmpReturnNoiseFixAudioProcessor)
};
