#pragma once
#include <JuceHeader.h>
#include "FeatureState.h"

// Read-only snapshot passed from the processor to a backend each block.
// Backends must not store a pointer to this struct beyond the process() call.
struct NoiseFrameView
{
    const float* profile = nullptr; // linear magnitude, size = numBins
    int   numBins = 0;
    bool  hasProfile = false;

    double sampleRate = 44100.0;
    int   fftSize    = 1024;
    float aWeightRef = 1.0f;

    // PEG control parameters — filled by Processor::processBlock for PegBaseline mode.
    float pegReduceDb = -6.0f;
    float pegQuantile = 0.6f;
    float pegWetMix   = 0.85f;

    // Optional per-band debug output for the Analyze tab overlay.
    // Backends that do not use multiband processing should leave these as nullptr.
    float* dbgBandNoise  = nullptr; // per-band noise floor (dB)
    float* dbgBandEnergy = nullptr; // per-band current energy (dB)
    float* dbgBandGain   = nullptr; // per-band gain (dB)
    int    dbgNumBands   = 0;

    // ===== User-controllable parameters (non-PEG backends) =====
    // Set hasCustomParams = true; then populate the four fields.
    // Backends fall back to their own hardcoded defaults when false.
    bool  hasCustomParams = false;
    float releaseMs       = 150.0f;  // gate/env release time (ms)
    float thresholdDb     = -42.0f;  // gate activation threshold (dB)
    float highBandGainDb  =  -3.0f;  // high-band gain/notch depth (dB, negative = cut)
    float wetMix          =  0.70f;  // dry/wet ratio [0, 1]

    // ===== Feature snapshot for v2 DSP backends =====
    // Pointer is valid only for the duration of process(); copy values if state
    // must persist. Backends must treat missing/invalid features conservatively.
    const FeatureState* features = nullptr;
};

struct V2DiagReport
{
    float meanGain    = 1.0f;
    float meanGainLow = 1.0f;
    float meanGainHfMid = 1.0f;
    float meanGainHfAir = 1.0f;
    float floorDominatedFraction = 0.0f;
    float meanFloorHfMid = 1.0f;
    float floorDominatedFractionHfMid = 0.0f;
    float meanFloorHfAir = 1.0f;
    float floorDominatedFractionHfAir = 0.0f;
    float floorWinHfBaseFraction = 0.0f;
    float floorWinHfStructureFraction = 0.0f;
    float floorWinHfLowZcrFraction = 0.0f;
    float floorWinHfDecayFraction = 0.0f;
    float floorWinHfTonalFraction = 0.0f;
    float floorWinHfTransientFraction = 0.0f;
    float floorWinHfThresholdFraction = 0.0f;
    float meanMmseGainHfMid       = 1.0f;
    float meanMmseGainHfAir       = 1.0f;
    float meanSignalPresenceHfMid  = 0.0f;
    float meanSignalPresenceHfAir  = 0.0f;
    float meanXiHfMid             = 0.0f;
    float meanXiHfAir             = 0.0f;
    float meanGammaHfMid          = 1.0f;
    float meanGammaHfAir          = 1.0f;
    float meanFloorGapHfMid       = 0.0f;
    float meanFloorGapHfAir       = 0.0f;
    float seedWeight  = 0.0f;
    bool  onsetActive = false;
    int   activeFftSize = 512;
    float actualWetMix = 0.0f;
    float dryPathRms   = 0.0f;
    float wetPathRms   = 0.0f;
    float postMixRms   = 0.0f;
    float smoothedHfAirFlatness     = 0.0f;
    float candAHfAirActiveFraction  = 0.0f;
    float candAHfAirEnergyRatioBlockedFraction = 0.0f;
    float candBHfAirEnergyRatioBlockedFraction = 0.0f;
    float hfUpwardSlewLimitedFraction = 0.0f; // Stage 10: HissSafe HF upward slew
    float eventAwarePenaltyFraction = 0.0f;   // Stage 11A: HissSafe HF event-aware ceiling
};

struct IProcessingBackend
{
    virtual ~IProcessingBackend() = default;
    virtual void prepare (double sampleRate, int samplesPerBlock, int numChannels) = 0;
    virtual void process  (juce::AudioBuffer<float>&, juce::MidiBuffer&, const NoiseFrameView&) = 0;
    virtual void release  () = 0;
    virtual bool getV2Diag (V2DiagReport& /*out*/) const noexcept { return false; }
};
