#pragma once
#include <JuceHeader.h>
#include "../dsp/IProcessingBackend.h"
#include "../dsp/SpectralSuppressionCore.h"

// =============================================================================
// TailSafeBackend — Highest-priority expression-preservation mode.
//
// Designed for: shoegaze, ambient, drone, reverb-heavy, and sustain-critical
// material where even low-level energy may be musically meaningful.
//
// Core problem with standard gating on this material:
//   At low RMS levels a naive gate hears "noise" and closes hard. But in
//   ambient / shoegaze material that low-level energy is often a reverb tail,
//   a held note decaying naturally, a bowed note at the softest dynamic, or a
//   feedback drone sustaining intentionally. Closing the gate here would
//   destroy the musical expression — the exact opposite of our goal.
//
// TailSafe therefore:
//   • Uses spectral, not RMS-only, suppression decisions.
//   • Keeps a high adaptive minimum gain floor, raised further for tails,
//     tonal/drone structure, negative decay, and resonance-band energy.
//   • Uses a short onset hold / attenuation cap for instantaneous attacks.
//   • Lets the online noise PSD tracker take over after any captured PEG prior.
//
// Intentional trade-off: residual noise during quiet musical passages is
// acceptable; cutting a reverb tail or sustaining drone is NOT acceptable.
//
// v2b core: shared STFT/OLA spectral suppression using conservative online PSD
// tracking, decision-directed SNR, and OM-LSA-inspired gain philosophy.
// TailSafe intentionally accepts residual noise: tail/drone loss is the failure
// mode this backend is designed to avoid.
// =============================================================================

class TailSafeBackend : public IProcessingBackend
{
public:
    // -------------------------------------------------------------------------
    // Tuning constants — adjust to refine the expression-preservation feel.
    // -------------------------------------------------------------------------

    // Live-safe default. 1024 keeps latency moderate while giving TailSafe enough
    // frequency resolution to protect resonance bins and drone structure; this is
    // a backend policy value, not a globally hardcoded FFT size.
    static constexpr int kTailSafeFftSize = SpectralSuppressionCore::fftSizeForPolicy (
        SpectralSuppressionCore::ModePolicy::TailSafe);
    static constexpr float kMinGainFloor = 0.66f;
    static constexpr float kWetMix = 0.86f;
    static constexpr float kMaxUserWetMix = 0.90f;

    // -------------------------------------------------------------------------

    void prepare (double sr, int spb, int numCh) override
    {
        sampleRate      = sr;
        samplesPerBlock = spb;
        numChannels     = juce::jlimit (1, kMaxChannels, numCh);
        core.prepare (sr, spb, numChannels, makeConfig (kWetMix, NoiseFrameView {}));
    }

    void process (juce::AudioBuffer<float>& buf,
                  juce::MidiBuffer& /*midi*/,
                  const NoiseFrameView& frame) override
    {
        // Keep a small dry safety margin even if the shared UI/recommender asks for
        // 100% wet. Pure STFT/OLA wet can output zeros during warm-up and makes
        // TailSafe feel muted on distorted guitar sources.
        const float wet = frame.hasCustomParams
                        ? juce::jlimit (0.0f, kMaxUserWetMix, frame.wetMix)
                        : kWetMix;
        core.process (buf, frame, frame.features, makeConfig (wet, frame));
    }

    void release() override { core.reset(); }

    bool getV2Diag (V2DiagReport& out) const noexcept override
    {
        out.meanGain    = core.getDiagMeanGain();
        out.meanGainLow = core.getDiagMeanGainLow();
        out.meanGainHfMid = core.getDiagMeanGainHfMid();
        out.meanGainHfAir = core.getDiagMeanGainHfAir();
        out.floorDominatedFraction = core.getDiagFloorDominatedFraction();
        out.meanFloorHfMid              = core.getDiagMeanFloorHfMid();
        out.floorDominatedFractionHfMid = core.getDiagFloorDominatedFractionHfMid();
        out.meanFloorHfAir              = core.getDiagMeanFloorHfAir();
        out.floorDominatedFractionHfAir = core.getDiagFloorDominatedFractionHfAir();
        out.floorWinHfBaseFraction      = core.getDiagFloorWinHfBaseFraction();
        out.floorWinHfStructureFraction = core.getDiagFloorWinHfStructureFraction();
        out.floorWinHfLowZcrFraction    = core.getDiagFloorWinHfLowZcrFraction();
        out.floorWinHfDecayFraction     = core.getDiagFloorWinHfDecayFraction();
        out.floorWinHfTonalFraction     = core.getDiagFloorWinHfTonalFraction();
        out.floorWinHfTransientFraction = core.getDiagFloorWinHfTransientFraction();
        out.floorWinHfThresholdFraction = core.getDiagFloorWinHfThresholdFraction();
        out.seedWeight  = core.getDiagSeedWeight();
        out.onsetActive = core.getDiagOnsetActive();
        out.activeFftSize = core.getActiveFftSize();
        out.actualWetMix = core.getDiagActualWetMix();
        out.dryPathRms   = core.getDiagDryPathRms();
        out.wetPathRms   = core.getDiagWetPathRms();
        out.postMixRms   = core.getDiagPostMixRms();
        out.meanMmseGainHfMid        = core.getDiagMeanMmseGainHfMid();
        out.meanMmseGainHfAir        = core.getDiagMeanMmseGainHfAir();
        out.meanSignalPresenceHfMid  = core.getDiagMeanSignalPresenceHfMid();
        out.meanSignalPresenceHfAir  = core.getDiagMeanSignalPresenceHfAir();
        out.meanXiHfMid              = core.getDiagMeanXiHfMid();
        out.meanXiHfAir              = core.getDiagMeanXiHfAir();
        out.meanGammaHfMid           = core.getDiagMeanGammaHfMid();
        out.meanGammaHfAir           = core.getDiagMeanGammaHfAir();
        out.meanFloorGapHfMid        = core.getDiagMeanFloorGapHfMid();
        out.meanFloorGapHfAir        = core.getDiagMeanFloorGapHfAir();
        return true;
    }

private:
    static constexpr int kMaxChannels = 2;

    double sampleRate      = 44100.0;
    int    samplesPerBlock = 512;
    int    numChannels     = 2;

    SpectralSuppressionCore core;

    static SpectralSuppressionCore::Config makeConfig (float wet, const NoiseFrameView& frame) noexcept
    {
        SpectralSuppressionCore::Config cfg;
        cfg.modePolicy = SpectralSuppressionCore::ModePolicy::TailSafe;
        cfg.fftSize = kTailSafeFftSize;
        cfg.minGain = kMinGainFloor;
        cfg.wetMix = juce::jlimit (0.0f, 1.0f, wet);
        cfg.psdTimeConstantSeconds = 1.9f;
        cfg.ddSmoothing = 0.988f;
        cfg.absencePrior = 0.22f;
        cfg.minimaBiasInflation = 1.55f;
        cfg.priorDecayFrames = 120.0f;
        cfg.onsetCapGain = 0.90f;
        cfg.onsetHoldFrames = 3;
        cfg.spatialGainSmoothing = 0.15f;
        if (frame.hasCustomParams)
        {
            cfg.releaseMs = juce::jlimit (300.0f, 1000.0f, frame.releaseMs);
            cfg.thresholdDb = juce::jlimit (-70.0f, -40.0f, frame.thresholdDb);
            cfg.highBandGainDb = juce::jlimit (-8.0f, -1.0f, frame.highBandGainDb);
        }
        else
        {
            cfg.releaseMs = 500.0f;
            cfg.thresholdDb = -50.0f;
            cfg.highBandGainDb = -2.5f;
        }
        return cfg;
    }
};
