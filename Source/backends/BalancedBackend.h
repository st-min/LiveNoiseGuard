#pragma once
#include <JuceHeader.h>
#include "../dsp/IProcessingBackend.h"
#include "../dsp/SpectralSuppressionCore.h"

// =============================================================================
// BalancedBackend v2b — Conservative, all-around spectral noise control.
//
// Intended as the practical default for mixed live situations where the noise
// type is unspecified or varies. Uses the shared spectral core with tuning that
// sits between HissSafe (HF-targeted, more aggressive) and TailSafe (maximum
// expression preservation).
//
// Key policy differences from TailSafe:
//   • Lower minGain (0.42 vs 0.66) — more audible noise reduction
//   • Shorter PSD time constant (1.0 s vs 1.9 s) — adapts faster to level changes
//   • Moderate absencePrior (0.38 vs 0.24) — less extreme signal protection
//   • Less bias inflation (1.30 vs 1.55) — tracks noise floor more closely
//
// Key policy differences from HissSafe:
//   • Higher minGain (0.42 vs 0.25) — less aggressive; collateral loss is not OK
//   • Lower base absencePrior (0.38 vs 0.50) — less aggressive starting position
//   • No hissLevel boost on absence prior — not targeting HF hiss specifically
//   • Resonance-band floor protection retained (same as TailSafe, moderated)
//
// Intentional trade-off: moderate noise control over the full spectrum, safe
// under varying input conditions, with better expression preservation than the
// previous wideband-gate approach.
// =============================================================================

class BalancedBackend : public IProcessingBackend
{
public:
    static constexpr int kBalancedFftSize = SpectralSuppressionCore::fftSizeForPolicy (
        SpectralSuppressionCore::ModePolicy::Balanced);
    static constexpr float kMinGainFloor = 0.42f;
    static constexpr float kWetMix       = 0.82f;
    static constexpr float kMaxUserWetMix = 0.84f;

    void prepare (double sr, int spb, int numCh) override
    {
        numChannels = juce::jlimit (1, kMaxChannels, numCh);
        core.prepare (sr, spb, numChannels, makeConfig (kWetMix, NoiseFrameView {}));
    }

    void process (juce::AudioBuffer<float>& buf,
                  juce::MidiBuffer& /*midi*/,
                  const NoiseFrameView& frame) override
    {
        // Balanced is a mixed-situation mode; keep a dry safety margin so
        // parameter recommendations cannot turn it into a pure wet STFT path.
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

    int numChannels = 2;
    SpectralSuppressionCore core;

    static SpectralSuppressionCore::Config makeConfig (float wet, const NoiseFrameView& frame) noexcept
    {
        SpectralSuppressionCore::Config cfg;
        cfg.modePolicy              = SpectralSuppressionCore::ModePolicy::Balanced;
        cfg.fftSize                 = kBalancedFftSize;
        cfg.minGain                 = kMinGainFloor;
        cfg.wetMix                  = juce::jlimit (0.0f, 1.0f, wet);
        cfg.psdTimeConstantSeconds  = 1.00f;
        cfg.ddSmoothing             = 0.984f;
        cfg.absencePrior            = 0.38f;
        cfg.minimaBiasInflation     = 1.30f;
        cfg.priorDecayFrames        = 96.0f;
        cfg.onsetCapGain            = 0.82f;
        cfg.onsetHoldFrames         = 3;
        cfg.spatialGainSmoothing    = 0.13f;
        if (frame.hasCustomParams)
        {
            cfg.releaseMs = juce::jlimit (80.0f, 280.0f, frame.releaseMs);
            cfg.thresholdDb = juce::jlimit (-55.0f, -30.0f, frame.thresholdDb);
            cfg.highBandGainDb = juce::jlimit (-12.0f, -2.0f, frame.highBandGainDb);
        }
        else
        {
            cfg.releaseMs = 150.0f;
            cfg.thresholdDb = -42.0f;
            cfg.highBandGainDb = -6.0f;
        }
        return cfg;
    }
};
