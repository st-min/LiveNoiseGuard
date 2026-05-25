#pragma once
#include <JuceHeader.h>
#include "../dsp/IProcessingBackend.h"
#include "../dsp/SpectralSuppressionCore.h"

// =============================================================================
// HissSafeBackend v2b — Suppress broadband HF hiss without dulling brightness.
//
// Problem: High-frequency hiss (broadband, spectrally flat above ~4 kHz) is a
// common amp-return artefact. A naive high-cut shelf removes the hiss but also
// kills "air", shimmer, and tonal sparkle — making everything dull. A wideband
// envelope gate closes on decays, chopping the natural HF tail of any sustain.
//
// HissSafe v2b approach: per-bin STFT suppression via the shared spectral core,
// with a HissSafe policy that exploits the natural discrimination the MMSE-LSA
// estimator already provides.  Bins with high per-bin SNR (tonal spikes, harmonics,
// cymbal overtones) keep high gain.  Bins that look spectrally flat and noise-like
// receive more suppression.
//
// Per-sub-band HF discrimination (v2b):
//   In addition to wideband hissLevel and spectralFlatness, the policy now reads
//   two per-sub-band crest-factor proxies from FeatureState:
//     • hfMidFlatness (4–8 kHz): low → tonal presence/cymbal body → protect.
//     • hfAirFlatness (8 kHz+): low → shimmer/air → protect; high → flat hiss → allow suppression.
//   These provide graduated per-sub-band floor protection: a tonal cymbal at 10 kHz
//   can be protected while flat broadband hiss at adjacent frequencies receives less
//   protection.  This replaces the former single coarse condition that triggered on
//   all HF bins uniformly based on wideband features only.
//
//   Approximation: sub-band crest-factor averages are not per-bin source separation.
//   A mix of a tonal peak and noise gives intermediate values; protection scales
//   proportionally.  This is directionally correct but cannot cleanly separate
//   co-located tonal and noise components at the bin level.
//
// Key policy parameters (see SpectralSuppressionCore):
//   • minGain 0.25, absolute floor 0.18 — real suppression is the goal
//   • psdTimeConstant 0.7 s — tracks a slowly varying hiss floor
//   • absencePrior 0.60 — raised from 0.50 based on Stage 3 MMSE/DD diagnostics
//   • minimaBiasInflation 1.18 — tracks actual hiss floor more closely
//   • hissLevel raises absence prior; flat air band raises it further
//   • hfMidFlatness/hfAirFlatness provide per-sub-band gain floor evidence
//
// Intentional trade-off: some reduction of flat HF noise during tonal passages is
// acceptable; dulling structured bright content (cymbals, overtones, shimmer) is NOT.
// =============================================================================

class HissSafeBackend : public IProcessingBackend
{
public:
    static constexpr int kHissSafeFftSize = SpectralSuppressionCore::fftSizeForPolicy (
        SpectralSuppressionCore::ModePolicy::HissSafe);
    static constexpr float kMinGainFloor = 0.25f;
    static constexpr float kWetMix       = 0.90f;
    static constexpr float kMaxUserWetMix = 0.88f;

    void prepare (double sr, int spb, int numCh) override
    {
        numChannels = juce::jlimit (1, kMaxChannels, numCh);
        core.prepare (sr, spb, numChannels, makeConfig (kWetMix, NoiseFrameView {}));
    }

    void process (juce::AudioBuffer<float>& buf,
                  juce::MidiBuffer& /*midi*/,
                  const NoiseFrameView& frame) override
    {
        // Keep a dry safety margin. Pure wet STFT/OLA can expose warm-up zeros
        // and delay-line discontinuities during mode changes.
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
        out.smoothedHfAirFlatness    = core.getDiagSmoothedHfAirFlatness();
        out.candAHfAirActiveFraction = core.getDiagCandAHfAirActiveFraction();
        out.candAHfAirEnergyRatioBlockedFraction = core.getDiagCandAHfAirEnergyRatioBlockedFraction();
        out.candBHfAirEnergyRatioBlockedFraction = core.getDiagCandBHfAirEnergyRatioBlockedFraction();
        out.hfUpwardSlewLimitedFraction          = core.getDiagHfUpwardSlewLimitedFraction();
        out.eventAwarePenaltyFraction            = core.getDiagEventAwarePenaltyFraction();
        return true;
    }

private:
    static constexpr int kMaxChannels = 2;

    int numChannels = 2;
    SpectralSuppressionCore core;

    static SpectralSuppressionCore::Config makeConfig (float wet, const NoiseFrameView& frame) noexcept
    {
        SpectralSuppressionCore::Config cfg;
        cfg.modePolicy              = SpectralSuppressionCore::ModePolicy::HissSafe;
        cfg.fftSize                 = kHissSafeFftSize;
        cfg.minGain                 = kMinGainFloor;
        cfg.wetMix                  = juce::jlimit (0.0f, 1.0f, wet);
        cfg.psdTimeConstantSeconds  = 0.70f;
        cfg.ddSmoothing             = 0.982f;
        // Stage 3 MMSE/DD diagnostics (2026-05-17): signalPresence ~0.48 on broadband hiss
        // despite lowered HF floor — DD xi feedback sustains high MMSE gain.
        // Raised from 0.50 → 0.60 to push signal-absence prior harder for flat content.
        cfg.absencePrior            = 0.60f;
        cfg.minimaBiasInflation     = 1.18f;
        cfg.priorDecayFrames        = 72.0f;
        cfg.onsetCapGain            = 0.72f;
        cfg.onsetHoldFrames         = 2;
        cfg.spatialGainSmoothing    = 0.10f;
        if (frame.hasCustomParams)
        {
            cfg.releaseMs = juce::jlimit (50.0f, 220.0f, frame.releaseMs);
            cfg.thresholdDb = juce::jlimit (-55.0f, -25.0f, frame.thresholdDb);
            cfg.highBandGainDb = juce::jlimit (-18.0f, -3.0f, frame.highBandGainDb);
        }
        else
        {
            cfg.releaseMs = 90.0f;
            cfg.thresholdDb = -38.0f;
            cfg.highBandGainDb = -10.5f;
        }
        return cfg;
    }
};
