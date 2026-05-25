#pragma once

#include <JuceHeader.h>
#include "FeatureState.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <vector>

/// Shared real-time-safe STFT/OLA suppression core for v2 backends.
///
/// Methodology notes:
/// - Faithful: Hann analysis/synthesis window, 50% overlap, preallocated FFT/OLA
///   buffers, captured profile only as startup PSD prior, online conservative
///   minimum-statistics-inspired PSD tracking, decision-directed a priori SNR,
///   a posteriori SNR, signal-presence uncertainty, OM-LSA-style gain mixing,
///   minimum-gain floors, and per-bin TailSafe protection.
/// - Approximate: this is not full published IMCRA/OM-LSA. Missing pieces are
///   two-pass IMCRA refinement and formal minimum-statistics bias tables. v2b
///   does add neighbour-smoothed minima, conservative floor inflation, startup
///   prior decay, and local/global signal-presence context.
class SpectralSuppressionCore
{
public:
    enum class ModePolicy
    {
        TailSafe,
        HissSafe,
        Balanced
    };

    static constexpr int fftSizeForPolicy (ModePolicy policy) noexcept
    {
        switch (policy)
        {
            case ModePolicy::TailSafe: return 1024;
            case ModePolicy::HissSafe:  return 512;
            case ModePolicy::Balanced:  return 512;
        }
        return 512;
    }

    struct Config
    {
        ModePolicy modePolicy = ModePolicy::TailSafe;
        int fftSize = fftSizeForPolicy (ModePolicy::TailSafe);
        float minGain = 0.58f;
        float wetMix = 0.85f;
        float psdTimeConstantSeconds = 1.2f;
        float ddSmoothing = 0.98f;
        float absencePrior = 0.35f;
        float minimaBiasInflation = 1.35f;
        float priorDecayFrames = 96.0f;
        float onsetCapGain = 0.86f;
        int onsetHoldFrames = 3;
        float spatialGainSmoothing = 0.12f;
        float releaseMs = 150.0f;
        float thresholdDb = -42.0f;
        float highBandGainDb = -6.0f;
    };

    void prepare (double sr, int maxBlockSize, int numCh, const Config& cfg)
    {
        sampleRate = sr;
        maxSamplesPerBlock = juce::jmax (1, maxBlockSize);
        numChannels = juce::jlimit (1, kMaxChannels, numCh);

        config = cfg;
        fftSize = nextPowerOfTwo (juce::jlimit (256, 4096, cfg.fftSize));
        hopSize = fftSize / 2;
        dryDelaySamples = juce::jmax (1, fftSize - 1);
        numBins = fftSize / 2;
        ringSize = fftSize * 4;
        fftOrder = orderForSize (fftSize);

        fft = std::make_unique<juce::dsp::FFT> (fftOrder);
        window.assign ((size_t) fftSize, 0.0f);
        for (int i = 0; i < fftSize; ++i)
            window[(size_t) i] = 0.5f - 0.5f * std::cos (juce::MathConstants<float>::twoPi * (float) i / (float) (fftSize - 1));

        dry.setSize (numChannels, maxSamplesPerBlock);
        fftIn.assign ((size_t) fftSize, std::complex<float> {});
        fftOut.assign ((size_t) fftSize, std::complex<float> {});
        power.assign ((size_t) numBins, 0.0f);

        states.resize ((size_t) numChannels);
        for (auto& s : states)
        {
            s.inputRing.assign ((size_t) fftSize, 0.0f);
            s.olaRing.assign ((size_t) ringSize, 0.0f);
            s.normRing.assign ((size_t) ringSize, 0.0f);
            s.smoothPsd.assign ((size_t) numBins, 1.0e-10f);
            s.neighbourPsd.assign ((size_t) numBins, 1.0e-10f);
            s.noisePsd.assign ((size_t) numBins, 1.0e-10f);
            s.seedPsd.assign ((size_t) numBins, 1.0e-10f);
            s.minPsd.assign ((size_t) numBins, 1.0e-10f);
            s.subMinPsd.assign ((size_t) numBins, std::numeric_limits<float>::max());
            s.prevGain.assign ((size_t) numBins, 1.0f);
            s.prevPosteriorSnr.assign ((size_t) numBins, 1.0f);
            s.minHistory.assign ((size_t) numBins * (size_t) kMinHistoryWindows, std::numeric_limits<float>::max());
            s.gainBuf.assign ((size_t) numBins, 1.0f);
            s.floorDominatedBuf.assign ((size_t) numBins, 0.0f);
            s.floorValueBuf.assign ((size_t) numBins, 1.0f);
            s.floorReasonBuf.assign ((size_t) numBins, (int) FloorReason::Base);
            s.mmseGainBuf.assign       ((size_t) numBins, 1.0f);
            s.signalPresenceBuf.assign ((size_t) numBins, 0.0f);
            s.xiBuf.assign             ((size_t) numBins, 0.0f);
            s.gammaBuf.assign          ((size_t) numBins, 1.0f);
            s.floorGapBuf.assign       ((size_t) numBins, 0.0f);
            s.dryDelayLine.assign ((size_t) dryDelaySamples, 0.0f);
            s.smoothedHfAirFlatness = 0.0f;
            s.candAHfAirFlatnessLatched = false;
        }

        framesPerMinWindow = juce::jmax (1, (int) std::round ((sampleRate / (double) hopSize) * 0.18));
        hfAirSmoothedAlpha = std::exp (-1.0f / juce::jmax (1.0f, (float) (sampleRate / (double) hopSize) * kHfAirSmoothedTauSeconds));
        reset();
    }

    void reset()
    {
        for (auto& s : states)
        {
            std::fill (s.inputRing.begin(), s.inputRing.end(), 0.0f);
            std::fill (s.olaRing.begin(), s.olaRing.end(), 0.0f);
            std::fill (s.normRing.begin(), s.normRing.end(), 0.0f);
            std::fill (s.smoothPsd.begin(), s.smoothPsd.end(), 1.0e-10f);
            std::fill (s.neighbourPsd.begin(), s.neighbourPsd.end(), 1.0e-10f);
            std::fill (s.noisePsd.begin(), s.noisePsd.end(), 1.0e-10f);
            std::fill (s.seedPsd.begin(), s.seedPsd.end(), 1.0e-10f);
            std::fill (s.minPsd.begin(), s.minPsd.end(), 1.0e-10f);
            std::fill (s.subMinPsd.begin(), s.subMinPsd.end(), std::numeric_limits<float>::max());
            std::fill (s.prevGain.begin(), s.prevGain.end(), 1.0f);
            std::fill (s.prevPosteriorSnr.begin(), s.prevPosteriorSnr.end(), 1.0f);
            std::fill (s.minHistory.begin(), s.minHistory.end(), std::numeric_limits<float>::max());
            std::fill (s.gainBuf.begin(), s.gainBuf.end(), 1.0f);
            std::fill (s.floorDominatedBuf.begin(), s.floorDominatedBuf.end(), 0.0f);
            std::fill (s.floorValueBuf.begin(), s.floorValueBuf.end(), 1.0f);
            std::fill (s.floorReasonBuf.begin(), s.floorReasonBuf.end(), (int) FloorReason::Base);
            std::fill (s.mmseGainBuf.begin(),       s.mmseGainBuf.end(),       1.0f);
            std::fill (s.signalPresenceBuf.begin(), s.signalPresenceBuf.end(), 0.0f);
            std::fill (s.xiBuf.begin(),             s.xiBuf.end(),             0.0f);
            std::fill (s.gammaBuf.begin(),          s.gammaBuf.end(),          1.0f);
            std::fill (s.floorGapBuf.begin(),       s.floorGapBuf.end(),       0.0f);
            std::fill (s.dryDelayLine.begin(), s.dryDelayLine.end(), 0.0f);
            s.inputWrite = 0;
            s.outputRead = 0;
            s.hopCounter = 0;
            s.minHistoryWrite = 0;
            s.minFrameCounter = 0;
            s.previousFrameEnergy = 1.0e-10f;
            s.onsetHoldRemaining = 0;
            s.framesSinceSeed = 0;
            s.dryDelayWrite = 0;
            s.smoothedHfAirFlatness = 0.0f;
            s.candAHfAirFlatnessLatched = false;
        }
        seededFromProfile = false;
        diagMeanGain = 1.0f;
        diagMeanGainLow = 1.0f;
        diagMeanGainHfMid = 1.0f;
        diagMeanGainHfAir = 1.0f;
        diagFloorDominatedFraction = 0.0f;
        diagMeanFloorHfMid = 1.0f;
        diagFloorDominatedFractionHfMid = 0.0f;
        diagMeanFloorHfAir = 1.0f;
        diagFloorDominatedFractionHfAir = 0.0f;
        diagFloorWinHfBaseFraction = 0.0f;
        diagFloorWinHfStructureFraction = 0.0f;
        diagFloorWinHfLowZcrFraction = 0.0f;
        diagFloorWinHfDecayFraction = 0.0f;
        diagFloorWinHfTonalFraction = 0.0f;
        diagFloorWinHfTransientFraction = 0.0f;
        diagFloorWinHfThresholdFraction = 0.0f;
        diagMeanMmseGainHfMid      = 1.0f;
        diagMeanMmseGainHfAir      = 1.0f;
        diagMeanSignalPresenceHfMid = 0.0f;
        diagMeanSignalPresenceHfAir = 0.0f;
        diagMeanXiHfMid            = 0.0f;
        diagMeanXiHfAir            = 0.0f;
        diagMeanGammaHfMid         = 1.0f;
        diagMeanGammaHfAir         = 1.0f;
        diagMeanFloorGapHfMid      = 0.0f;
        diagMeanFloorGapHfAir      = 0.0f;
        diagSeedWeight = 0.0f;
        diagOnsetActive = false;
        diagActualWetMix = 0.0f;
        diagDryPathRms = 0.0f;
        diagWetPathRms = 0.0f;
        diagPostMixRms = 0.0f;
        diagSmoothedHfAirFlatness = 0.0f;
        diagCandAHfAirActiveFraction = 0.0f;
        diagCandAHfAirEnergyRatioBlockedFraction = 0.0f;
        diagCandBHfAirEnergyRatioBlockedFraction = 0.0f;
        diagHfUpwardSlewLimitedFraction = 0.0f;
        diagEventAwarePenaltyFraction = 0.0f;
        prevMeanGammaHfAir = 1.0f;
    }

    void process (juce::AudioBuffer<float>& buffer,
                  const NoiseFrameView& view,
                  const FeatureState* features,
                  const Config& runtimeConfig)
    {
        config = runtimeConfig;
        const int n = juce::jmin (buffer.getNumSamples(), maxSamplesPerBlock);
        const int nCh = juce::jmin (numChannels, buffer.getNumChannels());

        for (int ch = 0; ch < nCh; ++ch)
        {
            auto& s = states[(size_t) ch];
            const float* src = buffer.getReadPointer (ch);
            float* dst = dry.getWritePointer (ch);
            for (int i = 0; i < n; ++i)
            {
                dst[i] = s.dryDelayLine[(size_t) s.dryDelayWrite];
                s.dryDelayLine[(size_t) s.dryDelayWrite] = src[i];
                s.dryDelayWrite = (s.dryDelayWrite + 1) % dryDelaySamples;
            }
        }

        if (! seededFromProfile && view.hasProfile && view.profile != nullptr)
            seedNoiseProfile (view.profile, view.numBins);

        for (int ch = 0; ch < nCh; ++ch)
            processChannel (buffer.getWritePointer (ch), n, states[(size_t) ch], view, features);

        const float wet = juce::jlimit (0.0f, 1.0f, config.wetMix);
        diagActualWetMix = wet;
        diagDryPathRms = bufferRms (dry, nCh, n);
        diagWetPathRms = bufferRms (buffer, nCh, n);

        if (wet < 0.999f)
        {
            const float dryMix = 1.0f - wet;
            for (int ch = 0; ch < nCh; ++ch)
            {
                const float* d = dry.getReadPointer (ch);
                float* w = buffer.getWritePointer (ch);
                for (int i = 0; i < n; ++i)
                    w[i] = dryMix * d[i] + wet * w[i];
            }
        }
        diagPostMixRms = bufferRms (buffer, nCh, n);

        {
            float gainSum = 0.0f;
            int gainCount = 0;
            bool anyOnset = false;
            for (int ch = 0; ch < nCh; ++ch)
            {
                const auto& s = states[(size_t) ch];
                for (int k = 0; k < numBins; ++k)
                    gainSum += s.prevGain[(size_t) k];
                gainCount += numBins;
                if (s.onsetHoldRemaining > 0) anyOnset = true;
            }
            diagMeanGain = gainCount > 0 ? gainSum / (float) gainCount : 1.0f;
            diagSeedWeight = seededFromProfile
                ? std::exp (-(float) states[0].framesSinceSeed / juce::jmax (1.0f, config.priorDecayFrames))
                : 0.0f;
            diagOnsetActive = anyOnset;
            updateSubBandGainDiagnostics();
            prevMeanGammaHfAir = diagMeanGammaHfAir;
        }
    }

    float getDiagMeanGain()    const noexcept { return diagMeanGain; }
    float getDiagMeanGainLow() const noexcept { return diagMeanGainLow; }
    float getDiagMeanGainHfMid() const noexcept { return diagMeanGainHfMid; }
    float getDiagMeanGainHfAir() const noexcept { return diagMeanGainHfAir; }
    float getDiagFloorDominatedFraction() const noexcept { return diagFloorDominatedFraction; }
    float getDiagMeanFloorHfMid()              const noexcept { return diagMeanFloorHfMid; }
    float getDiagFloorDominatedFractionHfMid() const noexcept { return diagFloorDominatedFractionHfMid; }
    float getDiagMeanFloorHfAir()              const noexcept { return diagMeanFloorHfAir; }
    float getDiagFloorDominatedFractionHfAir() const noexcept { return diagFloorDominatedFractionHfAir; }
    float getDiagFloorWinHfBaseFraction()      const noexcept { return diagFloorWinHfBaseFraction; }
    float getDiagFloorWinHfStructureFraction() const noexcept { return diagFloorWinHfStructureFraction; }
    float getDiagFloorWinHfLowZcrFraction()    const noexcept { return diagFloorWinHfLowZcrFraction; }
    float getDiagFloorWinHfDecayFraction()     const noexcept { return diagFloorWinHfDecayFraction; }
    float getDiagFloorWinHfTonalFraction()     const noexcept { return diagFloorWinHfTonalFraction; }
    float getDiagFloorWinHfTransientFraction() const noexcept { return diagFloorWinHfTransientFraction; }
    float getDiagFloorWinHfThresholdFraction() const noexcept { return diagFloorWinHfThresholdFraction; }
    float getDiagMeanMmseGainHfMid()       const noexcept { return diagMeanMmseGainHfMid; }
    float getDiagMeanMmseGainHfAir()       const noexcept { return diagMeanMmseGainHfAir; }
    float getDiagMeanSignalPresenceHfMid() const noexcept { return diagMeanSignalPresenceHfMid; }
    float getDiagMeanSignalPresenceHfAir() const noexcept { return diagMeanSignalPresenceHfAir; }
    float getDiagMeanXiHfMid()             const noexcept { return diagMeanXiHfMid; }
    float getDiagMeanXiHfAir()             const noexcept { return diagMeanXiHfAir; }
    float getDiagMeanGammaHfMid()          const noexcept { return diagMeanGammaHfMid; }
    float getDiagMeanGammaHfAir()          const noexcept { return diagMeanGammaHfAir; }
    float getDiagMeanFloorGapHfMid()       const noexcept { return diagMeanFloorGapHfMid; }
    float getDiagMeanFloorGapHfAir()       const noexcept { return diagMeanFloorGapHfAir; }
    float getDiagSmoothedHfAirFlatness()     const noexcept { return diagSmoothedHfAirFlatness; }
    float getDiagCandAHfAirActiveFraction()  const noexcept { return diagCandAHfAirActiveFraction; }
    float getDiagCandAHfAirEnergyRatioBlockedFraction() const noexcept { return diagCandAHfAirEnergyRatioBlockedFraction; }
    float getDiagCandBHfAirEnergyRatioBlockedFraction() const noexcept { return diagCandBHfAirEnergyRatioBlockedFraction; }
    float getDiagHfUpwardSlewLimitedFraction() const noexcept { return diagHfUpwardSlewLimitedFraction; }
    float getDiagEventAwarePenaltyFraction() const noexcept { return diagEventAwarePenaltyFraction; }
    float getDiagSeedWeight()  const noexcept { return diagSeedWeight; }
    bool  getDiagOnsetActive() const noexcept { return diagOnsetActive; }
    int   getActiveFftSize()   const noexcept { return fftSize; }
    float getDiagActualWetMix() const noexcept { return diagActualWetMix; }
    float getDiagDryPathRms()   const noexcept { return diagDryPathRms; }
    float getDiagWetPathRms()   const noexcept { return diagWetPathRms; }
    float getDiagPostMixRms()   const noexcept { return diagPostMixRms; }

private:
    static constexpr int kMaxChannels = 2;
    static constexpr int kMinHistoryWindows = 8;

    enum class FloorReason : int
    {
        Base = 0,
        TailBase,
        StructureBase,
        LowZcr,
        Decay,
        HighBandUser,
        Tonal,
        Transient,
        Threshold,
        Absolute
    };

    struct FloorInfo
    {
        float value = 1.0f;
        FloorReason reason = FloorReason::Base;
    };

    static float bufferRms (const juce::AudioBuffer<float>& b, int nCh, int n) noexcept
    {
        double sum = 0.0;
        int count = 0;
        const int chans = juce::jmin (nCh, b.getNumChannels());
        const int samples = juce::jmin (n, b.getNumSamples());
        for (int ch = 0; ch < chans; ++ch)
        {
            const float* x = b.getReadPointer (ch);
            for (int i = 0; i < samples; ++i)
            {
                const double v = (double) x[i];
                sum += v * v;
            }
            count += samples;
        }
        return count > 0 ? (float) std::sqrt (sum / (double) count) : 0.0f;
    }

    void updateSubBandGainDiagnostics() noexcept
    {
        double lowSum = 0.0, midSum = 0.0, airSum = 0.0, floorSum = 0.0;
        int lowCount = 0, midCount = 0, airCount = 0, floorCount = 0;
        double midFloorSum = 0.0, midFloorDomSum = 0.0;
        double airFloorSum = 0.0, airFloorDomSum = 0.0;
        int midFloorCount = 0, airFloorCount = 0;
        double midMmseSum = 0.0, airMmseSum = 0.0;
        double midSigPresSum = 0.0, airSigPresSum = 0.0;
        double midXiSum = 0.0, airXiSum = 0.0;
        double midGammaSum = 0.0, airGammaSum = 0.0;
        double midFloorGapSum = 0.0, airFloorGapSum = 0.0;
        int hfReasonCount = 0;
        int hfBaseWins = 0, hfStructureWins = 0, hfLowZcrWins = 0, hfDecayWins = 0;
        int hfTonalWins = 0, hfTransientWins = 0, hfThresholdWins = 0;

        for (const auto& s : states)
        {
            for (int k = 0; k < numBins; ++k)
            {
                const double g = (double) s.prevGain[(size_t) k];
                const bool isHf = isHfAirBin (k) || isHfMidBin (k);
                if (isHfAirBin (k))
                {
                    airSum += g;
                    ++airCount;
                    airFloorSum    += (double) s.floorValueBuf[(size_t) k];
                    airFloorDomSum += (double) s.floorDominatedBuf[(size_t) k];
                    ++airFloorCount;
                    airMmseSum    += (double) s.mmseGainBuf[(size_t) k];
                    airSigPresSum += (double) s.signalPresenceBuf[(size_t) k];
                    airXiSum      += (double) s.xiBuf[(size_t) k];
                    airGammaSum   += (double) s.gammaBuf[(size_t) k];
                    airFloorGapSum += (double) s.floorGapBuf[(size_t) k];
                }
                else if (isHfMidBin (k))
                {
                    midSum += g;
                    ++midCount;
                    midFloorSum    += (double) s.floorValueBuf[(size_t) k];
                    midFloorDomSum += (double) s.floorDominatedBuf[(size_t) k];
                    ++midFloorCount;
                    midMmseSum    += (double) s.mmseGainBuf[(size_t) k];
                    midSigPresSum += (double) s.signalPresenceBuf[(size_t) k];
                    midXiSum      += (double) s.xiBuf[(size_t) k];
                    midGammaSum   += (double) s.gammaBuf[(size_t) k];
                    midFloorGapSum += (double) s.floorGapBuf[(size_t) k];
                }
                else
                {
                    lowSum += g;
                    ++lowCount;
                }

                floorSum += (double) s.floorDominatedBuf[(size_t) k];
                ++floorCount;

                if (isHf)
                {
                    ++hfReasonCount;
                    switch ((FloorReason) s.floorReasonBuf[(size_t) k])
                    {
                        case FloorReason::Base:
                        case FloorReason::HighBandUser:
                        case FloorReason::Absolute:
                            ++hfBaseWins;
                            break;
                        case FloorReason::TailBase:
                        case FloorReason::StructureBase:
                            ++hfStructureWins;
                            break;
                        case FloorReason::LowZcr:
                            ++hfLowZcrWins;
                            break;
                        case FloorReason::Decay:
                            ++hfDecayWins;
                            break;
                        case FloorReason::Tonal:
                            ++hfTonalWins;
                            break;
                        case FloorReason::Transient:
                            ++hfTransientWins;
                            break;
                        case FloorReason::Threshold:
                            ++hfThresholdWins;
                            break;
                    }
                }
            }
        }

        diagMeanGainLow = lowCount > 0 ? (float) (lowSum / (double) lowCount) : 1.0f;
        diagMeanGainHfMid = midCount > 0 ? (float) (midSum / (double) midCount) : 1.0f;
        diagMeanGainHfAir = airCount > 0 ? (float) (airSum / (double) airCount) : 1.0f;
        diagFloorDominatedFraction = floorCount > 0 ? (float) (floorSum / (double) floorCount) : 0.0f;
        diagMeanFloorHfMid = midFloorCount > 0 ? (float) (midFloorSum / (double) midFloorCount) : 1.0f;
        diagFloorDominatedFractionHfMid = midFloorCount > 0 ? (float) (midFloorDomSum / (double) midFloorCount) : 0.0f;
        diagMeanFloorHfAir = airFloorCount > 0 ? (float) (airFloorSum / (double) airFloorCount) : 1.0f;
        diagFloorDominatedFractionHfAir = airFloorCount > 0 ? (float) (airFloorDomSum / (double) airFloorCount) : 0.0f;
        diagFloorWinHfBaseFraction      = hfReasonCount > 0 ? (float) hfBaseWins      / (float) hfReasonCount : 0.0f;
        diagFloorWinHfStructureFraction = hfReasonCount > 0 ? (float) hfStructureWins / (float) hfReasonCount : 0.0f;
        diagFloorWinHfLowZcrFraction    = hfReasonCount > 0 ? (float) hfLowZcrWins    / (float) hfReasonCount : 0.0f;
        diagFloorWinHfDecayFraction     = hfReasonCount > 0 ? (float) hfDecayWins     / (float) hfReasonCount : 0.0f;
        diagFloorWinHfTonalFraction     = hfReasonCount > 0 ? (float) hfTonalWins     / (float) hfReasonCount : 0.0f;
        diagFloorWinHfTransientFraction = hfReasonCount > 0 ? (float) hfTransientWins / (float) hfReasonCount : 0.0f;
        diagFloorWinHfThresholdFraction = hfReasonCount > 0 ? (float) hfThresholdWins / (float) hfReasonCount : 0.0f;
        diagMeanMmseGainHfMid      = midCount > 0 ? (float) (midMmseSum    / (double) midCount) : 1.0f;
        diagMeanMmseGainHfAir      = airCount > 0 ? (float) (airMmseSum    / (double) airCount) : 1.0f;
        diagMeanSignalPresenceHfMid = midCount > 0 ? (float) (midSigPresSum / (double) midCount) : 0.0f;
        diagMeanSignalPresenceHfAir = airCount > 0 ? (float) (airSigPresSum / (double) airCount) : 0.0f;
        diagMeanXiHfMid            = midCount > 0 ? (float) (midXiSum      / (double) midCount) : 0.0f;
        diagMeanXiHfAir            = airCount > 0 ? (float) (airXiSum      / (double) airCount) : 0.0f;
        diagMeanGammaHfMid         = midCount > 0 ? (float) (midGammaSum   / (double) midCount) : 1.0f;
        diagMeanGammaHfAir         = airCount > 0 ? (float) (airGammaSum   / (double) airCount) : 1.0f;
        diagMeanFloorGapHfMid      = midCount > 0 ? (float) (midFloorGapSum / (double) midCount) : 0.0f;
        diagMeanFloorGapHfAir      = airCount > 0 ? (float) (airFloorGapSum / (double) airCount) : 0.0f;
    }

    struct ChannelState
    {
        std::vector<float> inputRing;
        std::vector<float> olaRing;
        std::vector<float> normRing;
        std::vector<float> smoothPsd;
        std::vector<float> neighbourPsd;
        std::vector<float> noisePsd;
        std::vector<float> seedPsd;
        std::vector<float> minPsd;
        std::vector<float> subMinPsd;
        std::vector<float> prevGain;
        std::vector<float> prevPosteriorSnr;
        std::vector<float> minHistory;
        std::vector<float> gainBuf;
        std::vector<float> floorDominatedBuf;
        std::vector<float> floorValueBuf;    // operative per-bin floor after all protection logic
        std::vector<int> floorReasonBuf;     // FloorReason winner for the operative floor
        std::vector<float> mmseGainBuf;       // MMSE gain before floor clamping (diagnostic)
        std::vector<float> signalPresenceBuf; // signal-presence probability H1 (diagnostic)
        std::vector<float> xiBuf;             // a priori SNR xi (diagnostic)
        std::vector<float> gammaBuf;          // a posteriori SNR gamma (diagnostic)
        std::vector<float> floorGapBuf;       // final_gain - floor (diagnostic; ≤ 0 when floor-dominated)
        std::vector<float> dryDelayLine; // fftSize - 1 samples: measured unity-OLA wet-path delay
        int inputWrite = 0;
        int outputRead = 0;
        int hopCounter = 0;
        int minFrameCounter = 0;
        int minHistoryWrite = 0;
        int onsetHoldRemaining = 0;
        int framesSinceSeed = 0;
        int dryDelayWrite = 0;
        float previousFrameEnergy = 1.0e-10f;
        float smoothedHfAirFlatness = 0.0f;
        // Stage 9: hysteresis latch for CandA HfAir instant flatness gate.
        // ON when tonalness < 0.65; stays ON until tonalness >= 0.67 (2% dead-band).
        bool candAHfAirFlatnessLatched = false;
    };

    double sampleRate = 44100.0;
    int maxSamplesPerBlock = 512;
    int numChannels = 2;
    int fftSize = 1024;
    int hopSize = 512;
    int dryDelaySamples = 1023;
    int numBins = 512;
    int ringSize = 4096;
    int fftOrder = 10;
    int framesPerMinWindow = 8;
    bool seededFromProfile = false;
    float diagMeanGain   = 1.0f;
    float diagMeanGainLow = 1.0f;
    float diagMeanGainHfMid = 1.0f;
    float diagMeanGainHfAir = 1.0f;
    float diagFloorDominatedFraction = 0.0f;
    float diagMeanFloorHfMid = 1.0f;
    float diagFloorDominatedFractionHfMid = 0.0f;
    float diagMeanFloorHfAir = 1.0f;
    float diagFloorDominatedFractionHfAir = 0.0f;
    float diagFloorWinHfBaseFraction = 0.0f;
    float diagFloorWinHfStructureFraction = 0.0f;
    float diagFloorWinHfLowZcrFraction = 0.0f;
    float diagFloorWinHfDecayFraction = 0.0f;
    float diagFloorWinHfTonalFraction = 0.0f;
    float diagFloorWinHfTransientFraction = 0.0f;
    float diagFloorWinHfThresholdFraction = 0.0f;
    float diagMeanMmseGainHfMid       = 1.0f;
    float diagMeanMmseGainHfAir       = 1.0f;
    float diagMeanSignalPresenceHfMid  = 0.0f;
    float diagMeanSignalPresenceHfAir  = 0.0f;
    float diagMeanXiHfMid             = 0.0f;
    float diagMeanXiHfAir             = 0.0f;
    float diagMeanGammaHfMid          = 1.0f;
    float diagMeanGammaHfAir          = 1.0f;
    float diagMeanFloorGapHfMid       = 0.0f;
    float diagMeanFloorGapHfAir       = 0.0f;
    float diagSeedWeight = 0.0f;
    bool  diagOnsetActive = false;
    float diagActualWetMix = 0.0f;
    float diagDryPathRms   = 0.0f;
    float diagWetPathRms   = 0.0f;
    float diagPostMixRms   = 0.0f;
    float diagSmoothedHfAirFlatness      = 0.0f;
    float diagCandAHfAirActiveFraction   = 0.0f;
    float diagCandAHfAirEnergyRatioBlockedFraction = 0.0f;
    float diagCandBHfAirEnergyRatioBlockedFraction = 0.0f;
    float diagHfUpwardSlewLimitedFraction = 0.0f; // Stage 10: fraction of HfMid+HfAir bins slew-limited this frame
    float diagEventAwarePenaltyFraction = 0.0f; // Stage 11A: fraction of HfMid+HfAir bins gain-ceiling penalized

    static constexpr float kCandAHfAirMinEnergyRatioDb   = -6.0f;
    // Stage 9: 0.65 turn-on / 0.67 turn-off tonalness hysteresis (2% dead-band).
    // Prevents a ~0.002 flatness jitter from toggling CandA and spiking DD xi.
    static constexpr float kCandAHfAirTonalnessOnThresh  = 0.65f;
    static constexpr float kCandAHfAirTonalnessOffThresh = 0.67f;
    // Stage 10E: HissSafe-only HF upward gain slew — max +0.4 dB per STFT frame (~5.8 ms at 44.1 kHz).
    // Conditional on hiss_level < kHfSlewHissLevelThresh: disabled for pure steady tape hiss
    // (hiss_level ≈ 1.0) to prevent gain ratchet. Active for mixed hiss+musical content where
    // intermittent events would otherwise open the HF gain abruptly.
    static constexpr float kHfUpwardSlewMaxDb       = 0.4f;
    static constexpr float kHfSlewHissLevelThresh   = 0.5f;
    static constexpr float kEventAwareHissLevelLower = 0.003f;
    static constexpr float kEventAwareHissLevelUpper = 0.40f;
    static constexpr float kEventAwareGammaLower     = 0.75f;
    static constexpr float kEventAwareGammaUpper     = 2.00f;
    static constexpr float kEventAwarePenalty        = 0.87f;
    static constexpr float kHfAirSmoothedTauSeconds = 0.150f;
    float hfAirSmoothedAlpha = 0.9620f; // computed in prepare()
    float prevMeanGammaHfAir = 1.0f;

    Config config;
    std::unique_ptr<juce::dsp::FFT> fft;
    juce::AudioBuffer<float> dry;
    std::vector<ChannelState> states;
    std::vector<float> window, power;
    std::vector<std::complex<float>> fftIn, fftOut;

    void processChannel (float* data, int n, ChannelState& state,
                         const NoiseFrameView& view,
                         const FeatureState* features)
    {
        for (int i = 0; i < n; ++i)
        {
            state.inputRing[(size_t) state.inputWrite] = data[i];
            state.inputWrite = (state.inputWrite + 1) % fftSize;

            if (++state.hopCounter >= hopSize)
            {
                state.hopCounter = 0;
                processFrame (state, view, features);
            }

            const int r = state.outputRead;
            const float norm = state.normRing[(size_t) r];
            data[i] = (norm > 1.0e-5f) ? state.olaRing[(size_t) r] / norm : 0.0f;
            state.olaRing[(size_t) r] = 0.0f;
            state.normRing[(size_t) r] = 0.0f;
            state.outputRead = (state.outputRead + 1) % ringSize;
        }
    }

    void processFrame (ChannelState& state, const NoiseFrameView& view, const FeatureState* features)
    {
        for (int i = 0; i < fftSize; ++i)
        {
            const int idx = (state.inputWrite + i) % fftSize;
            const float w = window[(size_t) i];
            const float x = state.inputRing[(size_t) idx] * w;
            fftIn[(size_t) i] = { x, 0.0f };
        }

        fft->perform (fftIn.data(), fftOut.data(), false);

        float frameEnergy = 0.0f;
        for (int k = 0; k < numBins; ++k)
        {
            const float re = fftOut[(size_t) k].real();
            const float im = fftOut[(size_t) k].imag();
            const float p = (re * re + im * im) / (float) (fftSize * fftSize);
            power[(size_t) k] = juce::jmax (p, 1.0e-14f);
            frameEnergy += power[(size_t) k];
        }

        updateNoiseTracker (state, features);
        const bool onsetLike = frameEnergy > state.previousFrameEnergy * 1.85f && frameEnergy > 1.0e-9f;
        state.previousFrameEnergy = 0.92f * state.previousFrameEnergy + 0.08f * frameEnergy;
        if (onsetLike)
            state.onsetHoldRemaining = juce::jmax (state.onsetHoldRemaining, config.onsetHoldFrames);

        const float globalSnr = computeGlobalSnr (state);

        // === Pass 1: compute per-bin gains into gainBuf ===
        int candBHfAirFlatEligible = 0, candBHfAirRatioBlocked = 0;
        for (int k = 0; k < numBins; ++k)
        {
            const float gamma = juce::jlimit (0.01f, 80.0f, power[(size_t) k] / (state.noisePsd[(size_t) k] + 1.0e-14f));
            const float xiInst = juce::jmax (gamma - 1.0f, 0.0f);
            const float xi = juce::jlimit (0.0f, 60.0f,
                config.ddSmoothing * state.prevGain[(size_t) k] * state.prevGain[(size_t) k] * state.prevPosteriorSnr[(size_t) k]
                + (1.0f - config.ddSmoothing) * xiInst);

            const float v = gamma * xi / (1.0f + xi);
            const float mmseGain = (xi / (1.0f + xi)) * std::exp (0.5f * expintApprox (juce::jmax (v, 1.0e-5f)));
            const float localXi = localAverageXi (state, k);
            const float signalPresence = signalPresenceProbability (xi, gamma, v, localXi, globalSnr, k, features);
            const auto floorInfo = protectedMinGainInfoForBin (k, features);
            const float floor = floorInfo.value;
            float gain = std::pow (juce::jlimit (floor, 1.0f, mmseGain), signalPresence)
                       * std::pow (floor, 1.0f - signalPresence);
            gain = juce::jlimit (floor, 1.0f, gain);

            state.gainBuf[(size_t) k] = gain;
            state.floorDominatedBuf[(size_t) k] = (floor >= mmseGain - 1.0e-4f) ? 1.0f : 0.0f;
            state.floorValueBuf[(size_t) k] = floor;
            state.floorReasonBuf[(size_t) k] = (int) floorInfo.reason;
            state.mmseGainBuf[(size_t) k]       = mmseGain;
            state.signalPresenceBuf[(size_t) k] = signalPresence;
            state.xiBuf[(size_t) k]             = xi;
            state.gammaBuf[(size_t) k]          = gamma;
            state.floorGapBuf[(size_t) k]       = gain - floor;
            state.prevPosteriorSnr[(size_t) k] = gamma;
            // Candidate B: cap stored DD feedback gamma for HissSafe flat HF bins.
            if (isHissSafeCandBFlatBin (k, features))
                state.prevPosteriorSnr[(size_t) k] = juce::jmin (state.prevPosteriorSnr[(size_t) k], 3.0f);
            if (isHfAirBin (k) && features != nullptr && features->valid)
            {
                if ((1.0f - features->hfAirFlatness) < 0.65f)
                {
                    ++candBHfAirFlatEligible;
                    if (! passesCandAHfAirEnergyRatioGate (features))
                        ++candBHfAirRatioBlocked;
                }
            }
        }
        diagCandBHfAirEnergyRatioBlockedFraction = (candBHfAirFlatEligible > 0)
            ? (float) candBHfAirRatioBlocked / (float) candBHfAirFlatEligible : 0.0f;

        // Onset cap — fades linearly from onsetCapGain (full hold) to 0.5*onsetCapGain (last frame)
        // so the transition out of onset protection is smooth rather than a hard step.
        if (state.onsetHoldRemaining > 0)
        {
            const float holdFrac = juce::jmin (1.0f,
                (float) state.onsetHoldRemaining / (float) juce::jmax (1, config.onsetHoldFrames));
            const float cap = config.onsetCapGain * (0.50f + 0.50f * holdFrac);
            for (int k = 0; k < numBins; ++k)
                state.gainBuf[(size_t) k] = juce::jmax (state.gainBuf[(size_t) k], cap);
        }

        // === Pass 2: 3-tap spatial gain smoothing (reduces per-bin musical noise) ===
        // Uses original (pre-update) values for neighbours: save prev before overwriting.
        {
            const float nw = config.spatialGainSmoothing;
            if (nw > 0.0f && numBins >= 3)
            {
                float prev = state.gainBuf[0];
                for (int k = 1; k < numBins - 1; ++k)
                {
                    const float curr = state.gainBuf[(size_t) k];
                    state.gainBuf[(size_t) k] = nw * prev
                                              + (1.0f - 2.0f * nw) * curr
                                              + nw * state.gainBuf[(size_t) k + 1];
                    prev = curr;
                }
            }
        }

        applyReleaseSmoothing (state);

        // Stage 10E: HissSafe-only HF upward slew limit, conditional on source context.
        // Caps per-bin HfMid/HfAir gain rise to kHfUpwardSlewMaxDb per STFT frame, preventing
        // abrupt hiss-bed openings from harmonic pop events (mixed hiss+musical content).
        // Disabled when hiss_level >= kHfSlewHissLevelThresh (pure steady hiss, e.g. tape hiss):
        // steady hiss tracker oscillations cause a gain ratchet under unconditional slew.
        // Applied after all MMSE/floor/release decisions; prevGain reflects previous slew-limited gain.
        const bool slewCondition = config.modePolicy == ModePolicy::HissSafe
            && (features == nullptr || !features->valid
                || features->hissLevel < kHfSlewHissLevelThresh);
        if (slewCondition)
        {
            const float maxUpRatio = juce::Decibels::decibelsToGain (kHfUpwardSlewMaxDb);
            int slewLimited = 0, slewChecked = 0;
            for (int k = 0; k < numBins; ++k)
            {
                if (isHfMidBin (k) || isHfAirBin (k))
                {
                    ++slewChecked;
                    const float cap = state.prevGain[(size_t) k] * maxUpRatio;
                    if (state.gainBuf[(size_t) k] > cap)
                    {
                        state.gainBuf[(size_t) k] = cap;
                        ++slewLimited;
                    }
                }
            }
            diagHfUpwardSlewLimitedFraction = slewChecked > 0
                ? (float) slewLimited / (float) slewChecked : 0.0f;
        }
        else
        {
            diagHfUpwardSlewLimitedFraction = 0.0f;
        }

        // Stage 11A: HissSafe-only event-aware HF gain ceiling.
        // Applies only in mixed hiss-bed + moderate-SNR context and preserves existing floors.
        const bool eventAwareCondition = config.modePolicy == ModePolicy::HissSafe
            && features != nullptr && features->valid
            && features->hissLevel >= kEventAwareHissLevelLower
            && features->hissLevel <= kEventAwareHissLevelUpper
            && prevMeanGammaHfAir >= kEventAwareGammaLower
            && prevMeanGammaHfAir <= kEventAwareGammaUpper;
        if (eventAwareCondition)
        {
            int penalized = 0, checked = 0;
            for (int k = 0; k < numBins; ++k)
            {
                if (isHfMidBin (k) || isHfAirBin (k))
                {
                    ++checked;
                    const float current = state.gainBuf[(size_t) k];
                    const float capped = juce::jmax (state.floorValueBuf[(size_t) k],
                                                     current * kEventAwarePenalty);
                    if (capped < current - 1.0e-6f)
                    {
                        state.gainBuf[(size_t) k] = capped;
                        ++penalized;
                    }
                }
            }
            diagEventAwarePenaltyFraction = checked > 0
                ? (float) penalized / (float) checked : 0.0f;
        }
        else
        {
            diagEventAwarePenaltyFraction = 0.0f;
        }

        // === Pass 3: apply spatially-smoothed gains; update prevGain for next-frame DD ===
        fftOut[0] = { fftOut[0].real() * state.gainBuf[0], 0.0f };
        state.prevGain[0] = state.gainBuf[0];
        for (int k = 1; k < numBins; ++k)
        {
            fftOut[(size_t) k] *= state.gainBuf[(size_t) k];
            fftOut[(size_t) (fftSize - k)] = std::conj (fftOut[(size_t) k]);
            state.prevGain[(size_t) k] = state.gainBuf[(size_t) k];
        }
        fftOut[(size_t) numBins] = { 0.0f, 0.0f };
        fft->perform (fftOut.data(), fftIn.data(), true);

        for (int i = 0; i < fftSize; ++i)
        {
            const int pos = (state.outputRead + i) % ringSize;
            const float w = window[(size_t) i];
            state.olaRing[(size_t) pos] += fftIn[(size_t) i].real() * w;
            state.normRing[(size_t) pos] += w * w;
        }

        if (state.onsetHoldRemaining > 0)
            --state.onsetHoldRemaining;
    }

    void updateNoiseTracker (ChannelState& state, const FeatureState* features)
    {
        const float frameRate = (float) (sampleRate / (double) hopSize);
        const float alpha = std::exp (-1.0f / juce::jmax (frameRate * config.psdTimeConstantSeconds, 1.0f));
        const float seedWeight = seededFromProfile
            ? std::exp (-(float) state.framesSinceSeed / juce::jmax (1.0f, config.priorDecayFrames))
            : 0.0f;

        if (config.modePolicy == ModePolicy::HissSafe && features != nullptr && features->valid)
        {
            state.smoothedHfAirFlatness = hfAirSmoothedAlpha * state.smoothedHfAirFlatness
                                        + (1.0f - hfAirSmoothedAlpha) * features->hfAirFlatness;
            // Stage 9: hysteresis latch — prevent a tiny flatness jitter from deactivating CandA.
            // Latch ON when tonalness (1-flatness) < 0.65; stays ON until tonalness >= 0.67.
            const float tonalness = 1.0f - features->hfAirFlatness;
            if (! state.candAHfAirFlatnessLatched)
                state.candAHfAirFlatnessLatched = (tonalness < kCandAHfAirTonalnessOnThresh);
            else
                state.candAHfAirFlatnessLatched = (tonalness < kCandAHfAirTonalnessOffThresh);
        }
        diagSmoothedHfAirFlatness = state.smoothedHfAirFlatness;

        int candAHfAirActive = 0, candAHfAirTotal = 0;
        int candAHfAirRatioEligible = 0, candAHfAirRatioBlocked = 0;

        for (int k = 0; k < numBins; ++k)
        {
            const float p = power[(size_t) k];
            // Gate smoothPsd update when signal was likely present last frame.
            // prevGain^2 * prevPosteriorSnr is the previous DD a priori SNR for this bin.
            const float prevXi = state.prevGain[(size_t) k] * state.prevGain[(size_t) k]
                               * state.prevPosteriorSnr[(size_t) k];
            const float prevSigProb = prevXi / (prevXi + 1.0f);
            const float effectiveAlpha = juce::jmin (0.9995f, alpha + (1.0f - alpha) * prevSigProb * 0.80f);
            state.smoothPsd[(size_t) k] = effectiveAlpha * state.smoothPsd[(size_t) k]
                                        + (1.0f - effectiveAlpha) * p;
        }

        for (int k = 0; k < numBins; ++k)
        {
            const float left  = state.smoothPsd[(size_t) juce::jmax (0, k - 1)];
            const float mid   = state.smoothPsd[(size_t) k];
            const float right = state.smoothPsd[(size_t) juce::jmin (numBins - 1, k + 1)];
            state.neighbourPsd[(size_t) k] = 0.25f * left + 0.50f * mid + 0.25f * right;
            state.subMinPsd[(size_t) k] = juce::jmin (state.subMinPsd[(size_t) k], state.neighbourPsd[(size_t) k]);

            const float gamma = power[(size_t) k] / (state.noisePsd[(size_t) k] + 1.0e-14f);
            const float nearMin = state.neighbourPsd[(size_t) k] / (state.minPsd[(size_t) k] + 1.0e-14f);
            const float rawNoiseProb = juce::jlimit (0.0f, 1.0f, (2.8f - gamma) / 2.0f)
                                     * juce::jlimit (0.0f, 1.0f, (3.5f - nearMin) / 2.5f);
            // Suppress noise update when signal was likely present last frame (IMCRA-style gating).
            const float prevXi = state.prevGain[(size_t) k] * state.prevGain[(size_t) k]
                               * state.prevPosteriorSnr[(size_t) k];
            const float signalGate = prevXi / (prevXi + 1.0f);
            const float noiseProb = rawNoiseProb * (1.0f - 0.80f * signalGate);
            // Candidate A-expanded: for HissSafe flat HF bins, three coupled fixes:
            //   (a) noiseProb floor 0.15 — lowers beta from 0.995 to 0.9755.
            //   (b) trackTarget = raw power instead of neighbourPsd.
            //   (c) bypass minPsd×4.5 upper cap via maxPsd=1.0.
            // Root-cause chain for HS001 tape hiss (2-sec silence before onset):
            //   During silence: minPsd converges to ~1e-14 (all 8 minHistory slots filled
            //   with near-zero silent-period smoothPsd values).
            //   At hiss onset: cap = minPsd×4.5 ≈ 4.5e-14 << power → noisePsd trapped
            //   near zero for 248 frames (1.44 sec) until all minHistory slots flush.
            //   Fix (c): maxPsd=1.0 for hfFlatBin → noisePsd = 0.0245×P at onset,
            //   gamma drops from ~19 to < 5.0 within ~4 STFT frames (≈47 ms).
            //   Self-terminating once gamma < ~1.5 (rawNoiseProb > 0 → floor inactive).
            //   TS003 HfMid: predicate fires ~5% of frames (Stage 3). HfAir: smoothed
            //   dual-gate (Option B, Stage 6): instant tonalness < 0.65 AND sustained
            //   smoothedHfAirFlatness > 0.35 (tau=150 ms) — see isHissSafeCandATrackerBin.
            const bool hfFlatBin = isHissSafeCandATrackerBin (k, features, state);
            if (isHfAirBin (k))
            {
                ++candAHfAirTotal;
                if (hfFlatBin) ++candAHfAirActive;
                if (passesCandAHfAirFlatnessGate (features, state))
                {
                    ++candAHfAirRatioEligible;
                    if (! passesCandAHfAirEnergyRatioGate (features))
                        ++candAHfAirRatioBlocked;
                }
            }
            const float effectiveNoiseProb = hfFlatBin ? juce::jmax (noiseProb, 0.15f) : noiseProb;
            const float beta = 0.995f - 0.13f * effectiveNoiseProb;
            const float trackTarget = hfFlatBin ? power[(size_t) k] : state.neighbourPsd[(size_t) k];
            const float tracked = beta * state.noisePsd[(size_t) k] + (1.0f - beta) * trackTarget;
            const float minFloor = state.minPsd[(size_t) k] * config.minimaBiasInflation + 1.0e-14f;
            const float maxPsd = hfFlatBin ? 1.0f : state.minPsd[(size_t) k] * 4.5f + 1.0e-14f;
            const float capped = juce::jlimit (minFloor, maxPsd, tracked);
            state.noisePsd[(size_t) k] = seedWeight * state.seedPsd[(size_t) k] + (1.0f - seedWeight) * capped;
            state.noisePsd[(size_t) k] = juce::jmax (state.noisePsd[(size_t) k], 1.0e-14f);
        }
        diagCandAHfAirActiveFraction = (candAHfAirTotal > 0)
            ? (float) candAHfAirActive / (float) candAHfAirTotal : 0.0f;
        diagCandAHfAirEnergyRatioBlockedFraction = (candAHfAirRatioEligible > 0)
            ? (float) candAHfAirRatioBlocked / (float) candAHfAirRatioEligible : 0.0f;

        if (++state.minFrameCounter >= framesPerMinWindow)
        {
            state.minFrameCounter = 0;
            for (int k = 0; k < numBins; ++k)
            {
                state.minHistory[(size_t) state.minHistoryWrite * (size_t) numBins + (size_t) k] = state.subMinPsd[(size_t) k];
                float m = state.subMinPsd[(size_t) k];
                for (int w = 0; w < kMinHistoryWindows; ++w)
                    m = juce::jmin (m, state.minHistory[(size_t) w * (size_t) numBins + (size_t) k]);
                state.minPsd[(size_t) k] = juce::jmax (m, 1.0e-14f);
                state.subMinPsd[(size_t) k] = std::numeric_limits<float>::max();
            }
            state.minHistoryWrite = (state.minHistoryWrite + 1) % kMinHistoryWindows;
        }

        if (seededFromProfile)
            ++state.framesSinceSeed;
    }

    static void raiseFloorIfNeeded (float& floor, FloorReason& reason,
                                    float candidate, FloorReason candidateReason) noexcept
    {
        if (candidate > floor)
        {
            floor = candidate;
            reason = candidateReason;
        }
    }

    float protectedMinGainForBin (int bin, const FeatureState* f) const noexcept
    {
        return protectedMinGainInfoForBin (bin, f).value;
    }

    FloorInfo protectedMinGainInfoForBin (int bin, const FeatureState* f) const noexcept
    {
        float floor = config.minGain;
        FloorReason reason = FloorReason::Base;
        if (f != nullptr && f->valid)
        {
            switch (config.modePolicy)
            {
                case ModePolicy::TailSafe:
                {
                    const float structureCue = structurePersistenceCue (*f);
                    raiseFloorIfNeeded (floor, reason, 0.58f + 0.30f * juce::jlimit (0.0f, 1.0f, f->tailScore), FloorReason::TailBase);
                    raiseFloorIfNeeded (floor, reason, 0.62f + 0.26f * structureCue, FloorReason::StructureBase);
                    if (f->spectralFlatness < 0.28f && f->zeroCrossingRate < 0.16f)
                        raiseFloorIfNeeded (floor, reason, 0.84f, FloorReason::LowZcr);
                    if (f->decaySlope < -0.08f)
                        raiseFloorIfNeeded (floor, reason, 0.78f + 0.10f * juce::jlimit (0.0f, 1.0f, -f->decaySlope), FloorReason::Decay);
                    if (isResonanceBin (bin) && f->resonanceBandEnergy > 0.42f)
                        raiseFloorIfNeeded (floor, reason, 0.80f + 0.12f * juce::jlimit (0.0f, 1.0f, f->resonanceBandEnergy), FloorReason::Tonal);
                    // transientDensity only raises the gain floor (conservativeness bias); it does NOT
                    // pause or freeze the noise tracker — noisePsd updates unconditionally every frame.
                    if (f->transientDensity > 0.35f)
                        raiseFloorIfNeeded (floor, reason, 0.70f, FloorReason::Transient);
                    if (isHissBin (bin))
                        raiseFloorIfNeeded (floor, reason, highBandUserFloor(), FloorReason::HighBandUser);
                    break;
                }

                case ModePolicy::HissSafe:
                {
                    const float structureCue = structurePersistenceCue (*f);
                    // Weaker tail protection than TailSafe — real hiss suppression is the goal.
                    raiseFloorIfNeeded (floor, reason, 0.30f + 0.18f * juce::jlimit (0.0f, 1.0f, f->tailScore), FloorReason::TailBase);
                    raiseFloorIfNeeded (floor, reason, 0.34f + 0.14f * structureCue, FloorReason::StructureBase);
                    // Globally structured, low-ZCR spectrum → tonal content at all freqs → protect.
                    // For HfMid/HfAir bins, gate behind sub-band HF evidence: broadband hiss
                    // triggers the global Low-ZCR condition but does not show high per-sub-band
                    // tonalness or persistent structure.  Non-HF bins are unaffected.
                    // Thresholds match the tonal protection block calibrated on 2026-05-17.
                    if (f->spectralFlatness < 0.26f && f->zeroCrossingRate < 0.18f)
                    {
                        bool applyLowZcr = true;
                        if (isHfMidBin (bin))
                        {
                            const float tonalness = 1.0f - f->hfMidFlatness;
                            applyLowZcr = (tonalness > 0.60f) || (structureCue > 0.50f);
                        }
                        else if (isHfAirBin (bin))
                        {
                            const float tonalness = 1.0f - f->hfAirFlatness;
                            applyLowZcr = (tonalness > 0.70f) || (structureCue > 0.50f);
                        }
                        if (applyLowZcr)
                            raiseFloorIfNeeded (floor, reason, 0.68f, FloorReason::LowZcr);
                    }
                    if (f->decaySlope < -0.08f)
                        raiseFloorIfNeeded (floor, reason, 0.58f + 0.08f * juce::jlimit (0.0f, 1.0f, -f->decaySlope), FloorReason::Decay);

                    // ── Per-sub-band HF tonalness protection ──────────────────────────────
                    // Replace the former single coarse condition (isHissBin + wideband hissLevel)
                    // with graduated per-sub-band evidence from hfMidFlatness / hfAirFlatness.
                    //
                    // tonalness = 1 - flatness_proxy.
                    //   Near 1 → sub-band looks tonal (cymbal, shimmer, air) → raise floor.
                    //   Near 0 → sub-band looks flat (broadband hiss) → no extra protection.
                    //
                    // Approximation: these are crest-factor averages over the sub-band, not
                    // per-bin source separation.  A mix of a tonal spike and noise gives an
                    // intermediate value; the protection scales proportionally rather than
                    // triggering a hard threshold.  This is directionally correct but imprecise.
                    //
                    // Thresholds calibrated against Stage 3 telemetry (2026-05-17):
                    //   HS001 (broadband hiss): HfMid_tonalness=0.510, HfAir_tonalness=0.625
                    //   TS003 (musical drone):  HfMid_tonalness=0.673, HfAir_tonalness=0.790
                    //   HfMid threshold 0.60 sits between 0.510 and 0.673 → hiss excluded, drone kept.
                    //   HfAir threshold 0.70 sits between 0.625 and 0.790 → hiss excluded, drone kept.
                    if (isHfMidBin (bin))
                    {
                        raiseFloorIfNeeded (floor, reason, highBandUserFloor(), FloorReason::HighBandUser);
                        const float tonalness = 1.0f - f->hfMidFlatness;
                        if (tonalness > 0.60f)
                            raiseFloorIfNeeded (floor, reason, 0.52f + 0.22f * juce::jlimit (0.0f, 1.0f, tonalness), FloorReason::Tonal);
                    }
                    if (isHfAirBin (bin))
                    {
                        raiseFloorIfNeeded (floor, reason, highBandUserFloor(), FloorReason::HighBandUser);
                        const float tonalness = 1.0f - f->hfAirFlatness;
                        if (tonalness > 0.70f)
                            raiseFloorIfNeeded (floor, reason, 0.48f + 0.22f * juce::jlimit (0.0f, 1.0f, tonalness), FloorReason::Tonal);
                    }

                    if (f->transientDensity > 0.35f)
                        raiseFloorIfNeeded (floor, reason, 0.52f, FloorReason::Transient);
                    break;
                }

                case ModePolicy::Balanced:
                {
                    const float structureCue = structurePersistenceCue (*f);
                    raiseFloorIfNeeded (floor, reason, 0.42f + 0.22f * juce::jlimit (0.0f, 1.0f, f->tailScore), FloorReason::TailBase);
                    raiseFloorIfNeeded (floor, reason, 0.46f + 0.18f * structureCue, FloorReason::StructureBase);
                    if (f->spectralFlatness < 0.28f && f->zeroCrossingRate < 0.16f)
                        raiseFloorIfNeeded (floor, reason, 0.72f, FloorReason::LowZcr);
                    if (f->decaySlope < -0.08f)
                        raiseFloorIfNeeded (floor, reason, 0.68f + 0.08f * juce::jlimit (0.0f, 1.0f, -f->decaySlope), FloorReason::Decay);
                    if (isResonanceBin (bin) && f->resonanceBandEnergy > 0.42f)
                        raiseFloorIfNeeded (floor, reason, 0.72f + 0.10f * juce::jlimit (0.0f, 1.0f, f->resonanceBandEnergy), FloorReason::Tonal);
                    if (isHissBin (bin))
                        raiseFloorIfNeeded (floor, reason, highBandUserFloor(), FloorReason::HighBandUser);
                    if (f->transientDensity > 0.35f)
                        raiseFloorIfNeeded (floor, reason, 0.62f, FloorReason::Transient);
                    break;
                }
            }
        }

        const float thresholdT = thresholdAggression();
        if (thresholdT < 0.0f)
        {
            const float conservativeLift =
                (config.modePolicy == ModePolicy::TailSafe) ? 0.08f
              : (config.modePolicy == ModePolicy::Balanced) ? 0.06f
                                                            : 0.04f;
            raiseFloorIfNeeded (floor, reason, config.minGain + conservativeLift * (-thresholdT), FloorReason::Threshold);
        }

        const float absFloor = (config.modePolicy == ModePolicy::HissSafe) ? 0.18f : 0.35f;
        raiseFloorIfNeeded (floor, reason, absFloor, FloorReason::Absolute);
        return { juce::jlimit (absFloor, 0.96f, floor), reason };
    }

    float signalPresenceProbability (float xi, float gamma, float v,
                                     float localXi,
                                     float globalSnr,
                                     int bin,
                                     const FeatureState* f) const noexcept
    {
        float q = config.absencePrior;
        const float thresholdT = thresholdAggression();
        const float thresholdScale =
            (config.modePolicy == ModePolicy::TailSafe) ? 0.06f
          : (config.modePolicy == ModePolicy::Balanced) ? 0.10f
                                                        : 0.14f;
        q += thresholdScale * thresholdT;

        if (f != nullptr && f->valid)
        {
            switch (config.modePolicy)
            {
                case ModePolicy::TailSafe:
                {
                    const float structureCue = structurePersistenceCue (*f);
                    q -= 0.24f * juce::jlimit (0.0f, 1.0f, f->tailScore);
                    q -= 0.18f * structureCue;
                    q -= (f->spectralFlatness < 0.30f && f->zeroCrossingRate < 0.18f) ? 0.20f : 0.0f;
                    q -= (f->decaySlope < -0.08f) ? 0.10f : 0.0f;
                    q -= 0.08f * juce::jlimit (0.0f, 1.0f, f->transientDensity);
                    q -= 0.08f * juce::jlimit (0.0f, 1.0f, f->resonanceBandEnergy);
                    if (f->spectralFlatness > 0.70f && f->tailScore < 0.20f)
                        q += 0.12f;
                    break;
                }

                case ModePolicy::HissSafe:
                {
                    const float structureCue = structurePersistenceCue (*f);
                    // Weaker tail/tonal protection than TailSafe — actual hiss removal is the goal.
                    q -= 0.12f * juce::jlimit (0.0f, 1.0f, f->tailScore);
                    q -= 0.08f * structureCue;
                    q -= (f->spectralFlatness < 0.28f && f->zeroCrossingRate < 0.18f) ? 0.12f : 0.0f;
                    q -= (f->decaySlope < -0.08f) ? 0.06f : 0.0f;
                    q -= 0.05f * juce::jlimit (0.0f, 1.0f, f->transientDensity);
                    // Detected hiss raises absence prior → more suppression globally.
                    q += 0.22f * juce::jlimit (0.0f, 1.0f, f->hissLevel);

                    // Bin-aware HF refinement: sub-band flatness should affect only
                    // bins in that sub-band. This avoids letting flat air-band hiss
                    // make mid-HF musical brightness or lower resonance bands look
                    // more absent than they are.
                    if (isHfMidBin (bin))
                    {
                        const float tonalness = 1.0f - juce::jlimit (0.0f, 1.0f, f->hfMidFlatness);
                        q -= 0.11f * tonalness;
                        q += 0.05f * juce::jlimit (0.0f, 1.0f, f->hfMidFlatness)
                                  * juce::jlimit (0.0f, 1.0f, f->hissLevel);
                    }
                    else if (isHfAirBin (bin))
                    {
                        const float airFlat = juce::jlimit (0.0f, 1.0f, f->hfAirFlatness);
                        const float airTone = 1.0f - airFlat;
                        q += 0.12f * airFlat * juce::jlimit (0.0f, 1.0f, f->hissLevel);
                        q -= 0.09f * airTone;
                    }

                    if (isHissBin (bin))
                        q += 0.06f * highBandSuppressionIntent()
                                  * juce::jlimit (0.0f, 1.0f, f->hissLevel);

                    // Wideband flat non-tail signal → noise-like → allow more suppression.
                    if (f->spectralFlatness > 0.60f && f->tailScore < 0.15f)
                        q += 0.14f;
                    break;
                }

                case ModePolicy::Balanced:
                {
                    const float structureCue = structurePersistenceCue (*f);
                    q -= 0.20f * juce::jlimit (0.0f, 1.0f, f->tailScore);
                    q -= 0.13f * structureCue;
                    q -= (f->spectralFlatness < 0.30f && f->zeroCrossingRate < 0.18f) ? 0.16f : 0.0f;
                    q -= (f->decaySlope < -0.08f) ? 0.08f : 0.0f;
                    q -= 0.07f * juce::jlimit (0.0f, 1.0f, f->transientDensity);
                    q -= 0.07f * juce::jlimit (0.0f, 1.0f, f->resonanceBandEnergy);
                    if (f->spectralFlatness > 0.70f && f->tailScore < 0.20f)
                        q += 0.10f;
                    break;
                }
            }
        }

        const float localEvidence = softEvidence (localXi, 0.35f, 5.0f);
        const float globalEvidence = softEvidence (globalSnr, 0.20f, 4.0f);
        q -= 0.18f * localEvidence;
        q -= 0.12f * globalEvidence;
        const float qCeil = (config.modePolicy == ModePolicy::HissSafe) ? 0.88f : 0.82f;
        q = juce::jlimit (0.03f, qCeil, q);

        const float binEvidence = 1.0f / (1.0f + (q / (1.0f - q)) * (1.0f + xi) * std::exp (-v));
        return juce::jlimit (0.04f, 1.0f,
            0.58f * binEvidence + 0.27f * localEvidence + 0.15f * globalEvidence);
    }

    void applyReleaseSmoothing (ChannelState& state) noexcept
    {
        const float frameSeconds = (float) hopSize / (float) sampleRate;
        const float releaseSeconds = juce::jlimit (0.02f, 2.0f, config.releaseMs * 0.001f);
        const float closingAlpha = juce::jlimit (0.02f, 1.0f,
            1.0f - std::exp (-frameSeconds / releaseSeconds));

        for (int k = 0; k < numBins; ++k)
        {
            const float prev = state.prevGain[(size_t) k];
            const float target = state.gainBuf[(size_t) k];
            if (target < prev)
                state.gainBuf[(size_t) k] = prev + closingAlpha * (target - prev);
        }
    }

    float localAverageXi (const ChannelState& state, int bin) const noexcept
    {
        // Triangle weighting: centre=1.0, ±1=0.65, ±2=0.30 — emphasises the target bin
        // while still pulling in neighbour context to reduce per-bin SNR noise.
        float wsum = 0.0f, wtotal = 0.0f;
        for (int d = -2; d <= 2; ++d)
        {
            const int k = bin + d;
            if (k < 0 || k >= numBins) continue;
            const float w = 1.0f - 0.35f * std::abs ((float) d);
            const float gamma = power[(size_t) k] / (state.noisePsd[(size_t) k] + 1.0e-14f);
            wsum   += w * juce::jmax (gamma - 1.0f, 0.0f);
            wtotal += w;
        }
        return wtotal > 0.0f ? wsum / wtotal : 0.0f;
    }

    float computeGlobalSnr (const ChannelState& state) const noexcept
    {
        float signal = 0.0f;
        float noise = 0.0f;
        for (int k = 1; k < numBins; ++k)
        {
            signal += power[(size_t) k];
            noise += state.noisePsd[(size_t) k];
        }
        return juce::jmax (signal / (noise + 1.0e-14f) - 1.0f, 0.0f);
    }

    static float softEvidence (float x, float knee, float scale) noexcept
    {
        return juce::jlimit (0.0f, 1.0f, (std::log1p (juce::jmax (0.0f, x)) - knee) / scale);
    }

    static float smoothstep (float edge0, float edge1, float x) noexcept
    {
        if (edge1 <= edge0)
            return x >= edge1 ? 1.0f : 0.0f;

        const float t = juce::jlimit (0.0f, 1.0f, (x - edge0) / (edge1 - edge0));
        return t * t * (3.0f - 2.0f * t);
    }

    static float structurePersistenceCue (const FeatureState& f) noexcept
    {
        // Calibrated against the sanity WAV set: meaningful drone/tail support
        // starts around 0.06, while the previous raw 0.35 threshold was rarely hit.
        return smoothstep (0.04f, 0.16f, f.structurePersistence);
    }

    float thresholdAggression() const noexcept
    {
        const float reference =
            (config.modePolicy == ModePolicy::TailSafe) ? -50.0f
          : (config.modePolicy == ModePolicy::HissSafe)  ? -38.0f
                                                        : -42.0f;

        return juce::jlimit (-1.0f, 1.0f, (config.thresholdDb - reference) / 20.0f);
    }

    float highBandUserFloor() const noexcept
    {
        const float db = juce::jlimit (-24.0f, 0.0f, config.highBandGainDb);
        return juce::Decibels::decibelsToGain (db);
    }

    float highBandSuppressionIntent() const noexcept
    {
        return juce::jlimit (0.0f, 1.0f, 1.0f - highBandUserFloor());
    }

    bool isResonanceBin (int bin) const noexcept
    {
        const float hz = (float) bin * (float) sampleRate / (float) fftSize;
        return hz >= 200.0f && hz <= 4000.0f;
    }

    bool isHissBin (int bin) const noexcept
    {
        const float hz = (float) bin * (float) sampleRate / (float) fftSize;
        return hz >= 4000.0f;
    }

    // Mid-HF: 4–8 kHz (cymbal body, presence, harmonic brightness).
    bool isHfMidBin (int bin) const noexcept
    {
        const float hz = (float) bin * (float) sampleRate / (float) fftSize;
        return hz >= 4000.0f && hz < 8000.0f;
    }

    // Air band: 8 kHz → Nyquist (shimmer, cymbal shimmer, harmonic air).
    bool isHfAirBin (int bin) const noexcept
    {
        const float hz = (float) bin * (float) sampleRate / (float) fftSize;
        return hz >= 8000.0f;
    }

    // CandB: instantaneous HF flatness gate for prevPosteriorSnr cap (Pass 1).
    // HfMid threshold 0.50: HS001 p(tonalness<0.50)≈46%, TS003 p(tonalness<0.50)≈5% (Stage 3 telemetry).
    // HfAir threshold 0.65 (Stage 4): fires when hfAirFlatness > 0.35.
    //   Stage 5 tested 0.62 (flatness>0.38) — collapsed HS001 HfAir tracking; scalar sweep exhausted.
    //   Stage 8: added energy-ratio gate to HfAir case (same gate as CandA). TS003 ratio≈-16 dB <<
    //   -6 dB threshold → CandB HfAir cap fully blocked for TS003. HS001 ratio≈+1.2 dB → unchanged.
    bool isHissSafeCandBFlatBin (int k, const FeatureState* f) const noexcept
    {
        if (config.modePolicy != ModePolicy::HissSafe || f == nullptr || !f->valid)
            return false;
        if (isHfMidBin (k))
            return (1.0f - f->hfMidFlatness) < 0.50f;
        if (isHfAirBin (k))
            return (1.0f - f->hfAirFlatness) < 0.65f && passesCandAHfAirEnergyRatioGate (f);
        return false;
    }

    // Stage 9: instant gate replaced by hysteresis latch (ON<0.65, OFF>=0.67 tonalness).
    bool passesCandAHfAirFlatnessGate (const FeatureState* f, const ChannelState& state) const noexcept
    {
        return f != nullptr && f->valid
            && state.candAHfAirFlatnessLatched
            && state.smoothedHfAirFlatness > 0.35f;
    }

    bool passesCandAHfAirEnergyRatioGate (const FeatureState* f) const noexcept
    {
        return f != nullptr && f->valid
            && f->hfAirToHfMidEnergyDb > kCandAHfAirMinEnergyRatioDb;
    }

    // CandA: structural gate for noise tracker (Stage 7; Stage 9 adds hysteresis).
    // HfMid: instantaneous only (same as CandB — no smoothing added for HfMid).
    // HfAir: hysteresis latch (ON<0.65, OFF>=0.67 tonalness — Stage 9),
    //   sustained gate (smoothedHfAirFlatness > 0.35), and HfAir-vs-HfMid ratio > -6 dB.
    //   Threshold 0.35 chosen because HS001 hiss steady-state hfAirFlatness mean ≈ 0.375,
    //   which keeps smoothed above 0.35 throughout sustained hiss (would deactivate at 0.38).
    //   TS003 silence pre-warm: both sources pre-warm smoothed to ~1.0 — see REPORT_NOTES.
    //   Ratio threshold is deliberately loose: HS001 post-2s density ratio mean ≈ +1.2 dB
    //   while TS003 p90 ≈ -13 dB. Density normalisation avoids bias from the wider air band.
    bool isHissSafeCandATrackerBin (int k, const FeatureState* f,
                                    const ChannelState& state) const noexcept
    {
        if (config.modePolicy != ModePolicy::HissSafe || f == nullptr || !f->valid)
            return false;
        if (isHfMidBin (k))
            return (1.0f - f->hfMidFlatness) < 0.50f;
        if (isHfAirBin (k))
            return passesCandAHfAirFlatnessGate (f, state)
                   && passesCandAHfAirEnergyRatioGate (f);
        return false;
    }

    void seedNoiseProfile (const float* profile, int profileBins)
    {
        const int bins = juce::jmin (numBins, profileBins);
        for (int k = 0; k < bins; ++k)
        {
            const float p = juce::jmax (profile[k] * profile[k], 1.0e-14f);
            for (auto& state : states)
            {
                state.smoothPsd[(size_t) k] = p;
                state.neighbourPsd[(size_t) k] = p;
                state.noisePsd[(size_t) k] = p;
                state.seedPsd[(size_t) k] = p;
                state.minPsd[(size_t) k] = p;
                for (int w = 0; w < kMinHistoryWindows; ++w)
                    state.minHistory[(size_t) w * (size_t) numBins + (size_t) k] = p;
                state.framesSinceSeed = 0;
            }
        }
        seededFromProfile = true;
    }

    static int nextPowerOfTwo (int v) noexcept
    {
        int p = 1;
        while (p < v) p <<= 1;
        return p;
    }

    static int orderForSize (int size) noexcept
    {
        int order = 0;
        while ((1 << order) < size) ++order;
        return order;
    }

    static float expintApprox (float x) noexcept
    {
        x = juce::jmax (x, 1.0e-5f);
        if (x <= 1.0f)
        {
            float term = x;
            float sum = 0.0f;
            for (int k = 1; k <= 8; ++k)
            {
                const float signedTerm = ((k & 1) ? 1.0f : -1.0f) * term / ((float) k * (float) k);
                sum += signedTerm;
                term *= x;
            }
            return -0.5772156649f - std::log (x) + sum;
        }

        const float inv = 1.0f / x;
        const float poly = 1.0f - inv + 2.0f * inv * inv - 6.0f * inv * inv * inv;
        return std::exp (-x) * inv * juce::jmax (0.0f, poly);
    }
};
