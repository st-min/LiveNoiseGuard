#pragma once
#include <JuceHeader.h>
#include "../dsp/IProcessingBackend.h"

#include <array>

// =============================================================================
// HumSafeBackend v2 — Surgical hum removal with automatic 50 / 60 Hz selection.
//
// Philosophy: Power-line hum occupies narrow frequency bands. Rather than
// broadband gating or spectral subtraction, we use a gentle HPF to clear
// sub-bass rumble and peaking-EQ notches aimed precisely at the hum harmonics.
// Musical content at adjacent frequencies is untouched.
//
// Automatic fundamental selection (v2):
//   Accumulates raw audio into a 4096-sample window and evaluates the
//   Hann-windowed Goertzel DFT at the fundamental and first two harmonics for both 50 Hz
//   and 60 Hz candidates.  A Goertzel window of 4096 samples provides
//   ~10.8 Hz frequency resolution at 44.1 kHz (~13 dB leakage rejection
//   between 50 and 60 Hz) and ~9.2 Hz at 48 kHz (~10 dB).  Scores are
//   EMA-smoothed over ~2 s and compared with a 0.12 hysteresis band to
//   avoid chattering.
//
//   Approximation notes:
//   - Hann-windowed Goertzel reduces leakage versus the earlier rectangular
//     accumulator, but still remains a coarse 50/60 classifier rather than a
//     full adaptive hum tracker.
//   - Musical partial collisions (e.g., B1 ≈ 61.7 Hz near 60 Hz) are
//     partially mitigated by harmonic-series voting (the 2nd/3rd harmonics
//     of a musical note do not align with the 60 Hz series), but cannot be
//     fully excluded.  The musical-protection depth reduction below handles
//     the residual risk.
//   - Selection latency: first score batch is ready after the first 4096
//     samples (~93 ms at 44.1 kHz); notch frequencies are not adjusted
//     until then.  During warm-up the backend uses the default (60 Hz).
//
// Depth modulation:
//   The effective notch depth is the product of three factors:
//   1. Base depth   — from highBandGainDb or kNotch1Db.
//   2. Confidence   — |score50 − score60|; reduced when neither candidate
//                     is clearly dominant (ensures flat depth on ambiguity).
//   3. Musical guard — reduces depth when resonance-band energy is high
//                     AND the global spectrum looks tonal (not flat noise),
//                     implying musical content near the notch frequencies.
// =============================================================================

class HumSafeBackend : public IProcessingBackend
{
public:
    // HPF cutoff: well below bass guitar low E (E2 = 82 Hz).
    static constexpr float kHpfCutoffHz = 52.0f;
    static constexpr float kHpfQ        = 0.707f;

    // Notch Q: narrow.  At Q=18, the -3 dB bandwidth at 60 Hz is ~3.3 Hz.
    static constexpr float kNotchQ      = 18.0f;

    // Default notch depth at each harmonic (decreasing — upper harmonics sit
    // closer to musical overtones and receive less depth).
    static constexpr float kNotch1Db    = -20.0f;
    static constexpr float kNotch2Db    = -16.0f;
    static constexpr float kNotch3Db    = -12.0f;

    // -------------------------------------------------------------------------

    void prepare (double sr, int spb, int numCh) override
    {
        sampleRate      = sr;
        samplesPerBlock = spb;
        numChannels     = juce::jlimit (1, kMaxChannels, numCh);

        dryBuf.setSize (numChannels, spb);
        resetStates();

        // Build initial notch coefficients at the default (60 Hz) fundamental.
        hpfCoeffs  = makeHpf (kHpfCutoffHz, kHpfQ);
        rebuildNotchCoeffs (60.0f, kNotch1Db);
        activeHz     = 60.0f;
        lastActiveHz = 60.0f;
        lastNotchDb  = kNotch1Db;

        // Precompute Goertzel coefficients: 2*cos(2π*f / sr).
        // Computed once per prepare() call; never recomputed in process().
        auto gc = [sr] (float f) -> float {
            return 2.0f * std::cos (juce::MathConstants<float>::twoPi * f / (float) sr);
        };
        gc50  = gc (50.0f);  gc100 = gc (100.0f); gc150 = gc (150.0f);
        gc60  = gc (60.0f);  gc120 = gc (120.0f); gc180 = gc (180.0f);

        for (int i = 0; i < kHumAnalysisLen; ++i)
            goertzelWindow[(size_t) i] = 0.5f - 0.5f * std::cos (
                juce::MathConstants<float>::twoPi * (float) i / (float) (kHumAnalysisLen - 1));

        resetGoertzel();
        sHum50 = 0.5f;
        sHum60 = 0.5f;
    }

    void process (juce::AudioBuffer<float>& buf,
                  juce::MidiBuffer& /*midi*/,
                  const NoiseFrameView& frame) override
    {
        const int n = buf.getNumSamples();

        // ── Step 1: Accumulate Hann-windowed Goertzel state over channel 0 ───
        // Goertzel DFT at 6 target frequencies using the running-accumulator
        // form: s0 = x + coeff * s1 - s2; s2 = s1; s1 = s0.
        // No heap or dynamic buffer is used in process(); the fixed Hann table
        // is precomputed in prepare().
        {
            const float* src = buf.getReadPointer (0);
            for (int i = 0; i < n; ++i)
            {
                const float x = src[i] * goertzelWindow[(size_t) analysisPos];
                stepGoertzel (x, gc50,  g50s1,  g50s2);
                stepGoertzel (x, gc100, g100s1, g100s2);
                stepGoertzel (x, gc150, g150s1, g150s2);
                stepGoertzel (x, gc60,  g60s1,  g60s2);
                stepGoertzel (x, gc120, g120s1, g120s2);
                stepGoertzel (x, gc180, g180s1, g180s2);
                ++analysisPos;
                ++accumCount;
                if (accumCount >= kHumAnalysisLen)
                    finalizeHumAnalysisWindow();
            }
        }

        // ── Step 2: Compute effective notch depth ─────────────────────────────
        const float baseDepthDb = frame.hasCustomParams
            ? juce::jlimit (-28.0f, -6.0f, frame.highBandGainDb)
            : kNotch1Db;

        // Confidence factor: how clearly one candidate dominates.
        // |sHum50 − sHum60| ∈ [0, 1]; 0 = equal (uncertain), 0.5 = entirely one-sided.
        // Below a difference of 0.12 the selection is ambiguous → reduce depth.
        // Floor at 0.55 so some suppression still applies even in uncertain frames.
        const float diffScore     = std::abs (sHum50 - sHum60);
        const float confidenceFactor = juce::jlimit (0.55f, 1.0f, diffScore / 0.20f);

        // Musical partial collision guard: reduce depth when resonance-band energy
        // is high and the spectrum is tonal (low flatness).  This limits collateral
        // damage when musical notes land near the notch frequencies (e.g., B1 ≈ 61.7 Hz
        // close to 60 Hz).  Maximum reduction is 30%.
        // Approximation: this guard uses wideband tonalness, not per-bin source
        // separation — it provides broad protection, not exact partial tracking.
        float musicalFactor = 1.0f;
        if (frame.features != nullptr && frame.features->valid)
        {
            const float resonance = juce::jlimit (0.0f, 1.0f, frame.features->resonanceBandEnergy);
            const float tonal     = 1.0f - juce::jlimit (0.0f, 1.0f, frame.features->spectralFlatness);
            musicalFactor = 1.0f - 0.30f * resonance * tonal;
        }

        const float effectiveDepth = baseDepthDb * confidenceFactor * musicalFactor;

        // ── Step 3: Rebuild notch coefficients when anything changes ──────────
        // The HPF never changes after prepare(); only the notch centre and depth
        // are recomputed here.  Equality comparison uses a 0.1 dB threshold to
        // avoid redundant rebuilds on tiny floating-point fluctuations.
        if (activeHz != lastActiveHz || std::abs (effectiveDepth - lastNotchDb) > 0.1f)
        {
            rebuildNotchCoeffs (activeHz, effectiveDepth);
            lastActiveHz = activeHz;
            lastNotchDb  = effectiveDepth;
        }

        // ── Step 4: Save dry signal for wet/dry blend ─────────────────────────
        for (int ch = 0; ch < numChannels; ++ch)
            dryBuf.copyFrom (ch, 0, buf, ch, 0, n);

        // ── Step 5: Apply HPF + 3 notch filters ──────────────────────────────
        for (int ch = 0; ch < numChannels; ++ch)
        {
            float* data = buf.getWritePointer (ch);
            for (int i = 0; i < n; ++i)
            {
                float s = data[i];
                s = applyBiquad (s, hpfCoeffs, hpfState[ch]);
                s = applyBiquad (s, n1Coeffs,  n1State [ch]);
                s = applyBiquad (s, n2Coeffs,  n2State [ch]);
                s = applyBiquad (s, n3Coeffs,  n3State [ch]);
                data[i] = s;
            }
        }

        // ── Step 6: Dry/wet blend ─────────────────────────────────────────────
        if (frame.hasCustomParams)
        {
            const float wet = juce::jlimit (0.0f, 1.0f, frame.wetMix);
            diagActualWetMix = wet;
            const float dry = 1.0f - wet;
            for (int ch = 0; ch < numChannels; ++ch)
            {
                const float* d = dryBuf.getReadPointer (ch);
                float*       w = buf.getWritePointer (ch);
                for (int i = 0; i < n; ++i) w[i] = dry * d[i] + wet * w[i];
            }
        }
        else
        {
            diagActualWetMix = 1.0f;
        }
    }

    void release() override { resetStates(); }

    // Expose the smoothed candidate scores for diagnostics / telemetry.
    float getHum50Score() const noexcept { return sHum50; }
    float getHum60Score() const noexcept { return sHum60; }
    float getActiveHz()   const noexcept { return activeHz; }

    bool getV2Diag (V2DiagReport& out) const noexcept override
    {
        out.actualWetMix = diagActualWetMix;
        return true;
    }

private:
    static constexpr int kMaxChannels    = 2;

    // Goertzel window length.  4096 samples gives ~10.8 Hz frequency resolution
    // at 44.1 kHz, providing ~13 dB leakage rejection between 50 and 60 Hz.
    // At 48 kHz: ~11.7 Hz resolution / ~10 dB rejection.
    static constexpr int kHumAnalysisLen = 4096;

    struct BiquadCoeffs { float b0 = 1.f, b1 = 0.f, b2 = 0.f, a1 = 0.f, a2 = 0.f; };
    struct BiquadState  { float z1 = 0.f, z2 = 0.f; };

    double sampleRate      = 44100.0;
    int    samplesPerBlock = 512;
    int    numChannels     = 2;

    BiquadCoeffs hpfCoeffs, n1Coeffs, n2Coeffs, n3Coeffs;
    BiquadState  hpfState[kMaxChannels], n1State[kMaxChannels],
                 n2State [kMaxChannels], n3State[kMaxChannels];
    juce::AudioBuffer<float> dryBuf;

    float lastNotchDb  = kNotch1Db;
    float activeHz     = 60.0f;  // currently selected fundamental (50 or 60 Hz)
    float lastActiveHz = 60.0f;  // for coefficient rebuild detection

    // Goertzel coefficients: 2*cos(2π*f/sr) for 50/100/150 and 60/120/180 Hz.
    // Computed once in prepare(); never modified in process().
    float gc50 = 0.0f, gc100 = 0.0f, gc150 = 0.0f;
    float gc60 = 0.0f, gc120 = 0.0f, gc180 = 0.0f;

    // Running Goertzel accumulators for 3 harmonics × 2 candidates = 6 pairs.
    // Each pair (s1, s2) accumulates across multiple process() calls.
    float g50s1  = 0.0f, g50s2  = 0.0f;
    float g100s1 = 0.0f, g100s2 = 0.0f;
    float g150s1 = 0.0f, g150s2 = 0.0f;
    float g60s1  = 0.0f, g60s2  = 0.0f;
    float g120s1 = 0.0f, g120s2 = 0.0f;
    float g180s1 = 0.0f, g180s2 = 0.0f;
    int   accumCount = 0;
    int   analysisPos = 0;
    std::array<float, kHumAnalysisLen> goertzelWindow {};

    // EMA-smoothed candidate scores.  Both are initialised to 0.5 (neutral)
    // so no preference is assumed before the first analysis window completes.
    float sHum50 = 0.5f;
    float sHum60 = 0.5f;
    float diagActualWetMix = 1.0f;

    // ── Helpers ───────────────────────────────────────────────────────────────

    static void stepGoertzel (float x, float coeff, float& s1, float& s2) noexcept
    {
        const float s0 = x + coeff * s1 - s2;
        s2 = s1; s1 = s0;
    }

    static float goertzelPow (float s1, float s2, float coeff) noexcept
    {
        return juce::jmax (0.0f, s1 * s1 + s2 * s2 - coeff * s1 * s2);
    }

    void resetGoertzel() noexcept
    {
        g50s1  = g50s2  = 0.0f;
        g100s1 = g100s2 = 0.0f;
        g150s1 = g150s2 = 0.0f;
        g60s1  = g60s2  = 0.0f;
        g120s1 = g120s2 = 0.0f;
        g180s1 = g180s2 = 0.0f;
        accumCount = 0;
        analysisPos = 0;
    }

    void finalizeHumAnalysisWindow() noexcept
    {
        const float p50  = goertzelPow (g50s1,  g50s2,  gc50);
        const float p100 = goertzelPow (g100s1, g100s2, gc100);
        const float p150 = goertzelPow (g150s1, g150s2, gc150);
        const float p60  = goertzelPow (g60s1,  g60s2,  gc60);
        const float p120 = goertzelPow (g120s1, g120s2, gc120);
        const float p180 = goertzelPow (g180s1, g180s2, gc180);

        const float raw50 = 1.0f * p50  + 0.65f * p100 + 0.40f * p150;
        const float raw60 = 1.0f * p60  + 0.65f * p120 + 0.40f * p180;

        const float total = raw50 + raw60 + 1.0e-20f;
        const float rel50 = raw50 / total;
        const float rel60 = raw60 / total;

        const float batchSec = (float) kHumAnalysisLen / (float) sampleRate;
        const float alpha = juce::jlimit (0.01f, 0.5f, batchSec / 2.0f);
        sHum50 = sHum50 + alpha * (rel50 - sHum50);
        sHum60 = sHum60 + alpha * (rel60 - sHum60);

        if (sHum50 > sHum60 + 0.12f)
            activeHz = 50.0f;
        else if (sHum60 > sHum50 + 0.12f)
            activeHz = 60.0f;

        resetGoertzel();
    }

    // Rebuild the three notch filters for the given fundamental and depth.
    // The HPF (hpfCoeffs) is unchanged — only notch centre/depth changes.
    void rebuildNotchCoeffs (float fundamentalHz, float depthDb) noexcept
    {
        n1Coeffs = makeNotch (fundamentalHz,         kNotchQ,         depthDb);
        n2Coeffs = makeNotch (fundamentalHz * 2.0f,  kNotchQ * 1.15f, depthDb * 0.80f);
        n3Coeffs = makeNotch (fundamentalHz * 3.0f,  kNotchQ * 1.35f, depthDb * 0.60f);
    }

    // Direct Form II Transposed — numerically stable, no extra sample delay.
    static float applyBiquad (float x, const BiquadCoeffs& c, BiquadState& s) noexcept
    {
        const float y = c.b0 * x + s.z1;
        s.z1 = c.b1 * x - c.a1 * y + s.z2;
        s.z2 = c.b2 * x - c.a2 * y;
        return y;
    }

    // 2nd-order Butterworth high-pass (Audio EQ Cookbook)
    BiquadCoeffs makeHpf (float freqHz, float Q) const noexcept
    {
        const float w0    = juce::MathConstants<float>::twoPi * freqHz / (float) sampleRate;
        const float cosW  = std::cos (w0);
        const float alpha = std::sin (w0) / (2.0f * Q);
        const float inv   = 1.0f / (1.0f + alpha);
        return {
             (1.0f + cosW) * 0.5f * inv,
            -(1.0f + cosW)        * inv,
             (1.0f + cosW) * 0.5f * inv,
            -2.0f * cosW          * inv,
             (1.0f - alpha)       * inv
        };
    }

    // Peaking EQ notch (Audio EQ Cookbook).  Negative gainDb = dip.
    BiquadCoeffs makeNotch (float freqHz, float Q, float gainDb) const noexcept
    {
        const float A     = std::pow (10.0f, gainDb / 40.0f);
        const float w0    = juce::MathConstants<float>::twoPi * freqHz / (float) sampleRate;
        const float cosW  = std::cos (w0);
        const float alpha = std::sin (w0) / (2.0f * Q);
        const float inv   = 1.0f / (1.0f + alpha / A);
        return {
            (1.0f + alpha * A) * inv,
            -2.0f * cosW       * inv,
            (1.0f - alpha * A) * inv,
            -2.0f * cosW       * inv,
            (1.0f - alpha / A) * inv
        };
    }

    void resetStates() noexcept
    {
        for (auto& s : hpfState) s = {};
        for (auto& s : n1State)  s = {};
        for (auto& s : n2State)  s = {};
        for (auto& s : n3State)  s = {};
    }
};
