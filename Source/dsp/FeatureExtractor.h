#pragma once

#include <JuceHeader.h>
#include "FeatureState.h"

#include <array>
#include <cmath>
#include <algorithm>

/// Real-time-safe, block-level feature extractor.
///
/// Called once per FFT frame from the audio thread (inside pushFftAndCompute).
/// All internal buffers are pre-allocated in prepare(); update() makes zero
/// heap allocations and runs in O(numBins + numTimeSamples) time.
///
/// Design intent:
///   Features are EMA-smoothed to suppress frame-to-frame noise while still
///   tracking environmental changes on a ~0.25–1.5 s time horizon.
///   Band boundaries and EMA time constants are computed from sampleRate so
///   the extractor is portable across sample rates and FFT sizes.
///
///   The five tail-analysis features (spectralFlatness, flatnessDelta,
///   zeroCrossingRate, decaySlope, tailScore) are designed specifically to
///   distinguish structured low-level content (drones, reverb tails, ambient
///   wash) from broadband noise at a similar energy level.
class FeatureExtractor
{
public:
    /// Number of FFT frames retained for transient-density counting.
    /// At 44100 / 1024 ≈ 43 frames/sec, 32 frames ≈ 0.74 s — long enough to
    /// catch intermittent transients while staying responsive to mode changes.
    static constexpr int kTransientHistory = 32;

    // ─────────────────────────────────────────────────────────────────────────
    /// Call once from prepareToPlay() before the first update().
    // ─────────────────────────────────────────────────────────────────────────
    void prepare (double sampleRate, int fftSize) noexcept
    {
        sr    = sampleRate;
        fftSz = fftSize;

        const float binHz = static_cast<float> (sr / fftSz);
        const int   nyq   = fftSz / 2;

        // ── Hum ratio ─────────────────────────────────────────────────────────
        // Hum band (50–200 Hz) captures the fundamental and first two harmonics
        // of both 50 Hz and 60 Hz mains, which is where hum contamination lives.
        // The reference band is wider (30–1200 Hz) so the ratio measures relative
        // contamination, not raw bass loudness.
        humLo    = hzToBin (50.0f,   binHz);
        humHi    = hzToBin (200.0f,  binHz);
        humRefLo = hzToBin (30.0f,   binHz);
        humRefHi = hzToBin (1200.0f, binHz);

        // ── Hiss level ────────────────────────────────────────────────────────
        // Hiss band starts at 6 kHz where broadband noise dominates in most
        // real-world noise environments (tape hiss, room hiss, preamp noise).
        // The mid reference (500 Hz–4 kHz) is the primary signal energy band,
        // so normalising against it makes hissLevel relative to signal content.
        hissLo    = hzToBin (6000.0f, binHz);
        hissMidLo = hzToBin (500.0f,  binHz);
        hissMidHi = hzToBin (4000.0f, binHz);
        hissAltRefLo = hzToBin (2000.0f, binHz);
        hissAltRefHi = hzToBin (6000.0f, binHz);

        // ── Resonance-band energy ──────────────────────────────────────────────
        // 200 Hz–4 kHz covers guitar/string fundamentals, vocal formants, room
        // modes, and melodic harmonics — the bands most at risk from over-gating.
        resLo = hzToBin (200.0f,  binHz);
        resHi = hzToBin (4000.0f, binHz);

        // ── Wideband reference ────────────────────────────────────────────────
        // 80 Hz → Nyquist excludes sub-bass rumble but captures all musically
        // relevant energy. Used for tail tracking, flatness, and normalisation.
        wideLo = hzToBin (80.0f, binHz);
        wideHi = nyq;

        // ── HF sub-band boundaries (HissSafe per-sub-band tonalness) ─────────────
        // Mid-HF: 4–8 kHz covers presence, cymbal body, and bright harmonics.
        // Air band: 8 kHz → Nyquist covers shimmer, cymbal shimmer, and HF air.
        // Upper boundary for the air band is nyq (== wideHi), set below in clamp.
        hfMidLo = hzToBin (4000.0f, binHz);
        hfMidHi = hzToBin (8000.0f, binHz);
        hfAirLo = hzToBin (8000.0f, binHz);

        // Clamp all bin indices to [0, nyq-1] for safety across sample rates.
        auto clamp = [nyq] (int& v) { v = juce::jlimit (0, nyq - 1, v); };
        clamp (humLo);    clamp (humHi);
        clamp (humRefLo); clamp (humRefHi);
        clamp (hissLo);   clamp (hissMidLo); clamp (hissMidHi);
        clamp (hissAltRefLo); clamp (hissAltRefHi);
        clamp (resLo);    clamp (resHi);
        clamp (wideLo);
        clamp (hfMidLo);  clamp (hfMidHi);   clamp (hfAirLo);

        // ── EMA coefficients ──────────────────────────────────────────────────
        // α = 1 - exp(-1 / (fps × τ))  →  τ is the -63% settling time.
        const float fps = static_cast<float> (sr / fftSz);

        // Hum and hiss track environmental noise character; 0.25 s is fast
        // enough to catch a hum source turning on, slow enough to ignore
        // brief spectral fluctuations.
        alphaFast     = 1.0f - std::exp (-1.0f / (fps * 0.25f));

        // Resonance energy, hiss flatness delta, ZCR, and decay slope outputs
        // change gradually; 0.50 s gives a stable but responsive estimate.
        alphaMedium   = 1.0f - std::exp (-1.0f / (fps * 0.50f));

        // Tail and transient density need longer windows to be stable —
        // a single loud transient shouldn't dominate the density estimate.
        alphaSlow     = 1.0f - std::exp (-1.0f / (fps * 1.00f));

        // Slow flatness output and log-energy slow tracker: τ~1.5 s gives a
        // stable baseline for delta computation and decay slope estimation.
        alphaVerySlow = 1.0f - std::exp (-1.0f / (fps * 1.50f));

        // Peak decay for tail energy ratio: τ ≈ 3 s so the peak slowly tracks
        // the recent loudest level without resetting on every quiet passage.
        peakDecayPerFrame = std::exp (-1.0f / (fps * 3.0f));

        // ── Reset all state ───────────────────────────────────────────────────
        sHumRatio             = 0.0f;
        sHissLevel            = 0.0f;
        sHissLevelAlt         = 0.0f;
        sTransientDensity     = 0.0f;
        sTailEnergyRatio      = 0.0f;
        sResonanceBandEnergy  = 0.0f;
        prevWideEnergy        = 0.0f;
        peakEnergyDecaying    = 1.0e-10f;
        fluxHistory.fill (0.0f);
        fluxHead   = 0;
        fluxFilled = 0;

        // Tail-analysis state: initialise flatness to neutral (0.5) so neither
        // extreme is assumed before the first frame. Log-energy initialised to
        // "silence" so the dual-EMA slope starts from a meaningful baseline.
        sFlatnessFast     = 0.5f;
        sFlatnessOutput   = 0.5f;
        sFlatnessDelta    = 0.0f;
        sZeroCrossingRate = 0.0f;
        const float logSilence = std::log (1.0e-12f);
        sLogEnergyFast    = logSilence;
        sLogEnergySlow    = logSilence;
        sDecaySlope       = 0.0f;
        sTailScore        = 0.0f;
        sStructurePersistence = 0.0f;

        // HF sub-band tonalness: initialise to 0.5 (neutral — neither hiss nor tonal)
        // so HissSafe does not over-protect or over-suppress before the first frame.
        sHfMidFlatness = 0.5f;
        sHfAirFlatness = 0.5f;
        rawHfAirToHfMidEnergyDb = 0.0f;

        features = {};
    }

    // ─────────────────────────────────────────────────────────────────────────
    /// Process one FFT magnitude frame plus the corresponding raw audio block.
    ///
    /// @param magLin        Linear magnitudes (not dB), normalised by FFT size.
    ///                      Length must equal fftSize / 2 (= numBins).
    /// @param numBins       fftSize / 2.
    /// @param timeDomain    Raw (unwindowed) audio samples for the current FFT
    ///                      frame. Used for zero crossing rate. Must point to
    ///                      numTimeSamples valid samples; may be null only if
    ///                      ZCR is not required (ZCR will return 0 in that case).
    /// @param numTimeSamples Length of timeDomain (should equal fftSize).
    ///
    /// No heap allocation; runs in O(numBins + numTimeSamples).
    // ─────────────────────────────────────────────────────────────────────────
    void update (const float* magLin, int numBins,
                 const float* timeDomain, int numTimeSamples) noexcept
    {
        if (numBins < 2) return;

        // ── Feature 1: Hum Ratio ───────────────────────────────────────────────
        // Ratio of hum-band power to wider low-mid band power.
        // Using power (mag²) gives better sensitivity to low-level hum than RMS.
        // A ratio >> 1 is physically impossible in a clean signal because the hum
        // band is a subset of the reference band; the useful discriminative range
        // is roughly [0.05, 0.50].
        const float humEnergy = bandPower (magLin, humLo, humHi);
        const float refEnergy = bandPower (magLin, humRefLo, humRefHi);
        const float rawHum    = humEnergy / (refEnergy + 1.0e-12f);

        // ── Feature 2: Hiss Level ──────────────────────────────────────────────
        // Two-factor measure: (1) energy ratio (high-freq vs. mid-range), and
        // (2) spectral flatness of the high-freq band.
        //
        // Flatness proxy = 1 / crest_factor ∈ (0, 1].
        //   crest = peak_mag / rms_mag in the hiss band.
        //   Flat noise → crest ≈ 1 → flatness ≈ 1.
        //   Tonal content (cymbals, harmonics) → crest >> 1 → flatness → 0.
        //
        // Multiplying by flatness suppresses contribution from tonal HF content,
        // which should NOT trigger HissSafe routing.
        const float hissEnergy = bandPower (magLin, hissLo,    numBins);
        const float midEnergy  = bandPower (magLin, hissMidLo, hissMidHi);
        const float hiCrest    = spectralCrest (magLin, hissLo, numBins);
        const float hissFlatness = 1.0f / juce::jmax (hiCrest, 1.0f);
        const float rawHiss    = (hissEnergy / (midEnergy + 1.0e-12f)) * hissFlatness;
        // Diagnostic-only alternative: compare 6 kHz+ against the upper-mid
        // reference instead of the full guitar body band. This tests mixed
        // hiss+harmonics cases where the 500 Hz–4 kHz denominator can mask
        // audible hiss. Not used by recommendation or DSP policy.
        const float upperMidEnergy = bandPower (magLin, hissAltRefLo, hissAltRefHi);
        const float rawHissAlt = (hissEnergy / (upperMidEnergy + 1.0e-12f)) * hissFlatness;

        // ── Feature: HF sub-band flatness proxies ─────────────────────────────────
        // Per-sub-band 1/crest_factor in the mid-HF (4–8 kHz) and air (8 kHz+) bands.
        // Uses the same spectralCrest() helper already used for hissLevel above.
        //
        // Approximation note: crest-factor is a sub-band average — it cannot isolate a
        // single tonal spike from surrounding noise at the bin level.  A mix of a strong
        // harmonic and noise will produce an intermediate flatness value.  These features
        // provide directionally correct soft evidence for HissSafe policy decisions; they
        // should not be interpreted as a binary tonal/noisy classification.
        {
            const float midCrest = spectralCrest (magLin, hfMidLo, juce::jmin (hfMidHi, numBins));
            const float airCrest = spectralCrest (magLin, hfAirLo, numBins);
            const float rawMidFlat = 1.0f / juce::jmax (midCrest, 1.0f);
            const float rawAirFlat = 1.0f / juce::jmax (airCrest, 1.0f);
            sHfMidFlatness = ema (sHfMidFlatness, rawMidFlat, alphaMedium);
            sHfAirFlatness = ema (sHfAirFlatness, rawAirFlat, alphaMedium);

            const float midDensity = bandMeanPower (magLin, hfMidLo, juce::jmin (hfMidHi, numBins));
            const float airDensity = bandMeanPower (magLin, hfAirLo, numBins);
            rawHfAirToHfMidEnergyDb = 10.0f * std::log10 ((airDensity + 1.0e-20f)
                                                        / (midDensity + 1.0e-20f));
        }

        // ── Wideband energy (80 Hz → Nyquist) — shared by features 3, 4, 5 ──
        const float wideEnergy = bandPower (magLin, wideLo, wideHi);

        // ── Feature 3: Transient Density ──────────────────────────────────────
        // Onset detection via positive relative energy flux between consecutive
        // frames. A relative measure (ΔE/E_prev) is preferred over absolute
        // because it fires consistently regardless of source loudness level.
        //
        // Threshold at 40% relative increase → onset flag = 1, else 0.
        // The density estimate is the mean of the flag ring buffer, yielding
        // a value in [0, 1] that decays gracefully as transients become less frequent.
        const float relFlux = (prevWideEnergy > 1.0e-10f)
            ? juce::jmax (0.0f, (wideEnergy - prevWideEnergy) / (prevWideEnergy + 1.0e-10f))
            : 0.0f;
        prevWideEnergy = wideEnergy;

        const float onsetFlag = (relFlux > 0.40f) ? 1.0f : 0.0f;
        fluxHistory[fluxHead] = onsetFlag;
        fluxHead              = (fluxHead + 1) % kTransientHistory;
        fluxFilled            = juce::jmin (fluxFilled + 1, kTransientHistory);

        float onsetSum = 0.0f;
        for (int i = 0; i < fluxFilled; ++i)
            onsetSum += fluxHistory[i];
        const float rawTransient = onsetSum / static_cast<float> (fluxFilled);

        // ── Feature 4: Tail Energy Ratio ──────────────────────────────────────
        // Slow-decaying peak tracker retains the recent loudest level (τ ≈ 3 s).
        // The ratio current / peak drops to the "tail zone" [0.02, 0.30] when
        // a sound has decayed but not yet gone silent — exactly the region where
        // premature gating destroys reverb tails and natural room decay.
        peakEnergyDecaying = juce::jmax (wideEnergy,
                                         peakEnergyDecaying * peakDecayPerFrame);
        const float rawTail = wideEnergy / (peakEnergyDecaying + 1.0e-12f);

        // ── Feature 5: Resonance-Band Energy ──────────────────────────────────
        // Fraction of wideband energy that lives in the 200–4000 Hz resonance zone.
        // A high ratio means most of the signal is in musically critical bands where
        // over-gating would remove sustain, room modes, and harmonic content.
        const float resEnergy = bandPower (magLin, resLo, resHi);
        const float rawRes    = resEnergy / (wideEnergy + 1.0e-12f);

        // ── Feature 6: Spectral Flatness (wideband Wiener entropy) ────────────
        // Wiener entropy = geometric_mean(power) / arithmetic_mean(power) ∈ [0, 1].
        // Near 1.0 → spectrally flat; noise-like content with no clear harmonic structure.
        // Near 0.0 → strongly tonal; energy concentrated in a few spectral peaks.
        //
        // This is computed over the full wideband (80 Hz → Nyquist) to capture the
        // global structural character of the signal, not just the HF noise floor.
        // Contrast with hissLevel, which uses a band-specific crest proxy for 6 kHz+.
        //
        // Discrimination value: shoegaze drones and reverb tails have low flatness
        // (energy is concentrated in harmonics / room modes), while broadband noise
        // has flatness near 1.0 regardless of its energy level.
        {
            float logSum = 0.0f;
            float powSum = 0.0f;
            const int wCount = wideHi - wideLo;

            for (int k = wideLo; k < wideHi; ++k)
            {
                // Floor power at 1e-20 to avoid log(0); typical silence ≈ 1e-12.
                const float p = juce::jmax (magLin[k] * magLin[k], 1.0e-20f);
                logSum += std::log (p);
                powSum += p;
            }

            const float geomMean  = std::exp (logSum / static_cast<float> (wCount));
            const float arithMean = powSum  / static_cast<float> (wCount) + 1.0e-20f;
            const float rawFlatness = geomMean / arithMean;  // provably in [0, 1]

            // Two EMA time scales: fast tracks transient changes; slow is the stable output.
            // The difference (fast – slow) is the flatness delta (trend).
            sFlatnessFast   = ema (sFlatnessFast,   rawFlatness, alphaFast);
            sFlatnessOutput = ema (sFlatnessOutput, rawFlatness, alphaVerySlow);
        }

        // ── Feature 7: Flatness Delta ─────────────────────────────────────────
        // Normalized difference between the fast and slow flatness EMAs.
        // Positive → spectrum trending more flat (toward noise character) over ~1.5 s.
        // Negative → spectrum trending more structured (toward tonal/harmonic character).
        // A sustained negative delta is a meaningful signal that content is consolidating
        // into spectral peaks — consistent with a drone sustaining or a tail decaying
        // into its tonal components — rather than simply decaying into noise.
        //
        // Normalization: the natural range of (fast – slow) is approximately ±0.30,
        // so dividing by 0.30 maps this to ±1.0. Values outside that range are clamped.
        {
            const float rawDelta = (sFlatnessFast - sFlatnessOutput) / 0.30f;
            sFlatnessDelta = ema (sFlatnessDelta, rawDelta, alphaMedium);
        }

        // ── Feature 8: Zero Crossing Rate ─────────────────────────────────────
        // Counts sign changes in the raw (unwindowed) audio block and normalises
        // by the theoretical maximum for broadband noise (~0.5 crossings/sample).
        //
        // Low ZCR → tonal content (few zero crossings per fundamental period).
        // High ZCR → broadband noise (crossings near the Nyquist rate).
        //
        // Discrimination value: a drone at 100 Hz has ZCR ≈ 0.005 (raw), ≈ 0.01
        // normalised; broadband noise has ZCR ≈ 0.45 (raw), ≈ 0.90 normalised.
        // This is a strong discriminator that operates independently of energy level.
        {
            const float rawZcr     = computeZCR (timeDomain, numTimeSamples);
            const float rawZcrNorm = juce::jlimit (0.0f, 1.0f, rawZcr / 0.5f);
            sZeroCrossingRate = ema (sZeroCrossingRate, rawZcrNorm, alphaMedium);
        }

        // ── Feature 9: Decay Slope ────────────────────────────────────────────
        // Dual-EMA on log-energy tracks how the signal level is trending over time.
        // The fast EMA (τ~0.25 s) follows recent level changes; the slow EMA
        // (τ~1.5 s) represents the longer-term baseline level.
        // Slope = (fast log-energy – slow log-energy) / normalisation factor.
        //
        // Negative → fast EMA is below the slow baseline → energy is decaying.
        //            Typical tail decay: slope ≈ -0.2 to -1.0.
        // Near 0   → level is stable (sustained note, noise floor, or silence).
        // Positive → level is growing (onset, build-up).
        //
        // Using log-energy makes the slope level-independent: a -20 dB/s decay
        // produces the same slope value regardless of the absolute signal level.
        // Normalisation by 2.0 maps the practical range of [-2, +2] log-units
        // difference to [-1, +1]. Values outside this range are clamped.
        {
            const float logE = std::log (wideEnergy + 1.0e-12f);
            sLogEnergyFast = ema (sLogEnergyFast, logE, alphaFast);
            sLogEnergySlow = ema (sLogEnergySlow, logE, alphaVerySlow);
            const float rawSlope = (sLogEnergyFast - sLogEnergySlow) / 2.0f;
            sDecaySlope = ema (sDecaySlope, rawSlope, alphaMedium);
        }

        // ── Feature 10: Tail Score scaffold ───────────────────────────────────
        //
        // Distinguishes meaningful low-level reverb tails, drones, and ambient wash
        // from broadband noise at a similar energy level.
        //
        // A high score does NOT mean "the signal is quiet". It is elevated only when
        // ALL of the following conditions hold simultaneously, preventing any single
        // factor from driving a false positive:
        //
        //   Gate 1 — Energy context: signal must be in the characteristic tail zone
        //            (clearly below its recent peak, but not yet in silence). Implemented
        //            as a soft trapezoidal window on tailEnergyRatio ∈ [0.02, 0.55].
        //
        //   Gate 2 — Structural cue: spectrum must be non-flat (structured harmonics
        //            or modal content) AND the ZCR must be low (tonal, not wideband).
        //            Both conditions fail for broadband noise regardless of level.
        //
        //   Gate 3 — Decay confirmation (weighted 0.5 → 1.0): active energy decay
        //            (negative decaySlope) raises confidence that we are inside a
        //            genuine tail. Sustained drones receive partial credit (0.5 baseline)
        //            because sustained low-level drone content also warrants preservation.
        //
        // This score is a scaffold and support signal for future TailSafe recommendation
        // and "don't over-clean" warning logic. It should not be used as a final binary
        // classification decision without further calibration.
        {
            // Gate 1: soft trapezoidal energy window.
            const float eTail    = sTailEnergyRatio;
            const float eGateLo  = smoothstep (0.02f, 0.08f, eTail);
            const float eGateHi  = 1.0f - smoothstep (0.40f, 0.55f, eTail);
            const float energyGate = eGateLo * eGateHi;

            // Gate 2: structured spectrum × low ZCR (product = conservative AND fusion).
            const float notFlat      = 1.0f - juce::jlimit (0.0f, 1.0f, sFlatnessOutput);
            const float notNoisy     = 1.0f - juce::jlimit (0.0f, 1.0f, sZeroCrossingRate);
            const float structuralCue = notFlat * notNoisy;

            // Gate 3: decay confirmation, neutral at 0.5, boosted toward 1.0 by decay.
            // jlimit(0, 1, -slope): slope=-1 → 1.0 (strong decay); slope≥0 → 0.0.
            const float decayConf = 0.5f + 0.5f * juce::jlimit (0.0f, 1.0f, -sDecaySlope);

            const float rawTailScore = energyGate * structuralCue * decayConf;
            sTailScore = ema (sTailScore, rawTailScore, alphaMedium);
        }

        // ── Feature 11: Structure Persistence ────────────────────────────────
        //
        // tailScore intentionally emphasizes low-level decay zones.  This companion
        // feature catches steady expressive material: drone, feedback bloom, held
        // resonance, and sustain that remains structured without a clear decay slope.
        //
        // It rises when the signal is structured (low flatness + low ZCR), not
        // rapidly growing, and supported by resonance-band energy.  A hum guard
        // prevents a plain 50/60 Hz contamination from being misread as a drone.
        {
            const float notFlat      = 1.0f - juce::jlimit (0.0f, 1.0f, sFlatnessOutput);
            const float notNoisy     = 1.0f - juce::jlimit (0.0f, 1.0f, sZeroCrossingRate);
            const float structuralCue = notFlat * notNoisy;
            const float stableOrDecaying = 1.0f - smoothstep (0.04f, 0.22f, sDecaySlope);
            const float resonanceSupport = 0.35f + 0.65f * juce::jlimit (0.0f, 1.0f, rawRes);
            const float transientGuard = 1.0f - 0.55f * juce::jlimit (0.0f, 1.0f, rawTransient);
            const float humGuard = 1.0f - 0.75f * smoothstep (0.10f, 0.25f, rawHum);

            const float rawPersistence = structuralCue
                                       * stableOrDecaying
                                       * resonanceSupport
                                       * transientGuard
                                       * humGuard;
            sStructurePersistence = ema (sStructurePersistence, rawPersistence, alphaMedium);
        }

        // ── EMA smoothing for Phase 1 features ────────────────────────────────
        sHumRatio            = ema (sHumRatio,            rawHum,       alphaFast);
        sHissLevel           = ema (sHissLevel,           rawHiss,      alphaFast);
        sHissLevelAlt        = ema (sHissLevelAlt,        rawHissAlt,   alphaFast);
        sTransientDensity    = ema (sTransientDensity,    rawTransient, alphaSlow);
        sTailEnergyRatio     = ema (sTailEnergyRatio,     rawTail,      alphaSlow);
        sResonanceBandEnergy = ema (sResonanceBandEnergy, rawRes,       alphaMedium);

        // ── Write to output struct ────────────────────────────────────────────
        features.humRatio            = juce::jlimit (0.0f,  1.0f, sHumRatio);
        features.hissLevel           = juce::jlimit (0.0f,  1.0f, sHissLevel);
        features.hissLevelAlt        = juce::jlimit (0.0f,  1.0f, sHissLevelAlt);
        features.transientDensity    = juce::jlimit (0.0f,  1.0f, sTransientDensity);
        features.tailEnergyRatio     = juce::jlimit (0.0f,  1.0f, sTailEnergyRatio);
        features.resonanceBandEnergy = juce::jlimit (0.0f,  1.0f, sResonanceBandEnergy);

        features.spectralFlatness    = juce::jlimit (0.0f,  1.0f,  sFlatnessOutput);
        features.flatnessDelta       = juce::jlimit (-1.0f, 1.0f,  sFlatnessDelta);
        features.zeroCrossingRate    = juce::jlimit (0.0f,  1.0f,  sZeroCrossingRate);
        features.decaySlope          = juce::jlimit (-1.0f, 1.0f,  sDecaySlope);
        features.tailScore           = juce::jlimit (0.0f,  1.0f,  sTailScore);
        features.structurePersistence = juce::jlimit (0.0f,  1.0f,  sStructurePersistence);
        features.hfMidFlatness       = juce::jlimit (0.0f,  1.0f,  sHfMidFlatness);
        features.hfAirFlatness       = juce::jlimit (0.0f,  1.0f,  sHfAirFlatness);
        features.hfAirToHfMidEnergyDb = juce::jlimit (-60.0f, 30.0f, rawHfAirToHfMidEnergyDb);
        features.valid               = true;
    }

    const FeatureState& getFeatures() const noexcept { return features; }

private:
    // ── Session constants (set in prepare) ───────────────────────────────────
    double sr    = 44100.0;
    int    fftSz = 1024;

    // Precomputed bin-index boundaries (set in prepare, never changed in update).
    int humLo = 0, humHi = 0, humRefLo = 0, humRefHi = 0;
    int hissLo = 0, hissMidLo = 0, hissMidHi = 0;
    int hissAltRefLo = 0, hissAltRefHi = 0;
    int resLo = 0, resHi = 0;
    int wideLo = 0, wideHi = 0;
    int hfMidLo = 0, hfMidHi = 0, hfAirLo = 0;  // HF sub-band boundaries; upper = wideHi (nyq)

    // EMA coefficients (computed in prepare from sampleRate and fftSize).
    float alphaFast        = 0.100f;   // τ ~ 0.25 s
    float alphaMedium      = 0.050f;   // τ ~ 0.50 s
    float alphaSlow        = 0.025f;   // τ ~ 1.00 s
    float alphaVerySlow    = 0.016f;   // τ ~ 1.50 s
    float peakDecayPerFrame = 0.9992f; // τ ~ 3.00 s

    // ── Phase 1 EMA state variables ───────────────────────────────────────────
    float sHumRatio            = 0.0f;
    float sHissLevel           = 0.0f;
    float sHissLevelAlt        = 0.0f;
    float sTransientDensity    = 0.0f;
    float sTailEnergyRatio     = 0.0f;
    float sResonanceBandEnergy = 0.0f;

    // Transient density: fixed-size ring buffer; no heap allocation.
    std::array<float, kTransientHistory> fluxHistory {};
    int   fluxHead       = 0;
    int   fluxFilled     = 0;
    float prevWideEnergy = 0.0f;

    // Peak tracker for tail energy ratio.
    float peakEnergyDecaying = 1.0e-10f;

    // ── Phase 2 (tail analysis) EMA state variables ───────────────────────────
    // Flatness: two time-scale EMAs for output and delta computation.
    float sFlatnessFast   = 0.5f;  // fast tracker (τ~0.25 s) — feeds delta only
    float sFlatnessOutput = 0.5f;  // stable output (τ~1.50 s)
    float sFlatnessDelta  = 0.0f;  // smoothed normalised trend

    // HF sub-band flatness proxies (τ~0.50 s, alphaMedium).
    float sHfMidFlatness  = 0.5f;  // 4–8 kHz: 1/crest_factor
    float sHfAirFlatness  = 0.5f;  // 8 kHz–Nyquist: 1/crest_factor
    float rawHfAirToHfMidEnergyDb = 0.0f;

    // Zero crossing rate (normalised, τ~0.50 s).
    float sZeroCrossingRate = 0.0f;

    // Decay slope: dual-EMA on log-energy (τ~0.25 s and τ~1.50 s).
    float sLogEnergyFast = 0.0f;
    float sLogEnergySlow = 0.0f;
    float sDecaySlope    = 0.0f;  // smoothed normalised slope

    // Tail score (τ~0.50 s smoothing on top of the raw formula).
    float sTailScore = 0.0f;
    float sStructurePersistence = 0.0f;

    FeatureState features;

    // ── Static helpers ────────────────────────────────────────────────────────

    /// Sum of squared magnitudes in [lo, hi).
    static float bandPower (const float* mag, int lo, int hi) noexcept
    {
        float sum = 0.0f;
        for (int k = lo; k < hi; ++k)
            sum += mag[k] * mag[k];
        return sum;
    }

    /// Mean squared magnitude in [lo, hi), used for band-width-normalised ratios.
    static float bandMeanPower (const float* mag, int lo, int hi) noexcept
    {
        const int count = hi - lo;
        if (count <= 0) return 0.0f;
        return bandPower (mag, lo, hi) / static_cast<float> (count);
    }

    /// Spectral crest factor = peak_mag / rms_mag in [lo, hi).
    /// Returns 1.0 when the band is empty to avoid division hazards.
    static float spectralCrest (const float* mag, int lo, int hi) noexcept
    {
        const int count = hi - lo;
        if (count <= 0) return 1.0f;

        float peak = 0.0f, sumSq = 0.0f;
        for (int k = lo; k < hi; ++k)
        {
            if (mag[k] > peak) peak = mag[k];
            sumSq += mag[k] * mag[k];
        }
        const float rms = std::sqrt (sumSq / static_cast<float> (count) + 1.0e-12f);
        return peak / (rms + 1.0e-9f);
    }

    /// Raw zero crossing rate: fraction of consecutive-sample pairs with opposite
    /// sign, computed over the full time-domain block.
    /// Returns 0 if timeDomain is null or n < 2.
    static float computeZCR (const float* td, int n) noexcept
    {
        if (td == nullptr || n < 2) return 0.0f;
        int crossings = 0;
        for (int i = 1; i < n; ++i)
            if ((td[i] >= 0.0f) != (td[i - 1] >= 0.0f))
                ++crossings;
        return static_cast<float> (crossings) / static_cast<float> (n - 1);
    }

    /// Cubic smoothstep S(edge0, edge1, x) → [0, 1], used for soft energy gates.
    static float smoothstep (float edge0, float edge1, float x) noexcept
    {
        const float t = juce::jlimit (0.0f, 1.0f,
                                      (x - edge0) / (edge1 - edge0 + 1.0e-9f));
        return t * t * (3.0f - 2.0f * t);
    }

    static float ema (float state, float raw, float alpha) noexcept
    {
        return state + alpha * (raw - state);
    }

    int hzToBin (float hz, float binHz) const noexcept
    {
        return static_cast<int> (std::round (hz / binHz));
    }
};
