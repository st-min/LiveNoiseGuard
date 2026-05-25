#pragma once

/// Snapshot of signal-character features, updated once per FFT frame (~43 Hz at 44100/1024).
///
/// These features feed future environment-classification, mode-recommendation,
/// parameter-range-suggestion, confidence, and "don't over-clean" warning logic.
/// All values are dimensionless and EMA-smoothed; valid == false until the first frame.
struct FeatureState
{
    /// Relative power of the hum band (50–200 Hz) vs the wider low-mid band (30–1200 Hz).
    /// Discriminates mains-hum contamination from natural bass content.
    /// High → HumSafe routing is appropriate; low → hum risk is minimal.
    float humRatio = 0.0f;

    /// High-frequency noise-floor tendency, weighted by spectral flatness.
    /// Flatness separates broadband hiss (spectrally flat, crest ≈ 1) from
    /// tonal high content (cymbals, harmonics — high crest).
    /// High → HissSafe routing; low → bright-but-tonal, don't over-suppress HF.
    float hissLevel = 0.0f;

    /// Diagnostic-only alternative hiss estimate using an upper-mid reference band.
    ///
    /// This tests whether the current hissLevel is masked by guitar body energy in the
    /// 500 Hz–4 kHz reference band. It is logged for evaluation only and must not drive
    /// routing, recommendation, or HissSafe policy until validated across clean guitar,
    /// mixed hiss, and dense harmonic/drone sources.
    float hissLevelAlt = 0.0f;

    /// Fraction of recent FFT frames that contained a large positive energy flux
    /// (onset-like attack). Computed over a ~0.74 s rolling window [0, 1].
    /// High → signal is transient-rich; aggressive gating would clip attacks.
    /// Critical for preventing over-damping in Balanced / PEG modes.
    float transientDensity = 0.0f;

    /// Current wideband energy relative to a slow-decaying recent peak [0, 1].
    /// Values in [0.02, 0.30] are characteristic of reverb tails and decay phases.
    /// Used to warn against gating when the signal is in a genuine tail region.
    float tailEnergyRatio = 0.0f;

    /// Power in the musically critical resonance range (200–4000 Hz) relative
    /// to wideband energy [0, 1].
    /// High → most signal energy is in resonance bands; gating risks destroying
    /// room modes, string resonance, and vocal formants.
    float resonanceBandEnergy = 0.0f;

    // ── Tail-analysis features ────────────────────────────────────────────────
    // These features together support tail-vs-noise discrimination for
    // shoegaze / ambient / drone-like material, where low-level energy often
    // carries meaningful musical structure that must not be gated away.
    // TailSafe recommendation logic MUST NOT rely on RMS (tailEnergyRatio) alone.

    /// Wideband spectral flatness (Wiener entropy): geometric mean / arithmetic
    /// mean of the power spectrum over 80 Hz → Nyquist [0, 1].
    /// Near 1.0 → spectrally flat, noise-like content.
    /// Near 0.0 → structured, tonal, or harmonic content (drone, resonance, tail).
    /// Complementary to hissLevel, which uses a crest-factor proxy on the HF band
    /// only; this measures the full-spectrum structural character.
    float spectralFlatness = 0.0f;

    /// Normalized trend of spectral flatness over a ~0.25–1.5 s window [-1, +1].
    /// Positive → spectrum is becoming more flat (shifting toward noise character).
    /// Negative → spectrum is becoming more structured (tonal, harmonic, drone-like).
    /// Helps distinguish a sustained noise floor from a genuine decay into structure.
    float flatnessDelta = 0.0f;

    /// Normalized zero crossing rate of the raw (unwindowed) audio block [0, 1].
    /// Low → tonal or drone-like content (few crossings per pitch period).
    /// High → broadband noise (crossings near Nyquist rate).
    /// Discrimination value: drones and reverb tails have very low ZCR; noise does not.
    float zeroCrossingRate = 0.0f;

    /// Normalized energy decay slope derived from dual-EMA log-energy tracking [-1, +1].
    /// Negative → energy is trending downward over ~0.25–1.5 s (tail / natural decay).
    /// Near zero → energy level is stable (noise floor or sustained signal).
    /// Positive → energy is growing (onset / attack region).
    float decaySlope = 0.0f;

    /// Conservative scaffold score for tail-vs-noise discrimination [0, 1].
    ///
    /// Purpose: distinguish meaningful low-level reverb tails, drones, and ambient
    /// content from broadband noise at a similar energy level.
    /// A high score does NOT simply mean "the signal is quiet."
    ///
    /// The score is elevated only when ALL conditions hold simultaneously:
    ///   1. Energy is in the characteristic tail zone (not at full level, not silent)
    ///   2. Spectrum is structured (low spectralFlatness) — not flat noise
    ///   3. Zero crossing rate is low — content is tonal, not broadband
    ///   4. Optionally confirmed by negative decaySlope (active decay in progress)
    ///
    /// Intended use: a support signal for future TailSafe mode recommendation,
    /// confidence estimation, and "don't over-clean" warning logic.
    /// It is NOT a final classification decision and should not be used as one.
    float tailScore = 0.0f;

    /// Persistence of structured, low-ZCR, non-growing musical energy [0, 1].
    ///
    /// Complements tailScore: tailScore is strongest for decaying low-level tails,
    /// while structurePersistence stays elevated for steady drones, feedback bloom,
    /// held resonance, and sustain that may not show a clear negative decay slope.
    /// Hum-like low-frequency dominance is guarded against before this rises.
    float structurePersistence = 0.0f;

    // ── HF sub-band tonalness features (HissSafe discrimination) ─────────────────
    // Two per-sub-band crest-factor proxies that measure tonalness independently
    // within the mid-HF and air-band ranges.  They allow HissSafe to distinguish
    // tonal harmonic content (cymbals, shimmer, air) from flat broadband hiss
    // within the same overall frequency region.
    //
    // Convention: same as the hissLevel flatness factor — 1/crest_factor ∈ [0, 1].
    //   Near 0 → tonal / structured (low flatness, high crest).
    //   Near 1 → spectrally flat, broadband, noise-like.
    //
    // Approximation: crest-factor is a sub-band average, not per-bin source separation.
    // A mix of a tonal spike and noise produces intermediate values; neither endpoint
    // is guaranteed to correspond to a pure source.  Consumers should treat these as
    // soft evidence, not hard classification.

    /// Flatness proxy of the mid-HF band (4–8 kHz), τ ~ 0.50 s EMA.
    /// Low → tonal content (cymbal body, presence harmonics, brightness peaks).
    /// High → flat broadband hiss character in this sub-band.
    float hfMidFlatness = 0.0f;

    /// Flatness proxy of the upper-HF / air band (8 kHz → Nyquist), τ ~ 0.50 s EMA.
    /// Low → tonal shimmer or harmonic air (cymbal shimmer, high overtones).
    /// High → flat hiss texture in the air range.
    float hfAirFlatness = 0.0f;

    /// Instantaneous power-density ratio: HfAir (8 kHz → Nyquist) vs HfMid (4–8 kHz), in dB.
    /// Broadband hiss tends to keep air-band density near or above mid-HF density; distorted
    /// guitar air usually rolls off sharply above 8 kHz. This is intentionally unsmoothed so
    /// silence pre-warm cannot falsely enable HissSafe Candidate A-expanded tracking.
    float hfAirToHfMidEnergyDb = 0.0f;

    /// True once at least one FFT frame has been processed; callers must check this.
    bool valid = false;
};
