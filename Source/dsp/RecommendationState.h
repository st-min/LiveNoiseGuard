#pragma once
#include "ProcessingMode.h"
#include <cstdint>

// ─────────────────────────────────────────────────────────────────────────────
// RecommendationState — output snapshot of the rule-based recommendation engine.
//
// Written from the audio thread once per FFT frame (~43 Hz) via ModeRecommender;
// read from the UI / message thread (same access pattern as FeatureState).
// All members are plain scalar types — no JUCE dependencies, no heap allocation.
// Check valid == true before reading any field.
// ─────────────────────────────────────────────────────────────────────────────

// ── Parameter range suggestion ────────────────────────────────────────────────
// lo and hi are always numerically ordered: lo ≤ hi.
// For gain / threshold values expressed in dB, lo is the more-negative end
// (deeper cut / more conservative) and hi is the less-negative end (lighter touch).
// suggested is the computed starting point given the current feature values;
// it is always in [lo, hi].
// Fields left at {0, 0, 0} are not applicable for the current mode.
struct ParameterSuggestion
{
    float lo        = 0.0f;
    float hi        = 0.0f;
    float suggested = 0.0f;
};

// ── Per-mode parameter bundle ─────────────────────────────────────────────────
// Expresses what the recommender considers a safe operating range for each
// parameter, given the current signal environment.  These are initial guidance
// for a user or future automation — not precise prescriptions.
struct ModeSuggestions
{
    /// Gate / envelope release time in ms.  Inapplicable modes leave this {0,0,0}.
    ParameterSuggestion releaseMs;

    /// Gate activation threshold in dB (negative; lower = gates less).
    ParameterSuggestion thresholdDb;

    /// High-band gain in dB (negative = cut; lo is the deeper cut, hi is lighter).
    /// For HumSafe this is the notch depth; for HissSafe the high-shelf floor.
    ParameterSuggestion highBandGainDb;

    /// Dry/wet mix [0, 1].  1 = fully processed, 0 = bypass.
    ParameterSuggestion wetMix;
};

// ── "Don't over-clean" warning reasons ───────────────────────────────────────
// Bitfield — multiple flags may be active simultaneously.
// Consumers: use hasWarning() to test individual bits.
enum class OverCleanWarning : uint8_t
{
    kNone            = 0,

    /// Structured tail / drone content detected.
    /// ANY gating with release < ~300 ms risks cutting into a natural decay.
    kTailAtRisk      = 1 << 0,

    /// High transient density combined with high resonance energy.
    /// Aggressive threshold / attack settings will clip note onsets and truncate
    /// the sustain immediately following each hit.
    kTransientAtRisk = 1 << 1,

    /// Most energy is in the 200–4000 Hz resonance zone and the signal is in a
    /// mid-level (sustain / decay) phase.  A threshold that is too high will
    /// remove sustain body while the note is still sounding.
    kResonanceAtRisk = 1 << 2,

    /// HF content is tonal (low flatness, low hissLevel).
    /// Applying high-frequency suppression would dull the brightness and air of
    /// the instrument rather than removing actual noise.
    kLowHissContext  = 1 << 3,

    /// The air band is flat but the validated hiss estimate is still near zero.
    /// This can be clean flat-HF musical content where HissSafe-style processing
    /// should be checked by ear before increasing reduction.
    kFlatHfNoHissLevel = 1 << 4,

    /// Hum-band evidence overlaps with musical body / sustain context.
    /// HumSafe may still be useful, but deeper notch or wet settings can thin tone.
    kHumBodyCollision = 1 << 5,
};

inline OverCleanWarning operator| (OverCleanWarning a, OverCleanWarning b) noexcept
{
    return static_cast<OverCleanWarning> (
        static_cast<uint8_t> (a) | static_cast<uint8_t> (b));
}

inline OverCleanWarning& operator|= (OverCleanWarning& a, OverCleanWarning b) noexcept
{
    a = a | b;
    return a;
}

inline bool hasWarning (OverCleanWarning flags, OverCleanWarning bit) noexcept
{
    return (static_cast<uint8_t> (flags) & static_cast<uint8_t> (bit)) != 0;
}

// ── Recommendation snapshot ───────────────────────────────────────────────────
struct RecommendationState
{
    // ── Recommended mode and confidence ──────────────────────────────────────

    /// Mode with the highest smoothed evidence score.
    ProcessingMode recommendedMode = ProcessingMode::Bypass;

    /// Confidence in the recommendation [0, 1].
    /// Near 1.0 → one mode clearly dominates all others.
    /// Near 0.0 → two or more modes score similarly, environment is ambiguous.
    /// Low confidence is itself informative: it means conservative Balanced
    /// settings are safer than mode-specific tuning.
    float confidence = 0.0f;

    // ── Risk flags ────────────────────────────────────────────────────────────
    // Independent of the recommended mode — annotate the signal environment.
    // A risk flag does not block the recommendation; it contextualises it.

    /// Hum-band energy is disproportionately elevated → mains hum likely.
    bool humRisk = false;

    /// HF broadband noise floor is elevated and spectrally flat → hiss likely.
    bool hissRisk = false;

    /// Structured low-level content is present (tail, drone, sustained pad).
    bool tailRisk = false;

    /// Transient density is high → gates with fast attack risk clipping onsets.
    bool transientRisk = false;

    /// Resonance-band energy dominates → over-gating removes sustain and room modes.
    bool resonanceRisk = false;

    // ── "Don't over-clean" warning ─────────────────────────────────────────────

    /// True when the current signal contains content that aggressive processing
    /// would likely remove — regardless of which mode the user has selected.
    bool doNotOverClean = false;

    /// Which preservation concerns are active (see OverCleanWarning enum).
    OverCleanWarning overCleanReasons = OverCleanWarning::kNone;

    // ── Parameter suggestions for the recommended mode ─────────────────────────

    /// Safe operating ranges given current signal conditions.
    /// Recalculated each frame alongside the mode recommendation.
    ModeSuggestions suggestedParams;

    /// True once at least one recommendation frame has been computed.
    bool valid = false;
};
