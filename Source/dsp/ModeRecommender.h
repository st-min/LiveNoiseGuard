#pragma once

#include <JuceHeader.h>
#include <cmath>
#include "FeatureState.h"
#include "RecommendationState.h"

// =============================================================================
// ModeRecommender — explainable, rule-based processing mode recommendation.
//
// Design philosophy
// ─────────────────
// Each candidate mode (HumSafe, HissSafe, TailSafe, Balanced) receives an
// "evidence score" in [0, 1] computed from the subset of features that most
// naturally characterise its target noise environment.  The top-scoring mode
// is recommended; confidence reflects the margin over the second candidate.
//
// All evidence scores are EMA-smoothed over ~1.5 s before the comparison.
// This deliberately delays mode switching: a recommendation that holds steady
// for 1.5 s is actionable; one that flips every 0.2 s is noise.
//
// Risk flags and the "don't over-clean" warning are computed independently of
// the recommendation — they annotate the current signal environment so the user
// (or future automation) can act on them separately from the mode choice.
//
// Real-time safety
// ────────────────
// prepare() is called from prepareToPlay() (non-RT context).
// update() is called once per FFT frame from the audio thread (~43 Hz).
// update() makes zero heap allocations and runs in O(1) time.
// =============================================================================

class ModeRecommender
{
public:
    // ─────────────────────────────────────────────────────────────────────────
    /// Call once from prepareToPlay() before the first update().
    // ─────────────────────────────────────────────────────────────────────────
    void prepare (double sampleRate, int fftSize) noexcept
    {
        const float fps = static_cast<float> (sampleRate / fftSize);

        // Evidence scores are smoothed over ~1.5 s.  Long enough that a brief
        // spectral event (single loud transient, short quiet passage) does not
        // immediately flip the recommendation; short enough to track a genuine
        // change in recording environment within a few bars.
        alphaEvidence = 1.0f - std::exp (-1.0f / (fps * 1.5f));

        // Balanced starts with a non-zero prior because it is the safe fallback
        // when no single noise type dominates.  The other modes start at zero —
        // no assumption is made about hum, hiss, or tail presence on load.
        sHumEvidence  = 0.0f;
        sHissEvidence = 0.0f;
        sTailEvidence = 0.0f;
        sBalEvidence  = 0.35f;
        sInterNoteResonance = 0.0f;
        sDroneContinuity = 0.0f;
        sRecentHissActivity = 0.0f;

        rec = {};
    }

    // ─────────────────────────────────────────────────────────────────────────
    /// Process one feature frame.  No allocation; O(1).
    /// Called once per FFT frame from the audio thread.
    // ─────────────────────────────────────────────────────────────────────────
    void update (const FeatureState& f) noexcept
    {
        if (!f.valid) return;

        // ── Raw evidence scores ────────────────────────────────────────────────
        //
        // Each score measures how well the current features match the target
        // environment of that mode.  They are independent estimates — a frame
        // with both hum and hiss present can score highly for both.
        // The EMA smoothing below is what prevents simultaneous high scores from
        // causing rapid back-and-forth between modes over multiple frames.

        // HumSafe evidence — driven by humRatio.
        // 0.08 is the upper edge of typical clean bass content; 0.22 is a level
        // where mains hum becomes clearly audible in the mix.  The smoothstep
        // ramp between these gives a soft, non-cliff-edge score boundary.
        const float preserveCue = juce::jmax (f.tailScore, f.structurePersistence);
        const float humPreserveDamping = 1.0f - 0.65f * juce::jlimit (0.0f, 1.0f, preserveCue);
        const float rawHum = smoothstep (0.08f, 0.22f, f.humRatio) * humPreserveDamping;

        // HissSafe evidence — driven by hissLevel, confirmed by spectral flatness.
        //
        // hissLevel (computed in FeatureExtractor) already weights HF energy by
        // a per-band flatness proxy.  Here we additionally gate by the wideband
        // spectralFlatness to require that the full spectrum also looks flat —
        // distinguishing true broadband hiss from a bright tonal recording that
        // happens to have some incidental HF energy.
        //
        // tailDamping reduces HissSafe evidence when structured tail content is
        // present.  HissSafe's 90 ms release is too short for many reverb tails;
        // in a tail-critical environment TailSafe should win.
        const float flatnessFactor = 0.3f + 0.7f * f.spectralFlatness;   // [0.3, 1.0]
        const float tailDamping    = 1.0f - 0.5f * preserveCue;          // [0.5, 1.0]
        const float baseRawHiss    = smoothstep (0.10f, 0.30f, f.hissLevel)
                                     * flatnessFactor * tailDamping;

        // Pure broadband hiss support: both validated hiss estimates agree,
        // while resonance/tail evidence is low.  This recovers HS001-like tape
        // hiss without enabling HissSafe on clean harmonic air where only the
        // diagnostic alternative hiss estimate can rise.
        const float pureBroadbandHissEvidence =
            smoothstep (0.70f, 0.90f, f.hissLevel)
            * smoothstep (0.70f, 0.90f, f.hissLevelAlt)
            * (1.0f - smoothstep (0.20f, 0.45f, f.resonanceBandEnergy))
            * (1.0f - smoothstep (0.12f, 0.28f, f.tailScore));
        const bool pureBroadbandHiss =
            pureBroadbandHissEvidence > 0.40f
            && f.hissLevel > 0.70f
            && f.hissLevelAlt > 0.70f
            && f.resonanceBandEnergy < 0.20f
            && f.tailScore < 0.15f;
        const float rawHiss = juce::jmax (baseRawHiss, pureBroadbandHissEvidence);

        // TailSafe evidence — driven by tailScore (the multi-gate structural
        // discriminator) and supported by resonanceBandEnergy.
        //
        // resonanceSupport boosts evidence when the resonance zone carries most
        // of the signal energy — that content is the most vulnerable to gating.
        //
        // transientDamping reduces TailSafe evidence when transient density is
        // high.  TailSafe's very long 500 ms release is ideal for reverb tails
        // but creates a "bloom" effect on dense transient material; in that
        // environment Balanced is a better balance of tail preservation and clarity.
        const float resonanceSupport = 0.6f + 0.4f * f.resonanceBandEnergy;  // [0.6, 1.0]
        const float transientDamping = 1.0f - 0.45f * f.transientDensity;    // [0.55, 1.0]
        const float decayTailEvidence = smoothstep (0.15f, 0.60f, f.tailScore);
        const float steadyTailEvidence = 0.70f * smoothstep (0.06f, 0.16f, f.structurePersistence);
        const float droneEvidence = 0.60f
            * smoothstep (0.04f, 0.20f, f.tailEnergyRatio)
            * (1.0f - f.spectralFlatness)
            * (1.0f - 0.70f * f.zeroCrossingRate);
        const float rawTail          = juce::jmax (juce::jmax (decayTailEvidence, steadyTailEvidence),
                                                   droneEvidence)
                                       * resonanceSupport * transientDamping;

        // Balanced evidence — a constant prior plus boosts from two "mixed signal"
        // conditions:
        //   mixedBoost: both hum and hiss are present at moderate levels.  No
        //     single-problem mode is the right answer; Balanced handles both gently.
        //   transBoost: transient density is non-trivial.  Balanced's moderate
        //     attack/release pair is safer for transient-rich material than the
        //     extremes of HumSafe (static notch) or TailSafe (very long release).
        const float mixedBoost = 0.5f * juce::jmax (0.0f,
                                     smoothstep (0.05f, 0.18f, f.humRatio)
                                   * smoothstep (0.05f, 0.15f, f.hissLevel));
        const float transBoost = 0.4f * smoothstep (0.10f, 0.25f, f.transientDensity);
        const float rawBal     = juce::jlimit (0.0f, 1.0f, 0.35f + mixedBoost + transBoost);

        // ── EMA smoothing on raw evidence scores ──────────────────────────────
        // ~1.5 s settling time suppresses frame-to-frame noise while remaining
        // responsive to genuine environment changes on a multi-bar time scale.
        sHumEvidence  = ema (sHumEvidence,  rawHum,  alphaEvidence);
        sHissEvidence = ema (sHissEvidence, rawHiss, alphaEvidence);
        sTailEvidence = ema (sTailEvidence, rawTail, alphaEvidence);
        sBalEvidence  = ema (sBalEvidence,  rawBal,  alphaEvidence);

        // Patch G: runtime EMA approximations of offline phrase/drone
        // discriminators.  They separate phrase-like inter-note resonance from
        // continuous drone tails without scanning the full clip.
        const float interNoteResonanceFrame =
            (f.tailEnergyRatio > 0.45f
             && f.tailScore < 0.14f
             && f.transientDensity > 0.09f
             && f.resonanceBandEnergy > 0.45f
             && f.resonanceBandEnergy < 0.82f) ? 1.0f : 0.0f;

        const float droneContinuityFrame =
            (f.tailEnergyRatio > 0.50f
             && f.tailScore < 0.12f
             && f.transientDensity < 0.06f
             && f.resonanceBandEnergy < 0.60f) ? 1.0f : 0.0f;

        sInterNoteResonance = ema (sInterNoteResonance, interNoteResonanceFrame, alphaEvidence);
        sDroneContinuity = ema (sDroneContinuity, droneContinuityFrame, alphaEvidence);

        const float recentHissActivityFrame = (f.hissLevel > 0.02f) ? 1.0f : 0.0f;
        sRecentHissActivity = ema (sRecentHissActivity, recentHissActivityFrame, alphaEvidence);

        const bool interNoteResonanceTailBoostRisk =
            f.tailEnergyRatio > 0.50f
            && f.resonanceBandEnergy < 0.80f
            && ((f.transientDensity > 0.05f && f.tailScore < 0.12f)
                || f.zeroCrossingRate > 0.20f);

        const bool tailRiskNow = (f.tailScore > 0.25f)
                              || (f.structurePersistence > 0.08f)
                              || (f.tailEnergyRatio > 0.06f
                                  && f.spectralFlatness  < 0.35f
                                  && f.zeroCrossingRate  < 0.30f
                                  && !interNoteResonanceTailBoostRisk);

        const float tailSelectionEvidence =
            (tailRiskNow && sTailEvidence > 0.10f)
                ? juce::jmin (sTailEvidence * 1.40f, 0.85f)
                : sTailEvidence;

        const bool humBodyTailCollision =
            (f.humRatio < 0.35f && f.resonanceBandEnergy > 0.50f)
            || (f.tailScore > 0.25f && f.resonanceBandEnergy > 0.45f)
            || (f.humRatio > 0.35f
                && f.tailEnergyRatio > 0.55f
                && f.spectralFlatness < 0.14f
                && (f.resonanceBandEnergy > 0.35f || f.zeroCrossingRate > 0.04f));

        const bool cleanForegroundSustain =
            f.hissLevel < 0.01f
            && f.hissLevelAlt < 0.20f
            && f.tailEnergyRatio < 0.32f
            && f.resonanceBandEnergy > 0.75f
            && f.tailScore < 0.50f
            && f.hfAirToHfMidEnergyDb > -12.0f;

        const bool bowedSustainRescue =
            f.structurePersistence > 0.05f
            && f.transientDensity < 0.12f;

        const bool ambientTailHissMemoryRescue =
            sRecentHissActivity > 0.008f
            && f.zeroCrossingRate > 0.058f;

        const bool highZcrTextureNotTail =
            f.zeroCrossingRate > 0.20f
            && f.tailScore < 0.08f
            && f.structurePersistence < 0.04f
            && f.transientDensity < 0.08f
            && f.tailEnergyRatio > 0.50f
            && f.resonanceBandEnergy < 0.75f;

        const bool bodySustainTailRescue =
            f.tailScore > 0.28f
            && f.tailEnergyRatio > 0.28f
            && f.humRatio > 0.35f
            && f.humRatio < 0.75f
            && f.resonanceBandEnergy > 0.40f
            && f.zeroCrossingRate > 0.12f
            && f.transientDensity > 0.12f
            && f.hissLevel < 0.02f;

        const bool roomBleedTailBlock =
            f.structurePersistence < 0.025f
            && f.tailEnergyRatio > 0.35f
            && f.zeroCrossingRate > 0.15f
            && f.humRatio < 0.35f
            && f.hfAirToHfMidEnergyDb < -18.0f;

        // ── Mode selection ─────────────────────────────────────────────────────
        // Find the top-scoring and second-scoring modes for confidence estimation.
        static constexpr ProcessingMode kModeMap[4] = {
            ProcessingMode::HumSafe,
            ProcessingMode::HissSafe,
            ProcessingMode::TailSafe,
            ProcessingMode::Balanced,
        };
        const float scores[4] = { sHumEvidence, sHissEvidence, tailSelectionEvidence, sBalEvidence };

        // Linear scan — only 4 elements, constant time.
        int topIdx  = 0;
        int nextIdx = 1;  // placeholder; updated in the loop below
        for (int i = 1; i < 4; ++i)
        {
            if (scores[i] > scores[topIdx])
            {
                nextIdx = topIdx;  // demote previous top to second
                topIdx  = i;
            }
            else if (i != topIdx && scores[i] > scores[nextIdx])
            {
                nextIdx = i;
            }
        }
        rec.recommendedMode = kModeMap[topIdx];

        // HumSafe is a specialised mains-hum recommendation, not the generic
        // low-frequency-content default.  If HumSafe does not clearly beat the
        // safe Balanced prior, prefer Balanced and surface warnings instead.
        static constexpr float kHumSafeMinMargin = 0.15f;
        if (rec.recommendedMode == ProcessingMode::HumSafe
            && (sHumEvidence - sBalEvidence) < kHumSafeMinMargin)
        {
            rec.recommendedMode = ProcessingMode::Balanced;
        }

        if (rec.recommendedMode == ProcessingMode::HumSafe && humBodyTailCollision)
        {
            rec.recommendedMode = ProcessingMode::Balanced;
            float bestNonHumEvidence = sBalEvidence;

            if (sHissEvidence > bestNonHumEvidence)
            {
                rec.recommendedMode = ProcessingMode::HissSafe;
                bestNonHumEvidence = sHissEvidence;
            }

            if (tailSelectionEvidence > bestNonHumEvidence)
                rec.recommendedMode = ProcessingMode::TailSafe;
        }

        if (rec.recommendedMode == ProcessingMode::TailSafe
            && cleanForegroundSustain
            && !bowedSustainRescue
            && !ambientTailHissMemoryRescue)
        {
            rec.recommendedMode = ProcessingMode::Balanced;
        }

        if (rec.recommendedMode == ProcessingMode::TailSafe && highZcrTextureNotTail)
            rec.recommendedMode = ProcessingMode::Balanced;

        if (rec.recommendedMode == ProcessingMode::Balanced && bodySustainTailRescue)
            rec.recommendedMode = ProcessingMode::TailSafe;

        const bool interNotePhraseOverSelection =
            sInterNoteResonance > 0.25f
            && sDroneContinuity < 0.10f;

        if (rec.recommendedMode == ProcessingMode::TailSafe && interNotePhraseOverSelection)
            rec.recommendedMode = ProcessingMode::Balanced;

        if (rec.recommendedMode == ProcessingMode::TailSafe && roomBleedTailBlock)
            rec.recommendedMode = ProcessingMode::Balanced;

        if (pureBroadbandHiss)
            rec.recommendedMode = ProcessingMode::HissSafe;

        // Confidence = (top – second) / (top + ε).
        // Rationale: a large gap means one mode is clearly dominant; a small gap
        // means the environment is ambiguous.  The +0.05 denominator floor keeps
        // confidence near zero when all raw scores are small (startup warm-up or
        // genuinely silent input), which is itself an appropriate "low confidence"
        // signal rather than a false high-confidence artefact.
        const float gap   = scores[topIdx] - scores[nextIdx];
        rec.confidence    = juce::jlimit (0.0f, 1.0f, gap / (scores[topIdx] + 0.05f));

        // ── Risk flags ─────────────────────────────────────────────────────────
        // Each flag is an independent environmental observation.
        // They do not override or block the mode recommendation; they annotate it.

        // Hum risk: humRatio above the level where mains hum becomes perceptible.
        // 0.10 is the approximate threshold where the hum-to-bass ratio starts to
        // shift the tonal character of the low end noticeably.
        rec.humRisk = (f.humRatio > 0.10f);

        // Hiss risk: elevated HF noise that is also spectrally flat.
        // The spectralFlatness guard prevents bright tonal HF content (cymbals,
        // guitar harmonics) from triggering the hiss risk flag.
        rec.hissRisk = (f.hissLevel > 0.12f && f.spectralFlatness > 0.30f);

        // Tail risk: either the composite tailScore is clearly elevated, OR the
        // signal is in the energy tail zone with structured, low-ZCR content.
        // The second clause catches sustained drones that maintain energy without
        // a clear decay slope — they have a low tailScore because decaySlope ≈ 0,
        // but they are still at risk from any gate with a short release.
        rec.tailRisk = tailRiskNow;

        // Transient risk: ~18% of recent frames contained a large positive flux
        // onset.  At this density, a gate with even moderate attack speed will
        // occasionally open after the attack transient has already passed.
        rec.transientRisk = (f.transientDensity > 0.18f);

        // Resonance risk: 200–4 kHz carries > 55% of wideband energy.  This band
        // contains sustain, room modes, vocal formants, and harmonic body; gating
        // it aggressively (high threshold, short release) removes the "body" of
        // the instrument rather than just the noise floor.
        rec.resonanceRisk = (f.resonanceBandEnergy > 0.55f);

        // ── "Don't over-clean" warning ─────────────────────────────────────────
        // Fires when features indicate that musical content is actively at risk
        // from aggressive settings — regardless of which mode is currently selected.
        // The warning is informational: it signals that the user should prefer
        // conservative parameter choices over maximum noise reduction.
        OverCleanWarning reasons = OverCleanWarning::kNone;

        // Tail at risk: structured tail or drone content is present.
        // Any release time shorter than the natural decay duration will gate the
        // tail — even TailSafe will do this if wet mix is pushed too high.
        if (rec.tailRisk)
            reasons |= OverCleanWarning::kTailAtRisk;

        // Transient + resonance at risk: this combination characterises attack-
        // sustain content (plucked strings, struck membranes with resonant body).
        // Aggressive threshold / attack pairs clip both the onset and the sustain.
        if (rec.transientRisk && rec.resonanceRisk)
            reasons |= OverCleanWarning::kTransientAtRisk;

        // Resonance at risk in the sustain zone: most energy is in the resonance
        // band while the signal is at a mid-level (not at full amplitude, not yet
        // silent).  This is the sustain / decay phase; over-gating here is audible
        // as a premature "thinning" of the instrument tone.
        if (rec.resonanceRisk && f.tailEnergyRatio > 0.08f)
            reasons |= OverCleanWarning::kResonanceAtRisk;

        // Low hiss context: HF content is tonal (low hissLevel, low flatness).
        // Enabling HF suppression in this environment would dull the brightness
        // and harmonic air of the instrument rather than removing actual noise.
        if (f.hissLevel < 0.08f && f.spectralFlatness < 0.28f)
            reasons |= OverCleanWarning::kLowHissContext;

        // Flat air-band texture without validated hiss evidence: this catches
        // clean flat-HF guitar/texture cases where HissSafe may sound like an
        // HF tone change rather than noise reduction.
        if (f.hissLevel < 0.05f && f.hfAirFlatness > 0.75f)
            reasons |= OverCleanWarning::kFlatHfNoHissLevel;

        // Hum/body overlap warning only.  Do not block HumSafe here: current
        // features cannot reliably separate transformer hum from musical body.
        if (rec.recommendedMode == ProcessingMode::HumSafe
            && f.humRatio > 0.12f && f.humRatio < 0.35f
            && f.resonanceBandEnergy > 0.50f)
        {
            reasons |= OverCleanWarning::kHumBodyCollision;
        }

        rec.doNotOverClean   = (reasons != OverCleanWarning::kNone);
        rec.overCleanReasons = reasons;

        // ── Suggested parameter ranges ─────────────────────────────────────────
        computeParamSuggestions (f, rec.recommendedMode, rec.suggestedParams);

        rec.valid = true;
    }

    const RecommendationState& getRecommendation() const noexcept { return rec; }

private:
    float alphaEvidence = 0.01f;  // set in prepare()

    // Smoothed evidence scores, one per candidate mode.
    float sHumEvidence  = 0.0f;
    float sHissEvidence = 0.0f;
    float sTailEvidence = 0.0f;
    float sBalEvidence  = 0.35f;  // Balanced prior
    float sInterNoteResonance = 0.0f;
    float sDroneContinuity = 0.0f;
    float sRecentHissActivity = 0.0f;

    RecommendationState rec;

    // ─────────────────────────────────────────────────────────────────────────
    // Parameter range computation
    //
    // For each mode, compute a ParameterSuggestion {lo, hi, suggested} for:
    //   releaseMs       — gate / envelope release time
    //   thresholdDb     — gate activation threshold
    //   highBandGainDb  — high-band gain (negative = cut)
    //   wetMix          — dry / wet ratio
    //
    // Convention: lo ≤ hi numerically.  For gain / threshold values expressed in
    // dB, lo is the more-negative end (deeper cut, more conservative threshold)
    // and hi is the less-negative end.  suggested is always in [lo, hi].
    //
    // Ranges are tuned against the backend constants in each *Backend.h so that
    // the suggested values are plausible starting points for those backends' knobs.
    // ─────────────────────────────────────────────────────────────────────────
    void computeParamSuggestions (const FeatureState& f,
                                  ProcessingMode mode,
                                  ModeSuggestions& out) const noexcept
    {
        out = {};  // zero all — inapplicable fields remain {0,0,0}

        switch (mode)
        {
            // ── HumSafe ──────────────────────────────────────────────────────
            // HumSafe uses static biquad notches — no gate with release or
            // threshold.  Suggestions describe notch depth and wet mix only.
            case ProcessingMode::HumSafe:
            {
                // Notch depth: deeper when humRatio is high.
                // Practical range: -12 dB (barely noticeable surgical notch) to
                // -20 dB (strong suppression of the hum fundamental + harmonics).
                // Below -20 dB risks audible dips at musical frequencies adjacent
                // to the notch centres.
                const float t = smoothstep (0.08f, 0.25f, f.humRatio);
                out.highBandGainDb = { -20.0f, -12.0f, -12.0f - 8.0f * t };

                // Wet mix: surgical notches do not need a pure-wet setting.
                // Keep HumSafe below full wet so mode changes do not feel louder
                // than the STFT modes and musical partial collisions retain dry body.
                const float collisionT = juce::jlimit (0.0f, 1.0f,
                    (f.resonanceBandEnergy - 0.45f) / 0.25f)
                    * (1.0f - smoothstep (0.30f, 0.45f, f.humRatio));
                const float wetHi = 0.85f - 0.15f * collisionT;
                out.wetMix = { 0.55f, wetHi,
                               juce::jlimit (0.55f, wetHi, 0.55f + 0.30f * t) };
                break;
            }

            // ── HissSafe ─────────────────────────────────────────────────────
            case ProcessingMode::HissSafe:
            {
                // Release: longer when transient density is high, so that the
                // bright HF tails of transients (cymbal shimmer, pick attack) are
                // not prematurely suppressed as the transient body decays.
                // HissSafe kReleaseMs = 90 ms; safe range ≈ 60–150 ms.
                const float relExtra = 90.0f * f.transientDensity;
                out.releaseMs = { 60.0f, 150.0f,
                                  juce::jlimit (60.0f, 150.0f, 60.0f + relExtra) };

                // Threshold: more conservative (lower dB = gates less) when
                // resonance energy is high — the mid-range is carrying important
                // content and should not be touched until the signal is genuinely
                // close to silence.  HissSafe kThreshDb = -38 dB.
                const float thrAdj = -10.0f * f.resonanceBandEnergy;
                out.thresholdDb = { -50.0f, -30.0f,
                                    juce::jlimit (-50.0f, -30.0f, -38.0f + thrAdj) };

                // High-band gain: deeper cut when hissLevel is strong, lighter
                // when hissLevel is borderline (avoids dulling a recording that
                // barely qualifies as "hissy").  HissSafe kHissGainFloor = 0.30
                // ≈ -10.5 dB; -6 dB is the conservative starting point.
                const float hbAdj = -6.0f * smoothstep (0.10f, 0.30f, f.hissLevel);
                out.highBandGainDb = { -12.0f, -6.0f,
                                       juce::jlimit (-12.0f, -6.0f, -6.0f + hbAdj) };

                // Wet mix: higher when hiss is clearly present, but never pure wet.
                // Pure STFT wet can mute during OLA warm-up and sounds too detached
                // from the source on distorted guitar.
                const float wetT = smoothstep (0.10f, 0.30f, f.hissLevel);
                out.wetMix = { 0.50f, 0.88f,
                               juce::jlimit (0.50f, 0.88f, 0.58f + 0.30f * wetT) };
                break;
            }

            // ── TailSafe ─────────────────────────────────────────────────────
            case ProcessingMode::TailSafe:
            {
                // Release: TailSafe kReleaseMs = 500 ms by default.
                // Extend further when tailScore is high or when an active energy
                // decay is detected (negative decaySlope) — the signal is
                // genuinely inside a reverb tail or natural decay.
                const float relExtra = 400.0f * juce::jmax (
                    juce::jmax (f.tailScore, 0.80f * f.structurePersistence),
                    juce::jlimit (0.0f, 1.0f, -f.decaySlope));
                out.releaseMs = { 400.0f, 800.0f,
                                  juce::jlimit (400.0f, 800.0f, 400.0f + relExtra) };

                // Threshold: very conservative; push lower when resonance energy
                // is high.  TailSafe kThreshDb = -50 dB.
                const float thrAdj = -12.0f * f.resonanceBandEnergy;
                out.thresholdDb = { -65.0f, -45.0f,
                                    juce::jlimit (-65.0f, -45.0f, -50.0f + thrAdj) };

                // High-band gain: minimal cuts only — tails carry harmonic shimmer
                // and overtone wash that must be preserved.
                // When flatnessDelta < 0 (spectrum consolidating into harmonics),
                // go lighter still (toward -1 dB); neutral otherwise.
                const float hbAdj = 1.5f * juce::jlimit (0.0f, 1.0f, -f.flatnessDelta);
                out.highBandGainDb = { -5.0f, -1.0f,
                                       juce::jlimit (-5.0f, -1.0f, -2.5f + hbAdj) };

                // Wet mix: lighter touch when tailScore is high — let the tail
                // breathe.  Pushing wet mix toward 1.0 in TailSafe still applies
                // a floor gain of kMinGainFloor (0.55 = -5.2 dB), but at full mix
                // there is no additional safety margin; stay conservative.
                out.wetMix = { 0.40f, 0.75f,
                               juce::jlimit (0.40f, 0.75f, 0.70f - 0.25f * f.tailScore) };
                break;
            }

            // ── Balanced (and fallback) ───────────────────────────────────────
            case ProcessingMode::Balanced:
            default:
            {
                // Release: moderate; extend slightly when transient density is
                // non-trivial so note-body sustain is not prematurely gated.
                // BalancedBackend kReleaseMs = 150 ms.
                const float relExtra = 80.0f * f.transientDensity;
                out.releaseMs = { 100.0f, 200.0f,
                                  juce::jlimit (100.0f, 200.0f, 120.0f + relExtra) };

                // Threshold: more conservative when resonance energy is high.
                // BalancedBackend kThreshDb = -42 dB.
                const float thrAdj = -8.0f * f.resonanceBandEnergy;
                out.thresholdDb = { -50.0f, -35.0f,
                                    juce::jlimit (-50.0f, -35.0f, -42.0f + thrAdj) };

                // High-band gain: scales with hissLevel — more cut when the HF
                // noise floor is elevated, minimal cut when HF content is tonal.
                const float hbAdj = -5.0f * smoothstep (0.05f, 0.20f, f.hissLevel);
                out.highBandGainDb = { -8.0f, -3.0f,
                                       juce::jlimit (-8.0f, -3.0f, -3.0f + hbAdj) };

                // Wet mix: scale up moderately when hissLevel warrants more processing.
                // Balanced should remain a blended utility mode, not a pure denoiser.
                const float wetT = smoothstep (0.05f, 0.20f, f.hissLevel);
                out.wetMix = { 0.50f, 0.78f, 0.58f + 0.20f * wetT };
                break;
            }
        }
    }

    // ── Static helpers ────────────────────────────────────────────────────────

    /// Cubic smoothstep: maps x from [edge0, edge1] → [0, 1], clamped.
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
};
