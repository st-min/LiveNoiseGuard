#pragma once
#include <JuceHeader.h>
#include "PluginProcessor.h"

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

inline juce::String processingModeName (ProcessingMode m)
{
    switch (m)
    {
        case ProcessingMode::Bypass:      return "Bypass";
        case ProcessingMode::PegBaseline: return "PEG Baseline";
        case ProcessingMode::HumSafe:     return "Hum-safe";
        case ProcessingMode::HissSafe:    return "Hiss-safe";
        case ProcessingMode::TailSafe:    return "Tail-safe";
        case ProcessingMode::Balanced:    return "Balanced";
        default:                          return "?";
    }
}

inline float logMapX (float x0, float w, double sr, int fftSize, int bin)
{
    const double f     = (double) bin * sr / (double) fftSize;
    const double fmin  = 20.0, fmax = sr * 0.5;
    const double lfmin = std::log10 (fmin), lfmax = std::log10 (fmax);
    const double lf    = std::log10 (juce::jlimit (fmin, fmax, f));
    return x0 + (float) ((lf - lfmin) / (lfmax - lfmin) * (double) w);
}

// ─────────────────────────────────────────────────────────────────────────────
// DesignTokens  — shared colour, typography, and geometry constants
// ─────────────────────────────────────────────────────────────────────────────

namespace DesignTokens
{
    // Backgrounds — deep near-black, barely-tinted cool
    static constexpr uint32_t BG_DEEP       = 0xFF08080F;
    static constexpr uint32_t BG_PANEL      = 0xFF0E0E18;
    static constexpr uint32_t BG_RAISED     = 0xFF141422;
    static constexpr uint32_t BG_OVERLAY    = 0xF00C0C16;
    static constexpr uint32_t BG_GLASS      = 0xFF18182C;

    // Borders — minimal, translucent-feeling
    static constexpr uint32_t BORDER_SUBTLE = 0xFF1C1C34;
    static constexpr uint32_t BORDER_ACTIVE = 0xFF2A2A4A;
    static constexpr uint32_t BORDER_GLASS  = 0x20FFFFFF;

    // Text
    static constexpr uint32_t TEXT_PRIMARY   = 0xFFEAEAF4;
    static constexpr uint32_t TEXT_SECONDARY = 0xFF7878A0;
    static constexpr uint32_t TEXT_TERTIARY  = 0xFF444466;
    static constexpr uint32_t TEXT_DISABLED  = 0xFF282840;

    // Preserve — vivid blue ("your sound is safe here")
    static constexpr uint32_t PRESERVE_STRONG = 0xFF4DAAF0;
    static constexpr uint32_t PRESERVE_MID    = 0xFF3080C0;
    static constexpr uint32_t PRESERVE_DIM    = 0xFF1A4870;

    // Caution — warm amber ("at risk, not yet dangerous")
    static constexpr uint32_t CAUTION_STRONG  = 0xFFE8A020;
    static constexpr uint32_t CAUTION_MID     = 0xFFB07820;

    // Warn — red-orange ("do not over-clean")
    static constexpr uint32_t WARN_STRONG     = 0xFFFF4422;
    static constexpr uint32_t WARN_MID        = 0xFFCC3300;
    static constexpr uint32_t WARN_TEXT       = 0xFFFF7744;
    static constexpr uint32_t WARN_BG         = 0xFF1C0800;
    static constexpr uint32_t WARN_DETAIL     = 0xFFBB6633;

    // Safe — green-teal ("preservation confirmed")
    static constexpr uint32_t SAFE_STRONG     = 0xFF40C070;
    static constexpr uint32_t SAFE_MID        = 0xFF2C5540;
    static constexpr uint32_t SAFE_DIM        = 0xFF142818;

    // Mode accent colours — one per ProcessingMode
    static constexpr uint32_t MODE_BYPASS     = 0xFF4A4A5A;
    static constexpr uint32_t MODE_PEG        = 0xFF5068AA;
    static constexpr uint32_t MODE_HUMSAFE    = 0xFFBB8833;
    static constexpr uint32_t MODE_HISSSAFE   = 0xFF4488CC;
    static constexpr uint32_t MODE_TAILSAFE   = 0xFF4DAAF0;
    static constexpr uint32_t MODE_BALANCED   = 0xFF7766BB;

    // Geometry
    static constexpr int GAUGE_H          = 12;
    static constexpr int LED_D            = 14;
    static constexpr int LED_GLOW         =  4;
    static constexpr int BTN_H            = 24;
    static constexpr int BTN_H_PRIMARY    = 28;
    static constexpr int SECTION_H        = 18;
    static constexpr int WARNING_H_ACTIVE   = 52;
    static constexpr int WARNING_H_INACTIVE = 24;
    static constexpr float RADIUS_LG      = 12.0f;
    static constexpr float RADIUS_MD      =  8.0f;
    static constexpr float RADIUS_SM      =  6.0f;

    // Spacing (multiples of 4)
    static constexpr int SP1 =  4;
    static constexpr int SP2 =  8;
    static constexpr int SP3 = 12;
    static constexpr int SP4 = 16;
    static constexpr int SP5 = 24;

    // Glass helper — draws a subtle glass panel (fill + top-edge highlight + border)
    static inline void paintGlassPanel (juce::Graphics& g, juce::Rectangle<float> r,
                                        float radius = RADIUS_MD, float borderAlpha = 0.12f)
    {
        g.setColour (juce::Colour (BG_GLASS));
        g.fillRoundedRectangle (r, radius);
        // Top-edge highlight (subtle light strip)
        auto topStrip = r.withHeight (1.5f);
        g.setColour (juce::Colour (0x14FFFFFF));
        g.fillRoundedRectangle (topStrip, radius);
        // Border
        g.setColour (juce::Colours::white.withAlpha (borderAlpha));
        g.drawRoundedRectangle (r, radius, 0.75f);
    }

    // Glow line — thin luminous accent line at a given Y
    static inline void paintGlowLine (juce::Graphics& g, float x, float y, float w,
                                      juce::Colour colour, float thickness = 1.5f)
    {
        g.setColour (colour.withAlpha (0.06f));
        g.fillRect (juce::Rectangle<float> (x, y - 4.0f, w, 8.0f));
        g.setColour (colour.withAlpha (0.35f));
        g.fillRect (juce::Rectangle<float> (x, y - 0.5f, w, thickness));
    }
}

inline juce::Colour modeAccentColour (ProcessingMode m)
{
    switch (m)
    {
        case ProcessingMode::Bypass:      return juce::Colour (DesignTokens::MODE_BYPASS);
        case ProcessingMode::PegBaseline: return juce::Colour (DesignTokens::MODE_PEG);
        case ProcessingMode::HumSafe:     return juce::Colour (DesignTokens::MODE_HUMSAFE);
        case ProcessingMode::HissSafe:    return juce::Colour (DesignTokens::MODE_HISSSAFE);
        case ProcessingMode::TailSafe:    return juce::Colour (DesignTokens::MODE_TAILSAFE);
        case ProcessingMode::Balanced:    return juce::Colour (DesignTokens::MODE_BALANCED);
        default:                          return juce::Colour (DesignTokens::MODE_BYPASS);
    }
}

inline bool overCleanHasReason (const RecommendationState& rec,
                                OverCleanWarning bit) noexcept
{
    return hasWarning (rec.overCleanReasons, bit);
}

inline int overCleanReasonCount (const RecommendationState& rec) noexcept
{
    int count = 0;
    if (overCleanHasReason (rec, OverCleanWarning::kTailAtRisk))        ++count;
    if (overCleanHasReason (rec, OverCleanWarning::kTransientAtRisk))   ++count;
    if (overCleanHasReason (rec, OverCleanWarning::kResonanceAtRisk))   ++count;
    if (overCleanHasReason (rec, OverCleanWarning::kLowHissContext))    ++count;
    if (overCleanHasReason (rec, OverCleanWarning::kFlatHfNoHissLevel)) ++count;
    if (overCleanHasReason (rec, OverCleanWarning::kHumBodyCollision))  ++count;
    return count;
}

inline bool overCleanShouldBeProminent (const RecommendationState& rec,
                                        ProcessingMode currentMode) noexcept
{
    if (!rec.valid || !rec.doNotOverClean)
        return false;

    const bool tailRisk  = overCleanHasReason (rec, OverCleanWarning::kTailAtRisk);
    const bool transRisk = overCleanHasReason (rec, OverCleanWarning::kTransientAtRisk);
    const bool resRisk   = overCleanHasReason (rec, OverCleanWarning::kResonanceAtRisk);
    const bool lowHiss   = overCleanHasReason (rec, OverCleanWarning::kLowHissContext);
    const bool flatHf    = overCleanHasReason (rec, OverCleanWarning::kFlatHfNoHissLevel);
    const bool humBody   = overCleanHasReason (rec, OverCleanWarning::kHumBodyCollision);

    // These combinations are direct "the current cleanup choice can damage musical
    // expression" cases. Single advisory reasons such as low hiss or tail risk
    // should not keep a red warning permanently pinned to the UI.
    if (humBody || (transRisk && resRisk))
        return true;

    const bool currentCanCutAir  = currentMode == ProcessingMode::HissSafe
                                || currentMode == ProcessingMode::PegBaseline;
    const bool currentCanCutBody = currentMode == ProcessingMode::HumSafe
                                || currentMode == ProcessingMode::PegBaseline;
    const bool currentCanCutTail = currentMode == ProcessingMode::HumSafe
                                || currentMode == ProcessingMode::HissSafe
                                || currentMode == ProcessingMode::PegBaseline;

    if (currentCanCutAir && (lowHiss || flatHf) && rec.confidence >= 0.25f)
        return true;

    if (currentCanCutBody && resRisk && rec.confidence >= 0.25f)
        return true;

    if (currentCanCutTail && tailRisk && (resRisk || transRisk) && rec.confidence >= 0.25f)
        return true;

    return false;
}

// ─────────────────────────────────────────────────────────────────────────────
// ProductLookAndFeel  — unified button / combobox / popup styling.
//
//  Applied via setLookAndFeel() on the root editor. Does not touch sliders,
//  tabs, or components that already have bespoke painted rendering.
// ─────────────────────────────────────────────────────────────────────────────

class ProductLookAndFeel : public juce::LookAndFeel_V4
{
public:
    ProductLookAndFeel()
    {
        // Buttons
        setColour (juce::TextButton::buttonColourId,   juce::Colour (DesignTokens::BG_RAISED));
        setColour (juce::TextButton::buttonOnColourId,  juce::Colour (DesignTokens::BORDER_ACTIVE));
        setColour (juce::TextButton::textColourOffId,  juce::Colour (DesignTokens::TEXT_PRIMARY));
        setColour (juce::TextButton::textColourOnId,   juce::Colour (DesignTokens::TEXT_PRIMARY));

        // ComboBox
        setColour (juce::ComboBox::backgroundColourId,      juce::Colour (DesignTokens::BG_RAISED));
        setColour (juce::ComboBox::textColourId,            juce::Colour (DesignTokens::TEXT_PRIMARY));
        setColour (juce::ComboBox::outlineColourId,         juce::Colour (DesignTokens::BORDER_SUBTLE));
        setColour (juce::ComboBox::focusedOutlineColourId,  juce::Colour (DesignTokens::BORDER_ACTIVE));
        setColour (juce::ComboBox::arrowColourId,           juce::Colour (DesignTokens::TEXT_SECONDARY));

        // PopupMenu
        setColour (juce::PopupMenu::backgroundColourId,
                   juce::Colour (DesignTokens::BG_RAISED));
        setColour (juce::PopupMenu::textColourId,
                   juce::Colour (DesignTokens::TEXT_PRIMARY));
        setColour (juce::PopupMenu::highlightedBackgroundColourId,
                   juce::Colour (DesignTokens::BORDER_ACTIVE));
        setColour (juce::PopupMenu::highlightedTextColourId,
                   juce::Colour (DesignTokens::TEXT_PRIMARY));

        // Tabs
        setColour (juce::TabbedButtonBar::tabOutlineColourId,   juce::Colour (DesignTokens::BORDER_SUBTLE));
        setColour (juce::TabbedButtonBar::tabTextColourId,      juce::Colour (DesignTokens::TEXT_SECONDARY));
        setColour (juce::TabbedButtonBar::frontTextColourId,    juce::Colour (DesignTokens::TEXT_PRIMARY));
        setColour (juce::TabbedButtonBar::frontOutlineColourId, juce::Colour (DesignTokens::BORDER_ACTIVE));
    }

    void drawButtonBackground (juce::Graphics& g,
                               juce::Button& button,
                               const juce::Colour& bgColour,
                               bool isHighlighted,
                               bool isDown) override
    {
        const auto r = button.getLocalBounds().toFloat().reduced (0.5f);
        juce::Colour fill = bgColour;
        if (isDown)             fill = fill.brighter (0.22f);
        else if (isHighlighted) fill = fill.brighter (0.12f);

        g.setColour (fill);
        g.fillRoundedRectangle (r, DesignTokens::RADIUS_SM);

        // Subtle top-edge light for depth
        if (button.isEnabled())
        {
            auto topEdge = r.withHeight (1.0f);
            g.setColour (juce::Colours::white.withAlpha (isDown ? 0.04f : 0.08f));
            g.fillRoundedRectangle (topEdge, DesignTokens::RADIUS_SM);
        }

        g.setColour (juce::Colours::white.withAlpha (isHighlighted ? 0.12f : 0.06f));
        g.drawRoundedRectangle (r, DesignTokens::RADIUS_SM, 0.75f);
    }

    void drawButtonText (juce::Graphics& g,
                         juce::TextButton& button,
                         bool /*isHighlighted*/,
                         bool /*isDown*/) override
    {
        const juce::Colour col = button.isEnabled()
            ? button.findColour (button.getToggleState()
                                 ? juce::TextButton::textColourOnId
                                 : juce::TextButton::textColourOffId)
            : juce::Colour (DesignTokens::TEXT_DISABLED);
        g.setFont (juce::Font (12.5f, juce::Font::bold));
        g.setColour (col);
        g.drawFittedText (button.getButtonText(),
                          button.getLocalBounds().reduced (6, 2),
                          juce::Justification::centred, 1, 0.9f);
    }

    void drawComboBox (juce::Graphics& g,
                       int w, int h,
                       bool /*isDown*/,
                       int arrowX, int arrowY, int arrowW, int arrowH,
                       juce::ComboBox& box) override
    {
        const auto r = juce::Rectangle<float> (0.5f, 0.5f, (float) w - 1.0f, (float) h - 1.0f);
        g.setColour (box.findColour (juce::ComboBox::backgroundColourId));
        g.fillRoundedRectangle (r, DesignTokens::RADIUS_SM);
        g.setColour (juce::Colours::white.withAlpha (0.06f));
        g.drawRoundedRectangle (r, DesignTokens::RADIUS_SM, 0.75f);

        const float ax = (float) arrowX + (float) arrowW * 0.5f;
        const float ay = (float) arrowY + (float) arrowH * 0.5f;
        juce::Path arrow;
        arrow.addTriangle (ax - 3.5f, ay - 1.5f, ax + 3.5f, ay - 1.5f, ax, ay + 2.5f);
        g.setColour (box.findColour (juce::ComboBox::arrowColourId));
        g.fillPath (arrow);
    }

    void drawPopupMenuItem (juce::Graphics& g,
                            const juce::Rectangle<int>& area,
                            bool  isSeparator,
                            bool  isActive,
                            bool  isHighlighted,
                            bool  /*isTicked*/,
                            bool  /*hasSubMenu*/,
                            const juce::String& text,
                            const juce::String& /*shortcutKeyText*/,
                            const juce::Drawable* /*icon*/,
                            const juce::Colour*   textColourToUse) override
    {
        if (isSeparator)
        {
            g.setColour (juce::Colour (DesignTokens::BORDER_SUBTLE));
            g.drawLine ((float) area.getX() + 4.0f,      (float) area.getCentreY(),
                        (float) area.getRight() - 4.0f,   (float) area.getCentreY(), 0.75f);
            return;
        }
        g.setColour (isHighlighted ? juce::Colour (DesignTokens::BORDER_ACTIVE)
                                   : juce::Colour (DesignTokens::BG_RAISED));
        g.fillRect (area);

        const juce::Colour tc = textColourToUse ? *textColourToUse
            : (isActive ? juce::Colour (DesignTokens::TEXT_PRIMARY)
                        : juce::Colour (DesignTokens::TEXT_DISABLED));
        g.setFont (juce::Font (13.0f));
        g.setColour (tc);
        g.drawFittedText (text, area.reduced (6, 0), juce::Justification::centredLeft, 1);
    }

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (ProductLookAndFeel)
};

// ─────────────────────────────────────────────────────────────────────────────
// SpectrumComponent  — log-frequency spectrum with noise profile + PEG overlay
// ─────────────────────────────────────────────────────────────────────────────

class SpectrumComponent : public juce::Component, private juce::Timer
{
public:
    explicit SpectrumComponent (AmpReturnNoiseFixAudioProcessor& p) : proc (p)
    {
        setOpaque (true);
        peakDb.assign (AmpReturnNoiseFixAudioProcessor::kFftSize / 2, -120.0f);
        startTimerHz (30);
    }

    void paint (juce::Graphics& g) override { drawSpectrum (g); }

private:
    void drawSpectrum (juce::Graphics& g)
    {
        g.fillAll (juce::Colour (DesignTokens::BG_DEEP));

        auto bounds = getLocalBounds().reduced (8);
        const auto legendStrip = bounds.removeFromBottom (16);
        auto r = bounds;
        const float x0 = (float) r.getX(), y0 = (float) r.getY();
        const float w  = (float) r.getWidth(), h = (float) r.getHeight();

        g.setColour (juce::Colours::dimgrey);
        for (int d = -120; d <= 0; d += 10)
        {
            const float y = juce::jmap ((float) d, -120.0f, 10.0f, y0 + h, y0);
            g.drawLine (x0, y, x0 + w, y, d == 0 ? 1.5f : 0.5f);
            if (d % 20 == 0)
                g.drawText (juce::String (d) + " dB", (int) x0, (int) (y - 8), 50, 16,
                            juce::Justification::left);
        }

        const double sr   = proc.getSampleRate();
        const int    fftN = AmpReturnNoiseFixAudioProcessor::kFftSize;
        const int    freqMarks[] = { 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000 };
        for (int f : freqMarks)
        {
            if (f >= sr * 0.5) break;
            const double lfmin = std::log10 (20.0), lfmax = std::log10 (sr * 0.5);
            const float  X     = (float) (x0 + (std::log10 (f) - lfmin) / (lfmax - lfmin) * w);
            g.drawLine (X, y0, X, y0 + h, (f == 1000) ? 1.2f : 0.5f);
            g.drawText (juce::String (f >= 1000 ? (f / 1000.0f) : (float) f)
                            + (f >= 1000 ? " kHz" : " Hz"),
                        (int) (X - 20), (int) (y0 + h - 18), 40, 16, juce::Justification::centred);
        }

        if (!proc.spectrumReady.load())
        {
            g.setColour (juce::Colours::grey);
            g.drawFittedText ("no spectrum yet", r, juce::Justification::centred, 1);
            return;
        }

        const int    N     = AmpReturnNoiseFixAudioProcessor::kFftSize / 2;
        const float* magDb = proc.spectrumFifo.getReadPointer (0);
        auto mapY = [y0, h] (float dB) { return juce::jmap (dB, -120.0f, 10.0f, y0 + h, y0); };

        juce::Path live, peak;
        live.preallocateSpace (N * 3);
        peak.preallocateSpace (N * 3);

        live.startNewSubPath (logMapX (x0, w, sr, fftN, 0), mapY (magDb[0]));
        peak.startNewSubPath (logMapX (x0, w, sr, fftN, 0), mapY (peakDb[0]));

        for (int k = 1; k < N; ++k)
        {
            const float X = logMapX (x0, w, sr, fftN, k);
            peakDb[k] = juce::jmax (peakDb[k], magDb[k]);
            peakDb[k] -= 0.02f;
            live.lineTo (X, mapY (magDb[k]));
            peak.lineTo (X, mapY (peakDb[k]));
        }

        g.setColour (juce::Colours::white);
        g.strokePath (live, juce::PathStrokeType (1.2f));
        g.setColour (juce::Colours::magenta);
        g.strokePath (peak, juce::PathStrokeType (0.8f));

        if (proc.hasNoiseProfile.load())
        {
            g.setColour (juce::Colours::yellow);
            juce::Path np;
            np.preallocateSpace (N * 3);
            auto gainToDb = [] (float g) { return juce::Decibels::gainToDecibels (g + 1.0e-9f); };
            np.startNewSubPath (logMapX (x0, w, sr, fftN, 0), mapY (gainToDb (proc.noiseProfile[0])));
            for (int k = 1; k < N; ++k)
                np.lineTo (logMapX (x0, w, sr, fftN, k), mapY (gainToDb (proc.noiseProfile[k])));
            g.strokePath (np, juce::PathStrokeType (1.0f));
        }

        if (proc.pegDebugValid.load())
        {
            const int    B   = AmpReturnNoiseFixAudioProcessor::kPegNumBands;
            const int    Nb  = N;
            const double nyq = sr * 0.5;
            const double edgesHz[B + 1] = { 30.0, 80.0, 200.0, 500.0, 1160.0,
                                             4560.0, 10000.0, 17000.0, nyq };

            auto bandCenterBin = [&] (int b)
            {
                double fc = std::sqrt (edgesHz[b] * edgesHz[b + 1]);
                fc = juce::jlimit (0.0, nyq, fc);
                return juce::jlimit (0, Nb - 1, (int) std::round (fc / nyq * (double) Nb));
            };

            g.setColour (juce::Colours::orange);
            for (int b = 0; b < B; ++b)
            {
                const float X   = logMapX (x0, w, sr, fftN, bandCenterBin (b));
                const float yNf = mapY (proc.pegBandNoise[b]);
                g.drawLine (X, yNf, X, yNf - 8.0f, 1.5f);
            }
            g.setColour (juce::Colours::cyan);
            for (int b = 0; b < B; ++b)
            {
                const float X  = logMapX (x0, w, sr, fftN, bandCenterBin (b));
                const float yE = mapY (proc.pegBandEnergy[b]);
                g.fillEllipse (X - 2.0f, yE - 2.0f, 4.0f, 4.0f);
            }
            g.setColour (juce::Colours::red);
            for (int b = 0; b < B; ++b)
            {
                const float X    = logMapX (x0, w, sr, fftN, bandCenterBin (b));
                const float norm = juce::jlimit (0.0f, 1.0f,
                                                 juce::Decibels::decibelsToGain (proc.pegBandGain[b]));
                const float barH = norm * (h * 0.35f);
                g.fillRect (X - 3.0f, y0 + h - barH, 6.0f, barH);
            }
        }

        // ── Legend strip ──────────────────────────────────────────────────────
        g.setColour (juce::Colour (DesignTokens::BG_PANEL).withAlpha (0.85f));
        g.fillRect (legendStrip);

        const float ledR = 3.0f;
        int lx = legendStrip.getX() + 8;
        const int   lyCentre = legendStrip.getCentreY();

        auto drawLegendItem = [&] (juce::Colour c, const juce::String& label)
        {
            g.setColour (c);
            g.fillEllipse ((float) lx, (float) lyCentre - ledR, ledR * 2.0f, ledR * 2.0f);
            g.setColour (juce::Colour (DesignTokens::TEXT_SECONDARY));
            g.setFont (juce::Font (10.0f));
            g.drawText (label, lx + 9, legendStrip.getY(), 36, legendStrip.getHeight(),
                        juce::Justification::centredLeft);
            lx += 46;
        };

        drawLegendItem (juce::Colours::white,   "live");
        drawLegendItem (juce::Colours::magenta, "peak");
        if (proc.hasNoiseProfile.load())
            drawLegendItem (juce::Colours::yellow, "profile");
        if (proc.pegDebugValid.load())
            drawLegendItem (juce::Colour (0xFFFF8800), "PEG");
    }

    void timerCallback() override { repaint(); }

    AmpReturnNoiseFixAudioProcessor& proc;
    std::vector<float> peakDb;
};

// ─────────────────────────────────────────────────────────────────────────────
// ParamRowComponent  — one slider row bound to an APVTS parameter.
//
//  Line 1: name (left)               current value + unit (right)
//  Line 2: horizontal slider
//  Line 3: suggestion hint
// ─────────────────────────────────────────────────────────────────────────────

class ParamRowComponent : public juce::Component
{
public:
    ParamRowComponent (juce::AudioProcessorValueTreeState& apvts,
                       const char* paramId,
                       const char* displayName,
                       const char* unit,
                       int         decimalPlaces = 0,
                       float       displayScale  = 1.0f)
        : paramId_ (paramId), displayName_ (displayName),
          unit_ (unit), decimals_ (decimalPlaces), displayScale_ (displayScale)
    {
        slider_.setSliderStyle (juce::Slider::LinearHorizontal);
        slider_.setTextBoxStyle (juce::Slider::NoTextBox, true, 0, 0);
        slider_.setColour (juce::Slider::trackColourId,      juce::Colour (0xFF3A3A6A));
        slider_.setColour (juce::Slider::thumbColourId,      juce::Colour (0xFF88AAEE));
        slider_.setColour (juce::Slider::backgroundColourId, juce::Colour (0xFF222233));
        addAndMakeVisible (slider_);

        attachment_ = std::make_unique<juce::SliderParameterAttachment> (
            *apvts.getParameter (paramId), slider_, nullptr);

        nameLbl_.setText (displayName, juce::dontSendNotification);
        nameLbl_.setFont (juce::Font (12.0f, juce::Font::bold));
        nameLbl_.setColour (juce::Label::textColourId, juce::Colour (0xFFCCCCDD));
        addAndMakeVisible (nameLbl_);

        valueLbl_.setFont (juce::Font (11.5f));
        valueLbl_.setColour (juce::Label::textColourId, juce::Colour (0xFF88BBFF));
        valueLbl_.setJustificationType (juce::Justification::centredRight);
        addAndMakeVisible (valueLbl_);

        hintTarget_.setFont (juce::Font (11.0f));
        hintTarget_.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::TEXT_SECONDARY));
        addAndMakeVisible (hintTarget_);

        hintRange_.setFont (juce::Font (11.0f));
        hintRange_.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::TEXT_TERTIARY));
        hintRange_.setJustificationType (juce::Justification::centredRight);
        addAndMakeVisible (hintRange_);

        slider_.onValueChange = [this] { updateValueLabel(); };
        updateValueLabel();
    }

    void resized() override
    {
        auto r = getLocalBounds().reduced (2, 1);
        auto top = r.removeFromTop (17);
        nameLbl_ .setBounds (top.removeFromLeft (top.getWidth() * 2 / 3));
        valueLbl_.setBounds (top);
        slider_.setBounds (r.removeFromTop (18));
        auto hintRow = r.removeFromTop (14);
        hintTarget_.setBounds (hintRow.removeFromLeft (hintRow.getWidth() / 2));
        hintRange_ .setBounds (hintRow);
    }

    // Called from the editor timer — pushes new suggestion text and enabled state.
    void updateSuggestion (const ParameterSuggestion& sugg, bool applicable)
    {
        applicable_ = applicable;
        slider_.setEnabled (applicable);

        const juce::Colour nameColour = applicable ? juce::Colour (0xFFCCCCDD)
                                                   : juce::Colour (0xFF444455);
        nameLbl_.setColour  (juce::Label::textColourId, nameColour);
        valueLbl_.setColour (juce::Label::textColourId,
                             applicable ? juce::Colour (0xFF88BBFF) : juce::Colour (0xFF444455));

        if (!applicable)
        {
            hintTarget_.setText ("N/A", juce::dontSendNotification);
            hintTarget_.setColour (juce::Label::textColourId, juce::Colour (0xFF393948));
            hintRange_ .setText ("", juce::dontSendNotification);
        }
        else if (sugg.lo != 0.0f || sugg.hi != 0.0f || sugg.suggested != 0.0f)
        {
            const juce::String u = unit_.isEmpty() ? "" : " " + unit_;
            hintTarget_.setText ("Target " + fmt (sugg.suggested * displayScale_) + u,
                                 juce::dontSendNotification);
            hintTarget_.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::PRESERVE_STRONG));
            hintRange_ .setText (fmt (sugg.lo * displayScale_) + "\xe2\x80\x93"
                                 + fmt (sugg.hi * displayScale_) + u,
                                 juce::dontSendNotification);
            hintRange_ .setColour (juce::Label::textColourId, juce::Colour (DesignTokens::TEXT_TERTIARY));
        }
        else
        {
            hintTarget_.setText ("Awaiting", juce::dontSendNotification);
            hintTarget_.setColour (juce::Label::textColourId, juce::Colour (0xFF444455));
            hintRange_ .setText ("", juce::dontSendNotification);
        }
        updateValueLabel();
    }

    float suggestedValue() const noexcept { return sugg_.suggested; }
    bool  applicable()     const noexcept { return applicable_; }

    // Store the most recent suggestion so Apply Suggested can read it.
    void storeSuggestion (const ParameterSuggestion& s) { sugg_ = s; }

private:
    void updateValueLabel()
    {
        const auto val = (float) slider_.getValue() * displayScale_;
        const juce::String unitSuffix = unit_.isEmpty() ? "" : " " + unit_;
        valueLbl_.setText (fmt (val) + unitSuffix, juce::dontSendNotification);
    }

    juce::String fmt (float v) const
    {
        if (decimals_ == 0) return juce::String ((int) std::round (v));
        return juce::String (v, decimals_);
    }

    juce::String paramId_, displayName_, unit_;
    int          decimals_;
    float        displayScale_ = 1.0f;
    bool         applicable_ = true;
    ParameterSuggestion sugg_;

    juce::Label  nameLbl_, valueLbl_, hintTarget_, hintRange_;
    juce::Slider slider_;
    std::unique_ptr<juce::SliderParameterAttachment> attachment_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (ParamRowComponent)
};

// ─────────────────────────────────────────────────────────────────────────────
// Per-mode applicability helpers + defaults
// ─────────────────────────────────────────────────────────────────────────────

inline bool isReleaseApplicable  (ProcessingMode m) noexcept
{
    return m == ProcessingMode::HissSafe || m == ProcessingMode::TailSafe || m == ProcessingMode::Balanced;
}
inline bool isThresholdApplicable (ProcessingMode m) noexcept
{
    return m == ProcessingMode::HissSafe || m == ProcessingMode::TailSafe || m == ProcessingMode::Balanced;
}
inline bool isHighBandApplicable  (ProcessingMode m) noexcept
{
    return m == ProcessingMode::HumSafe || m == ProcessingMode::HissSafe;
}
inline bool isWetMixApplicable    (ProcessingMode m) noexcept
{
    return m == ProcessingMode::HumSafe  || m == ProcessingMode::HissSafe
        || m == ProcessingMode::TailSafe || m == ProcessingMode::Balanced;
}

struct ModeDefaultParams { float releaseMs, thresholdDb, highBandGainDb, wetMix; };

inline ModeDefaultParams getModeDefaults (ProcessingMode mode) noexcept
{
    switch (mode)
    {
        case ProcessingMode::HumSafe:  return { 0.0f,   0.0f,  -20.0f, 0.85f };
        case ProcessingMode::HissSafe: return { 90.0f, -38.0f, -10.5f, 0.85f };
        case ProcessingMode::TailSafe: return { 500.0f,-50.0f,  -2.5f, 0.70f };
        case ProcessingMode::Balanced: return { 150.0f,-42.0f,  -3.0f, 0.70f };
        default:                       return { 150.0f,-42.0f,  -3.0f, 0.70f };
    }
}

inline void applyModeDefaultsToApvts (juce::AudioProcessorValueTreeState& apvts,
                                      ProcessingMode mode)
{
    const auto def = getModeDefaults (mode);
    auto setParam = [&] (const char* id, float val, bool ok) {
        if (!ok) return;
        if (auto* param = apvts.getParameter (id))
            param->setValueNotifyingHost (param->convertTo0to1 (val));
    };
    setParam ("releaseMs",      def.releaseMs,      isReleaseApplicable   (mode));
    setParam ("thresholdDb",    def.thresholdDb,    isThresholdApplicable (mode));
    setParam ("highBandGainDb", def.highBandGainDb, isHighBandApplicable  (mode));
    setParam ("wetMix",         def.wetMix,         isWetMixApplicable    (mode));
}

// Shared mode-application helper — single call site for all UI-initiated mode changes.
// GlobalHeaderComponent::applySelectedMode() and RecommendationActionPanel both route here.
inline void applyProcessingModeSelection (AmpReturnNoiseFixAudioProcessor& proc,
                                          ProcessingMode mode)
{
    proc.currentMode.store (static_cast<int> (mode));
    applyModeDefaultsToApvts (proc.apvts, mode);
}

// ─────────────────────────────────────────────────────────────────────────────
// SectionHeaderComponent  — bold cluster label with trailing hairline rule
// ─────────────────────────────────────────────────────────────────────────────

class SectionHeaderComponent : public juce::Component
{
public:
    explicit SectionHeaderComponent (const juce::String& title) : title_ (title) {}

    void setTitle (const juce::String& t) { title_ = t; repaint(); }

    void paint (juce::Graphics& g) override
    {
        g.setFont (juce::Font (12.0f, juce::Font::bold));
        g.setColour (juce::Colour (DesignTokens::TEXT_SECONDARY));
        const int textW = (int) g.getCurrentFont().getStringWidthFloat (title_) + 8;
        g.drawText (title_, 0, 0, textW, getHeight(), juce::Justification::centredLeft);
        const float lineY = (float) getHeight() * 0.5f;
        g.setColour (juce::Colour (DesignTokens::BORDER_SUBTLE));
        g.drawLine ((float) textW + 4.0f, lineY, (float) getWidth(), lineY, 1.0f);
    }

private:
    juce::String title_;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (SectionHeaderComponent)
};

// ─────────────────────────────────────────────────────────────────────────────
// ModeStripComponent  — direct one-click mode selector
//
//  Six pill buttons: Bypass / PEG / Hum / Hiss / Tail / Balanced.
//  Active mode: filled with its accent colour.
//  Recommended-but-not-active mode: accent-coloured outline (1.5 px).
//  Click fires onModeSelected immediately — no cycling.
// ─────────────────────────────────────────────────────────────────────────────

class ModeStripComponent : public juce::Component
{
public:
    ModeStripComponent() = default;

    std::function<void (ProcessingMode)> onModeSelected;

    void setState (ProcessingMode current,
                   bool           recValid,
                   ProcessingMode recommended,
                   float          confidence)
    {
        currentMode   = current;
        recIsValid    = recValid;
        recMode       = recommended;
        recConfidence = confidence;
        repaint();
    }

    void paint (juce::Graphics& g) override
    {
        for (int i = 0; i < kNumModes; ++i)
        {
            const auto mode     = modeAt (i);
            const auto pill     = pillBounds (i);
            const bool isActive = (mode == currentMode);
            const bool isRec    = recIsValid && (mode == recMode) && !isActive;
            const auto accent   = modeAccentColour (mode);

            if (isActive)
            {
                g.setColour (accent);
                g.fillRoundedRectangle (pill, 4.0f);
                g.setColour (juce::Colour (DesignTokens::TEXT_PRIMARY));
            }
            else
            {
                g.setColour (juce::Colour (DesignTokens::BG_RAISED));
                g.fillRoundedRectangle (pill, 4.0f);
                g.setColour (isRec ? accent.withAlpha (0.9f)
                                   : juce::Colour (DesignTokens::BORDER_SUBTLE));
                g.drawRoundedRectangle (pill, 4.0f, isRec ? 1.5f : 1.0f);
                g.setColour (isRec ? accent.brighter (0.2f)
                                   : juce::Colour (DesignTokens::TEXT_SECONDARY));
            }

            g.setFont (juce::Font (11.0f, isActive ? juce::Font::bold : juce::Font::plain));
            g.drawFittedText (modeShortLabel (mode),
                              pill.toNearestInt().reduced (2, 0),
                              juce::Justification::centred, 1);
        }
    }

    void mouseUp (const juce::MouseEvent& e) override
    {
        for (int i = 0; i < kNumModes; ++i)
        {
            if (pillBounds (i).toNearestInt().contains (e.getPosition()))
            {
                if (onModeSelected)
                    onModeSelected (modeAt (i));
                return;
            }
        }
    }

private:
    static constexpr int kNumModes = 6;

    ProcessingMode currentMode   = ProcessingMode::Bypass;
    ProcessingMode recMode       = ProcessingMode::Bypass;
    bool           recIsValid    = false;
    float          recConfidence = 0.0f;

    static ProcessingMode modeAt (int i) noexcept
    {
        static const ProcessingMode kModes[] = {
            ProcessingMode::Bypass,      ProcessingMode::PegBaseline,
            ProcessingMode::HumSafe,     ProcessingMode::HissSafe,
            ProcessingMode::TailSafe,    ProcessingMode::Balanced
        };
        return kModes[i];
    }

    static juce::String modeShortLabel (ProcessingMode m)
    {
        switch (m)
        {
            case ProcessingMode::Bypass:      return "Bypass";
            case ProcessingMode::PegBaseline: return "PEG";
            case ProcessingMode::HumSafe:     return "Hum";
            case ProcessingMode::HissSafe:    return "Hiss";
            case ProcessingMode::TailSafe:    return "Tail";
            case ProcessingMode::Balanced:    return "Balanced";
            default:                          return "?";
        }
    }

    juce::Rectangle<float> pillBounds (int i) const
    {
        const float bw = (float) getWidth() / kNumModes;
        return { bw * i + 1.5f, 1.5f, bw - 3.0f, (float) getHeight() - 3.0f };
    }

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (ModeStripComponent)
};

// ─────────────────────────────────────────────────────────────────────────────
// GlobalHeaderComponent  — compact header strip above the tabs.
//
//  Row 1: Mode selector | -> Rec: [mode] (conf%) | [!] over-clean badge
//  Row 2: warning detail (shown only when warnings are active)
// ─────────────────────────────────────────────────────────────────────────────

class GlobalHeaderComponent : public juce::Component
{
public:
    explicit GlobalHeaderComponent (AmpReturnNoiseFixAudioProcessor& p) : proc (p)
    {
        // Mode selector (hidden; kept for state-tracking — modeStrip is the primary control)
        lblModeTitle.setText ("Mode:", juce::dontSendNotification);
        lblModeTitle.setColour (juce::Label::textColourId, juce::Colour (0xFFAAAAAA));
        addAndMakeVisible (lblModeTitle);

        using PM = ProcessingMode;
        modeSelect.addItem ("Bypass",       static_cast<int> (PM::Bypass)      + 1);
        modeSelect.addItem ("PEG Baseline", static_cast<int> (PM::PegBaseline) + 1);
        modeSelect.addItem ("Hum-safe",     static_cast<int> (PM::HumSafe)     + 1);
        modeSelect.addItem ("Hiss-safe",    static_cast<int> (PM::HissSafe)    + 1);
        modeSelect.addItem ("Tail-safe",    static_cast<int> (PM::TailSafe)    + 1);
        modeSelect.addItem ("Balanced",     static_cast<int> (PM::Balanced)    + 1);
        modeSelect.setSelectedId (static_cast<int> (PM::Bypass) + 1, juce::dontSendNotification);
        modeSelect.onChange = [this] {
            applySelectedMode (static_cast<ProcessingMode> (modeSelect.getSelectedId() - 1));
        };
        addAndMakeVisible (modeSelect);
        modeSelect.setVisible (false);

        // Direct mode strip — one-click mode selection
        addAndMakeVisible (modeStrip);
        modeStrip.onModeSelected = [this] (ProcessingMode m) { applySelectedMode (m); };

        // Recommendation display
        lblRecArrow.setText ("\xe2\x86\x92", juce::dontSendNotification);  // →
        lblRecArrow.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::TEXT_SECONDARY));
        addAndMakeVisible (lblRecArrow);

        lblRecLabel.setText ("Rec:", juce::dontSendNotification);
        lblRecLabel.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::TEXT_SECONDARY));
        addAndMakeVisible (lblRecLabel);

        lblRecMode.setText ("--", juce::dontSendNotification);
        lblRecMode.setFont (juce::Font (13.5f, juce::Font::bold));
        lblRecMode.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::SAFE_STRONG));
        addAndMakeVisible (lblRecMode);

        lblConfidence.setText ("", juce::dontSendNotification);
        lblConfidence.setFont (juce::Font (12.0f));
        lblConfidence.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::PRESERVE_MID));
        addAndMakeVisible (lblConfidence);

        // Warning badge (row 1 right side)
        lblWarningBadge.setText ("", juce::dontSendNotification);
        lblWarningBadge.setFont (juce::Font (12.0f, juce::Font::bold));
        lblWarningBadge.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::CAUTION_STRONG));
        lblWarningBadge.setJustificationType (juce::Justification::centredRight);
        addAndMakeVisible (lblWarningBadge);

        // Warning detail (row 2, dimmed)
        lblWarningDetail.setText ("", juce::dontSendNotification);
        lblWarningDetail.setFont (juce::Font (11.0f));
        lblWarningDetail.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::CAUTION_MID));
        addAndMakeVisible (lblWarningDetail);

        // Routing selector
        lblRoutingTitle.setText ("In:", juce::dontSendNotification);
        lblRoutingTitle.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::TEXT_SECONDARY));
        addAndMakeVisible (lblRoutingTitle);

        routingCombo.addItem ("Auto",       1);
        routingCombo.addItem ("Stereo",     2);
        routingCombo.addItem ("Mono L>LR",  3);
        routingCombo.addItem ("Mono R>LR",  4);
        routingCombo.addItem ("Sum>Mono",   5);
        addAndMakeVisible (routingCombo);
        // Attach after items are added so sendInitialUpdate() can set selection correctly.
        routingAttachment = std::make_unique<juce::ComboBoxParameterAttachment> (
            *proc.apvts.getParameter ("routingMode"), routingCombo, nullptr);

        lblRoutingStatus.setFont (juce::Font (11.0f));
        lblRoutingStatus.setColour (juce::Label::textColourId, juce::Colour (0xFF6699BB));
        addAndMakeVisible (lblRoutingStatus);
    }

    void resized() override
    {
        auto r = getLocalBounds().reduced (10, 3);

        // Row 1 — mode strip + rec label + routing + warning badge
        auto row1 = r.removeFromTop (26);
        lblModeTitle.setBounds (row1.removeFromLeft (40));
        modeStrip   .setBounds (row1.removeFromLeft (334));
        row1.removeFromLeft (8);
        lblRecArrow  .setBounds (row1.removeFromLeft (20));
        lblRecLabel  .setBounds (row1.removeFromLeft (32));
        lblRecMode   .setBounds (row1.removeFromLeft (96));
        lblConfidence.setBounds (row1.removeFromLeft (52));
        row1.removeFromLeft (6);
        lblRoutingTitle.setBounds (row1.removeFromLeft (24));
        routingCombo   .setBounds (row1.removeFromLeft (88));
        row1.removeFromLeft (4);
        lblRoutingStatus.setBounds (row1.removeFromLeft (56));
        lblWarningBadge.setBounds (row1);

        r.removeFromTop (2);

        // Row 2 — warning detail
        lblWarningDetail.setBounds (r.removeFromTop (14));
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (DesignTokens::BG_DEEP));
        g.setColour (juce::Colour (DesignTokens::BORDER_SUBTLE));
        g.drawLine (0.0f, (float) getHeight() - 1.0f, (float) getWidth(), (float) getHeight() - 1.0f, 1.0f);
    }

    // Called from the editor timer (~12 Hz).
    void update()
    {
        // Sync mode selector (hidden) and strip from processor
        const int procMode = proc.currentMode.load();
        if (modeSelect.getSelectedId() != procMode + 1)
            modeSelect.setSelectedId (procMode + 1, juce::dontSendNotification);

        const auto& rec = proc.getRecommendation();
        modeStrip.setState (static_cast<ProcessingMode> (procMode),
                            rec.valid, rec.recommendedMode, rec.confidence);

        if (rec.valid)
        {
            lblRecMode.setText (processingModeName (rec.recommendedMode), juce::dontSendNotification);

            const int confPct = (int) std::round (rec.confidence * 100.0f);
            lblConfidence.setText ("(" + juce::String (confPct) + "%)", juce::dontSendNotification);

            const juce::Colour recColour = rec.confidence > 0.70f ? juce::Colour (0xFF99DD44)
                                         : rec.confidence > 0.40f ? juce::Colour (0xFFDDCC22)
                                                                   : juce::Colour (0xFFDD6633);
            lblRecMode.setColour (juce::Label::textColourId, recColour);

            const auto currentMode = static_cast<ProcessingMode> (procMode);
            const bool prominentOverClean = overCleanShouldBeProminent (rec, currentMode);

            if (prominentOverClean)
            {
                lblWarningBadge.setText ("! Over-clean risk (" + juce::String (overCleanReasonCount (rec)) + ")",
                                         juce::dontSendNotification);

                juce::StringArray parts;
                if (hasWarning (rec.overCleanReasons, OverCleanWarning::kTailAtRisk))
                    parts.add ("tail at risk");
                if (hasWarning (rec.overCleanReasons, OverCleanWarning::kTransientAtRisk))
                    parts.add ("transients at risk");
                if (hasWarning (rec.overCleanReasons, OverCleanWarning::kResonanceAtRisk))
                    parts.add ("sustain/resonance at risk");
                if (hasWarning (rec.overCleanReasons, OverCleanWarning::kLowHissContext))
                    parts.add ("low hiss: avoid HF cut");
                if (hasWarning (rec.overCleanReasons, OverCleanWarning::kFlatHfNoHissLevel))
                    parts.add ("verify hiss before cutting air");
                if (hasWarning (rec.overCleanReasons, OverCleanWarning::kHumBodyCollision))
                    parts.add ("hum overlaps body");
                lblWarningDetail.setText (parts.joinIntoString (", "), juce::dontSendNotification);
            }
            else if (rec.doNotOverClean)
            {
                lblWarningBadge.setText  ("Preservation watch", juce::dontSendNotification);
                lblWarningDetail.setText ("", juce::dontSendNotification);
            }
            else
            {
                lblWarningBadge.setText  ("", juce::dontSendNotification);
                lblWarningDetail.setText ("", juce::dontSendNotification);
            }
        }
        else
        {
            lblRecMode    .setText ("--", juce::dontSendNotification);
            lblConfidence .setText ("",   juce::dontSendNotification);
            lblWarningBadge .setText ("", juce::dontSendNotification);
            lblWarningDetail.setText ("", juce::dontSendNotification);
        }

        // Routing status — visible only when Auto is the selected mode, so the user
        // can see whether the plugin is currently behaving as Stereo or mono-expanded.
        {
            const bool isAuto = (routingCombo.getSelectedItemIndex() == 0);
            if (isAuto)
            {
                const auto resolved = static_cast<RoutingMode> (proc.resolvedRoutingState.load());
                juce::String statusStr;
                switch (resolved)
                {
                    case RoutingMode::MonoL_LR: statusStr = "-> L>LR";   break;
                    case RoutingMode::MonoR_LR: statusStr = "-> R>LR";   break;
                    case RoutingMode::Stereo:   statusStr = "-> Stereo"; break;
                    default:                    statusStr = "";           break;
                }
                lblRoutingStatus.setText (statusStr, juce::dontSendNotification);
            }
            else
            {
                lblRoutingStatus.setText ("", juce::dontSendNotification);
            }
        }
    }

private:
    void applySelectedMode (ProcessingMode mode)
    {
        applyProcessingModeSelection (proc, mode);
    }

    AmpReturnNoiseFixAudioProcessor& proc;

    ModeStripComponent modeStrip;
    juce::Label        lblModeTitle;
    juce::ComboBox     modeSelect;           // hidden; kept for state sync
    juce::Label        lblRecArrow, lblRecLabel, lblRecMode, lblConfidence;

    juce::Label    lblRoutingTitle;
    juce::ComboBox routingCombo;
    juce::Label    lblRoutingStatus;
    std::unique_ptr<juce::ComboBoxParameterAttachment> routingAttachment;

    juce::Label    lblWarningBadge, lblWarningDetail;
};

// ─────────────────────────────────────────────────────────────────────────────
// RecommendationActionPanel  — explicit one-click recommendation action.
//
//  Shows recommended mode + confidence + Apply / Keep buttons.
//  Applying calls onApplyRecommended — same mode-change path as ModeStrip.
//  Keep calls onKeepCurrent — no-op, signals intentional choice.
//  Does not auto-switch modes. Does not apply parameter suggestions.
// ─────────────────────────────────────────────────────────────────────────────

class RecommendationActionPanel : public juce::Component
{
public:
    std::function<void (ProcessingMode)> onApplyRecommended;
    std::function<void()>                onKeepCurrent;

    RecommendationActionPanel()
    {
        lblTitle.setText ("Recommended", juce::dontSendNotification);
        lblTitle.setFont (juce::Font (11.0f, juce::Font::bold));
        lblTitle.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::TEXT_SECONDARY));
        addAndMakeVisible (lblTitle);

        lblModeConf.setFont (juce::Font (13.0f, juce::Font::bold));
        lblModeConf.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::TEXT_SECONDARY));
        addAndMakeVisible (lblModeConf);

        lblWarning.setFont (juce::Font (10.5f));
        lblWarning.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::CAUTION_STRONG));
        addAndMakeVisible (lblWarning);

        btnApply.setButtonText ("Apply");
        btnApply.setEnabled (false);
        btnApply.setColour (juce::TextButton::buttonColourId,  juce::Colour (DesignTokens::BG_RAISED));
        btnApply.setColour (juce::TextButton::textColourOffId, juce::Colour (DesignTokens::TEXT_PRIMARY));
        btnApply.onClick = [this] {
            if (onApplyRecommended && recValid)
                onApplyRecommended (recMode);
        };
        addAndMakeVisible (btnApply);

        btnKeep.setButtonText ("Keep");
        btnKeep.setEnabled (false);
        btnKeep.setColour (juce::TextButton::buttonColourId,  juce::Colour (DesignTokens::BG_RAISED));
        btnKeep.setColour (juce::TextButton::textColourOffId, juce::Colour (DesignTokens::TEXT_SECONDARY));
        btnKeep.onClick = [this] { if (onKeepCurrent) onKeepCurrent(); };
        addAndMakeVisible (btnKeep);
    }

    void setState (bool           valid,
                   ProcessingMode current,
                   ProcessingMode recommended,
                   float          confidence,
                   bool           doNotOverClean)
    {
        recValid = valid;
        recMode  = recommended;

        if (valid)
        {
            const bool aligned = (recommended == current);
            const juce::Colour confColour = confidence > 0.70f
                ? juce::Colour (DesignTokens::SAFE_STRONG)
                : confidence > 0.40f
                    ? juce::Colour (DesignTokens::CAUTION_STRONG)
                    : juce::Colour (DesignTokens::WARN_TEXT);
            const int confPct = (int) std::round (confidence * 100.0f);
            const juce::String confLabel = confidence > 0.70f ? "High"
                                         : confidence > 0.40f ? "Med" : "Low";
            lblModeConf.setText (modeShortLabel (recommended)
                                 + "  \xc2\xb7  " + confLabel + " " + juce::String (confPct) + "%",
                                 juce::dontSendNotification);
            lblModeConf.setColour (juce::Label::textColourId, confColour);

            if (aligned)
            {
                btnApply.setButtonText ("Mode Active");
                btnApply.setEnabled (false);
                btnApply.setColour (juce::TextButton::buttonColourId,
                                    juce::Colour (DesignTokens::SAFE_DIM));
            }
            else
            {
                btnApply.setButtonText ("Apply " + modeShortLabel (recommended));
                btnApply.setEnabled (true);
                btnApply.setColour (juce::TextButton::buttonColourId,
                                    modeAccentColour (recommended).withAlpha (0.75f));
            }
            btnKeep.setEnabled (true);
            lblWarning.setText (doNotOverClean ? "Do not over-clean" : "",
                                juce::dontSendNotification);
        }
        else
        {
            lblModeConf.setText ("--", juce::dontSendNotification);
            lblModeConf.setColour (juce::Label::textColourId,
                                   juce::Colour (DesignTokens::TEXT_DISABLED));
            btnApply.setButtonText ("Apply");
            btnApply.setEnabled (false);
            btnApply.setColour (juce::TextButton::buttonColourId,
                                juce::Colour (DesignTokens::BG_RAISED));
            btnKeep.setEnabled (false);
            lblWarning.setText ("", juce::dontSendNotification);
        }
    }

    void paint (juce::Graphics& g) override
    {
        const auto r = getLocalBounds().toFloat().reduced (0.5f);
        g.setColour (juce::Colour (DesignTokens::BG_RAISED));
        g.fillRoundedRectangle (r, 6.0f);
        g.setColour (juce::Colour (DesignTokens::BORDER_SUBTLE));
        g.drawRoundedRectangle (r, 6.0f, 0.75f);
    }

    void resized() override
    {
        auto r = getLocalBounds().reduced (8, 6);
        const int gap = 4;

        lblTitle.setBounds (r.removeFromTop (13));
        r.removeFromTop (gap);
        lblModeConf.setBounds (r.removeFromTop (18));
        r.removeFromTop (3);
        lblWarning.setBounds (r.removeFromTop (13));
        r.removeFromTop (gap);
        auto btnRow = r.removeFromTop (26);
        const int bW = (btnRow.getWidth() - gap) / 2;
        btnApply.setBounds (btnRow.removeFromLeft (bW));
        btnRow.removeFromLeft (gap);
        btnKeep.setBounds (btnRow);
    }

private:
    static juce::String modeShortLabel (ProcessingMode m)
    {
        switch (m)
        {
            case ProcessingMode::Bypass:      return "Bypass";
            case ProcessingMode::PegBaseline: return "PEG";
            case ProcessingMode::HumSafe:     return "Hum";
            case ProcessingMode::HissSafe:    return "Hiss";
            case ProcessingMode::TailSafe:    return "Tail";
            case ProcessingMode::Balanced:    return "Balanced";
            default:                          return "?";
        }
    }

    bool           recValid = false;
    ProcessingMode recMode  = ProcessingMode::Bypass;

    juce::Label      lblTitle, lblModeConf, lblWarning;
    juce::TextButton btnApply, btnKeep;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (RecommendationActionPanel)
};

// ─────────────────────────────────────────────────────────────────────────────
// SignalRisksPanel  — compact 5-LED risk indicator row for the right panel.
// ─────────────────────────────────────────────────────────────────────────────

class SignalRisksPanel : public juce::Component
{
public:
    SignalRisksPanel() = default;

    void setState (const RecommendationState& rec)
    {
        hum_    = rec.valid && rec.humRisk;
        hiss_   = rec.valid && rec.hissRisk;
        tail_   = rec.valid && rec.tailRisk;
        attack_ = rec.valid && rec.transientRisk;
        body_   = rec.valid && rec.resonanceRisk;
        repaint();
    }

    void paint (juce::Graphics& g) override
    {
        constexpr int n = 5;
        const float slotW = (float) getWidth() / (float) n;
        const float pH = 22.0f;
        const float pY = ((float) getHeight() - pH) * 0.5f;

        struct Slot { bool on; const char* label; };
        const Slot slots[n] = {
            { hum_,    "Hum"  },
            { hiss_,   "Hiss" },
            { tail_,   "Tail" },
            { attack_, "Atk"  },
            { body_,   "Body" }
        };

        const juce::Colour caution = juce::Colour (DesignTokens::CAUTION_STRONG);

        for (int i = 0; i < n; ++i)
        {
            const float cx  = slotW * (float) i + slotW * 0.5f;
            const float pw  = slotW - 8.0f;
            const auto pill = juce::Rectangle<float> (cx - pw * 0.5f, pY, pw, pH);

            if (slots[i].on)
            {
                g.setColour (caution.withAlpha (0.18f));
                g.fillRoundedRectangle (pill, 11.0f);
                g.setColour (caution.withAlpha (0.65f));
                g.drawRoundedRectangle (pill, 11.0f, 0.75f);
                g.setFont (juce::Font (11.0f, juce::Font::bold));
                g.setColour (caution.brighter (0.1f));
            }
            else
            {
                g.setColour (juce::Colour (DesignTokens::BG_RAISED));
                g.fillRoundedRectangle (pill, 11.0f);
                g.setColour (juce::Colour (DesignTokens::BORDER_SUBTLE));
                g.drawRoundedRectangle (pill, 11.0f, 0.5f);
                g.setFont (juce::Font (11.0f));
                g.setColour (juce::Colour (DesignTokens::TEXT_TERTIARY));
            }
            g.drawText (slots[i].label, pill.toNearestInt(), juce::Justification::centred);
        }
    }

private:
    bool hum_ = false, hiss_ = false, tail_ = false;
    bool attack_ = false, body_ = false;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (SignalRisksPanel)
};

// ─────────────────────────────────────────────────────────────────────────────
// StatusTileComponent  — single tile chip used in Protect / Reduce clusters.
//
//  Tone drives the left accent strip, border emphasis, and the state-text
//  colour. Inactive tiles read as quiet placeholders so the eye locks onto
//  the engaged states.
// ─────────────────────────────────────────────────────────────────────────────

class StatusTileComponent : public juce::Component
{
public:
    enum class Tone { Inactive, Neutral, Preserve, Caution, Warn };

    explicit StatusTileComponent (juce::String title)
        : title_ (std::move (title)) {}

    void setState (const juce::String& stateText, Tone tone)
    {
        if (stateText_ == stateText && tone_ == tone) return;
        stateText_ = stateText;
        tone_      = tone;
        repaint();
    }

    const juce::String& stateText() const noexcept { return stateText_; }
    Tone tone() const noexcept { return tone_; }

    void paint (juce::Graphics& g) override
    {
        const auto outer = getLocalBounds().toFloat().reduced (0.5f);
        const float radius = DesignTokens::RADIUS_MD;
        const bool active = (tone_ != Tone::Inactive && tone_ != Tone::Neutral);

        // Glass panel body
        g.setColour (juce::Colour (active ? DesignTokens::BG_GLASS : DesignTokens::BG_RAISED));
        g.fillRoundedRectangle (outer, radius);

        // Top-edge glow line in tone colour
        auto topGlow = outer.withHeight (2.0f);
        g.setColour (accentColour().withAlpha (active ? 0.60f : 0.15f));
        g.fillRoundedRectangle (topGlow, radius);

        // Subtle glass border
        g.setColour (juce::Colours::white.withAlpha (active ? 0.10f : 0.04f));
        g.drawRoundedRectangle (outer, radius, 0.75f);

        // LED dot — small indicator in top-right corner
        if (active)
        {
            const float dotR = 3.5f;
            const float dotX = outer.getRight() - 14.0f;
            const float dotY = outer.getY() + 14.0f;
            g.setColour (accentColour().withAlpha (0.20f));
            g.fillEllipse (dotX - dotR * 2, dotY - dotR * 2, dotR * 4, dotR * 4);
            g.setColour (accentColour());
            g.fillEllipse (dotX - dotR, dotY - dotR, dotR * 2, dotR * 2);
        }

        auto inner = getLocalBounds().withTrimmedLeft (14).withTrimmedRight (10).reduced (0, 12);

        // Title
        g.setColour (juce::Colour (active ? DesignTokens::TEXT_SECONDARY : DesignTokens::TEXT_TERTIARY));
        g.setFont (juce::Font (10.0f, juce::Font::bold));
        g.drawText (title_.toUpperCase(), inner.removeFromTop (12),
                    juce::Justification::topLeft);

        inner.removeFromTop (6);

        // State text — large and confident
        g.setColour (textColour());
        g.setFont (juce::Font (15.0f, juce::Font::bold));
        g.drawFittedText (stateText_, inner, juce::Justification::topLeft, 2);
    }

private:
    juce::Colour accentColour() const
    {
        switch (tone_)
        {
            case Tone::Preserve: return juce::Colour (DesignTokens::PRESERVE_STRONG);
            case Tone::Caution:  return juce::Colour (DesignTokens::CAUTION_STRONG);
            case Tone::Warn:     return juce::Colour (DesignTokens::WARN_TEXT);
            case Tone::Neutral:  return juce::Colour (DesignTokens::TEXT_SECONDARY);
            case Tone::Inactive: default:
                                 return juce::Colour (DesignTokens::TEXT_DISABLED);
        }
    }

    juce::Colour textColour() const
    {
        switch (tone_)
        {
            case Tone::Preserve: return juce::Colour (DesignTokens::PRESERVE_STRONG);
            case Tone::Caution:  return juce::Colour (DesignTokens::CAUTION_STRONG);
            case Tone::Warn:     return juce::Colour (DesignTokens::WARN_TEXT);
            case Tone::Neutral:  return juce::Colour (DesignTokens::TEXT_PRIMARY);
            case Tone::Inactive: default:
                                 return juce::Colour (DesignTokens::TEXT_DISABLED);
        }
    }

    juce::String title_;
    juce::String stateText_ { "--" };
    Tone         tone_      { Tone::Inactive };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (StatusTileComponent)
};

// ─────────────────────────────────────────────────────────────────────────────
// ProtectClusterComponent  — five tiles for musical content to preserve:
//   Body / Attack / Tail / Drone / Air
//
//  Interpretation logic mirrors PreservationPanel + NoiseCharacterPanel so the
//  Live Assist surface tells the same story as Diagnostics, but as compact
//  dashboard tiles instead of LED rows.
// ─────────────────────────────────────────────────────────────────────────────

class ProtectClusterComponent : public juce::Component
{
public:
    ProtectClusterComponent()
        : body_   ("Body"),
          attack_ ("Attack"),
          tail_   ("Tail"),
          drone_  ("Drone"),
          air_    ("Air")
    {
        for (auto* t : tiles()) addAndMakeVisible (*t);
    }

    void setState (const FeatureState& feat, const RecommendationState& rec)
    {
        using Tone = StatusTileComponent::Tone;

        if (!feat.valid)
        {
            for (auto* t : tiles()) t->setState ("--", Tone::Inactive);
            return;
        }

        // Body — preserve-leaning. Caution if resonance flagged at risk.
        {
            const bool atRisk = rec.valid
                && (rec.resonanceRisk
                    || hasWarning (rec.overCleanReasons, OverCleanWarning::kResonanceAtRisk));
            if      (atRisk)                                body_.setState ("Preserve", Tone::Caution);
            else if (feat.resonanceBandEnergy > 0.30f)      body_.setState ("Present",  Tone::Preserve);
            else                                            body_.setState ("Thin",     Tone::Neutral);
        }

        // Attack — transient density / transient risk.
        {
            const bool atRisk = rec.valid
                && (rec.transientRisk
                    || hasWarning (rec.overCleanReasons, OverCleanWarning::kTransientAtRisk));
            const bool active = feat.transientDensity > 0.30f;
            if      (atRisk && active)  attack_.setState ("Preserve", Tone::Caution);
            else if (atRisk)            attack_.setState ("At risk",  Tone::Caution);
            else if (active)            attack_.setState ("Active",   Tone::Preserve);
            else                        attack_.setState ("Low",      Tone::Neutral);
        }

        // Tail — tailScore primary, tailRisk secondary.
        {
            const bool tailRisk = rec.valid
                && (rec.tailRisk
                    || hasWarning (rec.overCleanReasons, OverCleanWarning::kTailAtRisk));
            if      (feat.tailScore > 0.20f)  tail_.setState ("Detected", Tone::Preserve);
            else if (tailRisk)                tail_.setState ("At risk",  Tone::Caution);
            else                              tail_.setState ("None",     Tone::Neutral);
        }

        // Drone — structurePersistence primary.
        {
            const float sp = feat.structurePersistence;
            const bool tailRisk = rec.valid
                && (rec.tailRisk
                    || hasWarning (rec.overCleanReasons, OverCleanWarning::kTailAtRisk));
            const bool droneOn = (sp > 0.10f);
            if      (droneOn && tailRisk) drone_.setState ("Protected", Tone::Preserve);
            else if (droneOn)             drone_.setState ("Holding",   Tone::Preserve);
            else                          drone_.setState ("None",      Tone::Neutral);
        }

        // Air — musical HF preservation context.
        {
            const bool lowHissCtx   = rec.valid
                && hasWarning (rec.overCleanReasons, OverCleanWarning::kLowHissContext);
            const bool flatHfNoHiss = rec.valid
                && hasWarning (rec.overCleanReasons, OverCleanWarning::kFlatHfNoHissLevel);
            const bool hfTonal = feat.hfAirFlatness < 0.30f && feat.hfMidFlatness < 0.30f;
            const bool cutEvidence  = (feat.hissLevel > 0.40f)
                                   && (feat.hfMidFlatness > 0.50f || feat.hfAirFlatness > 0.50f)
                                   && !lowHissCtx && !flatHfNoHiss;
            if      (lowHissCtx || (hfTonal && feat.hissLevel < 0.25f))
                                          air_.setState ("Preserve", Tone::Preserve);
            else if (cutEvidence)         air_.setState ("Cut OK",   Tone::Caution);
            else                          air_.setState ("Verify",   Tone::Caution);
        }
    }

    void resized() override
    {
        auto r = getLocalBounds();
        const int n  = 5;
        const int gap = 6;
        const int tileW = (r.getWidth() - gap * (n - 1)) / n;
        for (int i = 0; i < n; ++i)
        {
            auto* t = tiles()[(size_t) i];
            auto cell = r.removeFromLeft (tileW);
            t->setBounds (cell);
            if (i < n - 1) r.removeFromLeft (gap);
        }
    }

private:
    std::array<StatusTileComponent*, 5> tiles()
    {
        return { &body_, &attack_, &tail_, &drone_, &air_ };
    }

    StatusTileComponent body_, attack_, tail_, drone_, air_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (ProtectClusterComponent)
};

// ─────────────────────────────────────────────────────────────────────────────
// ReduceClusterComponent  — three tiles for noise pressure:
//   Hum / Hiss / Flat HF
// ─────────────────────────────────────────────────────────────────────────────

class ReduceClusterComponent : public juce::Component
{
public:
    ReduceClusterComponent()
        : hum_  ("Hum"),
          hiss_ ("Hiss"),
          flat_ ("Flat HF")
    {
        for (auto* t : tiles()) addAndMakeVisible (*t);
    }

    void setState (const FeatureState& feat, const RecommendationState& rec)
    {
        using Tone = StatusTileComponent::Tone;

        if (!feat.valid)
        {
            for (auto* t : tiles()) t->setState ("--", Tone::Inactive);
            return;
        }

        // Hum
        {
            const bool bodyOverlap = rec.valid
                && hasWarning (rec.overCleanReasons, OverCleanWarning::kHumBodyCollision);
            const bool humElev = (rec.valid && rec.humRisk) || feat.humRatio > 0.45f;
            const bool humMod  = feat.humRatio > 0.25f;
            if      (bodyOverlap) hum_.setState ("Watch body", Tone::Caution);
            else if (humElev)     hum_.setState ("Elevated",   Tone::Warn);
            else if (humMod)      hum_.setState ("Watch",      Tone::Caution);
            else                  hum_.setState ("Low",        Tone::Neutral);
        }

        // Hiss
        {
            const bool flatHfNoHiss = rec.valid
                && hasWarning (rec.overCleanReasons, OverCleanWarning::kFlatHfNoHissLevel);
            const bool hfFlat = (feat.hfMidFlatness > 0.55f || feat.hfAirFlatness > 0.55f);
            const bool hissActive = (feat.hissLevel > 0.40f)
                                 || (rec.valid && rec.hissRisk);
            if      (hissActive && !flatHfNoHiss)
                                  hiss_.setState ("Active",  Tone::Warn);
            else if (flatHfNoHiss || (hfFlat && feat.hissLevel < 0.30f))
                                  hiss_.setState ("Unclear", Tone::Caution);
            else                  hiss_.setState ("Low",     Tone::Neutral);
        }

        // Flat HF — combines hfMid / hfAir flatness with hiss-level cross-check.
        {
            const bool flatHfNoHiss = rec.valid
                && hasWarning (rec.overCleanReasons, OverCleanWarning::kFlatHfNoHissLevel);
            const bool lowHissCtx  = rec.valid
                && hasWarning (rec.overCleanReasons, OverCleanWarning::kLowHissContext);
            const bool hfFlat = (feat.hfMidFlatness > 0.55f || feat.hfAirFlatness > 0.55f);
            const bool hfMod  = (feat.hfMidFlatness > 0.40f || feat.hfAirFlatness > 0.40f);
            const bool hissPresent = feat.hissLevel > 0.40f;

            if      (flatHfNoHiss)              flat_.setState ("Verify",     Tone::Caution);
            else if (hfFlat && hissPresent)     flat_.setState ("Confirmed",  Tone::Warn);
            else if (hfFlat && lowHissCtx)      flat_.setState ("Preserve",   Tone::Caution);
            else if (hfFlat)                    flat_.setState ("Flat",       Tone::Caution);
            else if (hfMod)                     flat_.setState ("Watch",      Tone::Neutral);
            else                                flat_.setState ("Tonal",      Tone::Neutral);
        }
    }

    void resized() override
    {
        auto r = getLocalBounds();
        const int n   = 3;
        const int gap = 6;
        const int tileW = (r.getWidth() - gap * (n - 1)) / n;
        for (int i = 0; i < n; ++i)
        {
            auto* t = tiles()[(size_t) i];
            auto cell = r.removeFromLeft (tileW);
            t->setBounds (cell);
            if (i < n - 1) r.removeFromLeft (gap);
        }
    }

private:
    std::array<StatusTileComponent*, 3> tiles()
    {
        return { &hum_, &hiss_, &flat_ };
    }

    StatusTileComponent hum_, hiss_, flat_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (ReduceClusterComponent)
};

// ─────────────────────────────────────────────────────────────────────────────
// CommandZoneComponent  — dominant cockpit display.
//
//  The largest element on the Live Assist page.  Shows the recommended mode
//  in 36 pt bold, a natural-language summary sentence ("Protecting tail,
//  body · Hum elevated · Over-clean risk"), and a single prominent Apply
//  button.  Glass panel with accent glow line at the bottom edge.
// ─────────────────────────────────────────────────────────────────────────────

class CommandZoneComponent : public juce::Component
{
public:
    std::function<void (ProcessingMode)> onApplyRecommended;
    std::function<void()>                onKeepCurrent;

    CommandZoneComponent()
    {
        btnApply.setButtonText ("Apply");
        btnApply.setEnabled (false);
        btnApply.onClick = [this] {
            if (onApplyRecommended && recValid_)
                onApplyRecommended (recMode_);
        };
        addAndMakeVisible (btnApply);

        btnKeep.setButtonText ("Keep");
        btnKeep.setEnabled (false);
        btnKeep.setColour (juce::TextButton::buttonColourId, juce::Colour (DesignTokens::BG_RAISED));
        btnKeep.setColour (juce::TextButton::textColourOffId, juce::Colour (DesignTokens::TEXT_SECONDARY));
        btnKeep.onClick = [this] { if (onKeepCurrent) onKeepCurrent(); };
        addAndMakeVisible (btnKeep);
    }

    void setState (bool                       valid,
                   ProcessingMode             current,
                   ProcessingMode             recommended,
                   float                      confidence,
                   bool                       doNotOverClean,
                   const juce::String&        warningDetail)
    {
        recValid_ = valid;
        recMode_  = recommended;
        current_  = current;

        if (valid)
        {
            aligned_       = (recommended == current);
            confidence_    = juce::jlimit (0.0f, 1.0f, confidence);
            warningActive_ = doNotOverClean;
            warningDetail_ = warningDetail;
            modeAccent_    = modeAccentColour (recommended);
            modeName_      = processingModeName (recommended);

            if (aligned_)
            {
                btnApply.setButtonText ("Mode Active");
                btnApply.setEnabled (false);
                btnApply.setColour (juce::TextButton::buttonColourId,
                                    juce::Colour (DesignTokens::SAFE_DIM));
                btnApply.setColour (juce::TextButton::textColourOffId,
                                    juce::Colour (DesignTokens::SAFE_STRONG));
            }
            else
            {
                btnApply.setButtonText ("Apply " + modeName_);
                btnApply.setEnabled (true);
                btnApply.setColour (juce::TextButton::buttonColourId, modeAccent_);
                btnApply.setColour (juce::TextButton::textColourOffId,
                                    juce::Colour (DesignTokens::TEXT_PRIMARY));
            }
            btnKeep.setEnabled (true);
        }
        else
        {
            aligned_       = false;
            confidence_    = 0.0f;
            warningActive_ = false;
            warningDetail_ = {};
            modeAccent_    = juce::Colour (DesignTokens::TEXT_DISABLED);
            modeName_      = "--";
            summary_       = "Waiting for analysis";
            btnApply.setButtonText ("Apply");
            btnApply.setEnabled (false);
            btnApply.setColour (juce::TextButton::buttonColourId,
                                juce::Colour (DesignTokens::BG_RAISED));
            btnKeep.setEnabled (false);
        }
        repaint();
    }

    void setSummary (const juce::String& s) { summary_ = s; repaint(); }

    void paint (juce::Graphics& g) override
    {
        const auto r = getLocalBounds().toFloat().reduced (0.5f);
        DesignTokens::paintGlassPanel (g, r, DesignTokens::RADIUS_LG,
                                       warningActive_ ? 0.0f : 0.10f);

        // Warning border glow when over-clean active
        if (warningActive_)
        {
            g.setColour (juce::Colour (DesignTokens::WARN_STRONG).withAlpha (0.25f));
            g.drawRoundedRectangle (r, DesignTokens::RADIUS_LG, 1.5f);
        }

        auto inner = getLocalBounds().toFloat().reduced (24.0f, 18.0f);

        // "RECOMMENDED" header + confidence chip
        g.setFont (juce::Font (10.5f, juce::Font::bold));
        g.setColour (juce::Colour (DesignTokens::TEXT_TERTIARY));
        g.drawText ("RECOMMENDED", inner.removeFromTop (14.0f).toNearestInt(),
                    juce::Justification::topLeft);
        inner.removeFromTop (6.0f);

        // Confidence chip (painted inline after mode name)
        const float modeNameW = juce::Font (36.0f, juce::Font::bold)
                                  .getStringWidthFloat (modeName_) + 2.0f;

        // Mode name — large, confident
        auto nameRow = inner.removeFromTop (42.0f);
        g.setFont (juce::Font (36.0f, juce::Font::bold));
        g.setColour (recValid_ ? modeAccent_ : juce::Colour (DesignTokens::TEXT_DISABLED));
        g.drawText (modeName_, nameRow.toNearestInt(), juce::Justification::bottomLeft);

        // Confidence chip next to mode name
        if (recValid_)
        {
            const juce::Colour confCol = confidence_ > 0.70f
                ? juce::Colour (DesignTokens::SAFE_STRONG)
                : confidence_ > 0.40f
                    ? juce::Colour (DesignTokens::CAUTION_STRONG)
                    : juce::Colour (DesignTokens::WARN_TEXT);

            const float chipH = 22.0f;
            const float chipW = 72.0f;
            const float chipX = nameRow.getX() + modeNameW + 14.0f;
            const float chipY = nameRow.getBottom() - chipH - 4.0f;
            const auto chip = juce::Rectangle<float> (chipX, chipY, chipW, chipH);

            g.setColour (confCol.withAlpha (0.12f));
            g.fillRoundedRectangle (chip, 11.0f);
            g.setColour (confCol.withAlpha (0.50f));
            g.drawRoundedRectangle (chip, 11.0f, 0.75f);

            const int pct = (int) std::round (confidence_ * 100.0f);
            const juce::String confText = (confidence_ > 0.70f ? "High " : confidence_ > 0.40f ? "Med " : "Low ")
                                          + juce::String (pct) + "%";
            g.setFont (juce::Font (11.5f, juce::Font::bold));
            g.setColour (confCol);
            g.drawText (confText, chip.toNearestInt(), juce::Justification::centred);
        }

        inner.removeFromTop (8.0f);

        // Summary sentence — natural language, the soul of the cockpit
        g.setFont (juce::Font (14.0f));
        g.setColour (juce::Colour (warningActive_ ? DesignTokens::WARN_TEXT
                                                   : DesignTokens::TEXT_SECONDARY));
        g.drawText (summary_, inner.removeFromTop (20.0f).toNearestInt(),
                    juce::Justification::topLeft);

        // Mismatch indicator
        if (recValid_ && !aligned_)
        {
            g.setFont (juce::Font (11.5f));
            g.setColour (juce::Colour (DesignTokens::TEXT_TERTIARY));
            g.drawText ("Currently: " + processingModeName (current_),
                        inner.removeFromTop (16.0f).toNearestInt(),
                        juce::Justification::topLeft);
        }

        // Bottom glow line in mode-accent colour
        const float glowY = r.getBottom() - 2.0f;
        DesignTokens::paintGlowLine (g, r.getX() + 20.0f, glowY,
                                     r.getWidth() - 40.0f,
                                     recValid_ ? modeAccent_ : juce::Colour (DesignTokens::TEXT_DISABLED));
    }

    void resized() override
    {
        auto r = getLocalBounds().reduced (24, 18);

        // Buttons — right column, vertically centered
        auto btnArea = r.removeFromRight (180);
        const int btnH   = 44;
        const int keepH  = 32;
        const int gap    = 8;
        const int totalH = btnH + gap + keepH;
        const int btnY   = btnArea.getY() + (btnArea.getHeight() - totalH) / 2;

        btnApply.setBounds (btnArea.getX(), btnY, btnArea.getWidth(), btnH);
        btnKeep .setBounds (btnArea.getX(), btnY + btnH + gap, btnArea.getWidth(), keepH);
    }

private:
    bool            recValid_      = false;
    bool            aligned_       = false;
    bool            warningActive_ = false;
    ProcessingMode  recMode_       = ProcessingMode::Bypass;
    ProcessingMode  current_       = ProcessingMode::Bypass;
    float           confidence_    = 0.0f;
    juce::Colour    modeAccent_    { DesignTokens::TEXT_DISABLED };
    juce::String    modeName_      { "--" };
    juce::String    summary_       { "Waiting for analysis" };
    juce::String    warningDetail_;

    juce::TextButton btnApply, btnKeep;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (CommandZoneComponent)
};

// ─────────────────────────────────────────────────────────────────────────────
// AnalysisMonitorComponent  — framed compact spectrum + subordinate profile
//   capture controls. Spectrum data behaviour unchanged.
// ─────────────────────────────────────────────────────────────────────────────

class AnalysisMonitorComponent : public juce::Component
{
public:
    explicit AnalysisMonitorComponent (AmpReturnNoiseFixAudioProcessor& p)
        : proc (p), spectrum (p)
    {
        lblTitle.setFont (juce::Font (11.0f, juce::Font::bold));
        lblTitle.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::TEXT_SECONDARY));
        lblTitle.setText ("ANALYSIS MONITOR", juce::dontSendNotification);
        addAndMakeVisible (lblTitle);

        lblProfileTitle.setFont (juce::Font (10.5f, juce::Font::bold));
        lblProfileTitle.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::TEXT_SECONDARY));
        lblProfileTitle.setText ("NOISE PROFILE", juce::dontSendNotification);
        addAndMakeVisible (lblProfileTitle);

        addAndMakeVisible (spectrum);

        btnCapture.setButtonText ("Capture");
        btnCapture.onClick = [this] {
            proc.capturingNoise.store (!proc.capturingNoise.load());
        };
        addAndMakeVisible (btnCapture);

        lblCaptureState.setFont (juce::Font (10.5f));
        lblCaptureState.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::TEXT_TERTIARY));
        lblCaptureState.setText ("No profile captured", juce::dontSendNotification);
        lblCaptureState.setJustificationType (juce::Justification::centredLeft);
        addAndMakeVisible (lblCaptureState);

        btnSave .setButtonText ("Save");
        btnLoad .setButtonText ("Load");
        btnReset.setButtonText ("Reset");
        btnSave .onClick = [this] { proc.requestSaveProfileToFile(); };
        btnLoad .onClick = [this] { proc.requestLoadProfileFromFile(); };
        btnReset.onClick = [this] { proc.resetNoiseProfile(); };
        addAndMakeVisible (btnSave);
        addAndMakeVisible (btnLoad);
        addAndMakeVisible (btnReset);
    }

    void update()
    {
        const bool capturing  = proc.capturingNoise.load();
        const bool hasProfile = proc.hasNoiseProfile.load();

        if (capturing)
        {
            const int frames = juce::jmin (proc.capCount,
                                           AmpReturnNoiseFixAudioProcessor::kHistFrames);
            lblCaptureState.setText ("Capturing " + juce::String (frames) + "/"
                                     + juce::String (AmpReturnNoiseFixAudioProcessor::kHistFrames),
                                     juce::dontSendNotification);
            lblCaptureState.setColour (juce::Label::textColourId, juce::Colour (0xFFFF9933));
            btnCapture.setButtonText ("Stop");
        }
        else if (hasProfile)
        {
            lblCaptureState.setText ("Profile ready", juce::dontSendNotification);
            lblCaptureState.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::SAFE_STRONG));
            btnCapture.setButtonText ("Re-capture");
        }
        else
        {
            lblCaptureState.setText ("No profile captured", juce::dontSendNotification);
            lblCaptureState.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::TEXT_TERTIARY));
            btnCapture.setButtonText ("Capture");
        }
    }

    void paint (juce::Graphics& g) override
    {
        const auto r = getLocalBounds().toFloat().reduced (0.5f);
        DesignTokens::paintGlassPanel (g, r, DesignTokens::RADIUS_MD, 0.06f);
    }

    void resized() override
    {
        auto r = getLocalBounds().reduced (12, 10);
        lblTitle.setBounds (r.removeFromTop (14));
        r.removeFromTop (6);

        // Right-hand profile column
        const int profileW = 160;
        auto profile = r.removeFromRight (profileW);
        r.removeFromRight (12);

        // Spectrum fills the remaining area
        spectrum.setBounds (r);

        // Profile column layout
        lblProfileTitle.setBounds (profile.removeFromTop (12));
        profile.removeFromTop (8);
        btnCapture.setBounds (profile.removeFromTop (34));
        profile.removeFromTop (6);
        lblCaptureState.setBounds (profile.removeFromTop (18));
        profile.removeFromTop (10);
        btnSave .setBounds (profile.removeFromTop (26));
        profile.removeFromTop (4);
        btnLoad .setBounds (profile.removeFromTop (26));
        profile.removeFromTop (4);
        btnReset.setBounds (profile.removeFromTop (26));
    }

private:
    AmpReturnNoiseFixAudioProcessor& proc;
    SpectrumComponent spectrum;

    juce::Label      lblTitle, lblProfileTitle, lblCaptureState;
    juce::TextButton btnCapture, btnSave, btnLoad, btnReset;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (AnalysisMonitorComponent)
};

// ─────────────────────────────────────────────────────────────────────────────
// LiveAssistPage  — Command Cockpit layout:
//   1. Command Zone (160 px) — dominant display, 36 pt mode name, summary
//   2. Modules (280 px)      — Protect/Reduce tiles (left) + Settings (right)
//   3. Analysis Monitor      — compact embedded spectrum + profile controls
// ─────────────────────────────────────────────────────────────────────────────

class LiveAssistPage : public juce::Component
{
public:
    explicit LiveAssistPage (AmpReturnNoiseFixAudioProcessor& p)
        : proc (p),
          analysis (p),
          rowRelease    (p.apvts, "releaseMs",      "Release",   "ms", 0),
          rowThreshold  (p.apvts, "thresholdDb",    "Threshold", "dB", 1),
          rowHighBand   (p.apvts, "highBandGainDb", "HF Gain",   "dB", 1),
          rowWetMix     (p.apvts, "wetMix",         "Wet Mix",   "%",  0, 100.0f)
    {
        // ── Command zone ──────────────────────────────────────────────────────
        addAndMakeVisible (commandZone);
        commandZone.onApplyRecommended = [this] (ProcessingMode m)
        {
            applyProcessingModeSelection (proc, m);
        };
        commandZone.onKeepCurrent = [] {};

        // ── Interpretation cluster headers + tiles ────────────────────────────
        lblProtect.setText ("PROTECT", juce::dontSendNotification);
        lblProtect.setFont (juce::Font (10.5f, juce::Font::bold));
        lblProtect.setColour (juce::Label::textColourId,
                              juce::Colour (DesignTokens::PRESERVE_MID));
        addAndMakeVisible (lblProtect);

        lblReduce.setText ("REDUCE", juce::dontSendNotification);
        lblReduce.setFont (juce::Font (10.5f, juce::Font::bold));
        lblReduce.setColour (juce::Label::textColourId,
                             juce::Colour (DesignTokens::CAUTION_MID));
        addAndMakeVisible (lblReduce);

        addAndMakeVisible (protectCluster);
        addAndMakeVisible (reduceCluster);

        // ── Suggested settings column ─────────────────────────────────────────
        addAndMakeVisible (hdrParams);

        lblModeNote.setFont (juce::Font (10.5f));
        lblModeNote.setColour (juce::Label::textColourId,
                               juce::Colour (DesignTokens::TEXT_TERTIARY));
        addAndMakeVisible (lblModeNote);

        for (auto* row : paramRows())
            addAndMakeVisible (*row);

        btnApplySuggested.setButtonText ("Apply Suggested");
        btnApplySuggested.onClick = [this] { applySuggested(); };
        addAndMakeVisible (btnApplySuggested);

        btnModeDefault.setButtonText ("Mode Default");
        btnModeDefault.onClick = [this] { applyModeDefault(); };
        addAndMakeVisible (btnModeDefault);

        // ── Analysis monitor zone ─────────────────────────────────────────────
        addAndMakeVisible (analysis);
    }

    void resized() override
    {
        auto r = getLocalBounds().reduced (16, 16);

        // 1. Command zone — dominant cockpit display
        commandZone.setBounds (r.removeFromTop (kCommandZoneH));
        r.removeFromTop (kZoneGap);

        // 2. Modules: interpretation (left) + settings (right)
        auto middle = r.removeFromTop (kMiddleZoneH);
        r.removeFromTop (kZoneGap);

        auto settings        = middle.removeFromRight (kSettingsColW);
        middle.removeFromRight (kMidColGap);
        auto interpretation  = middle;

        layoutInterpretation (interpretation);
        layoutSettings (settings);

        // 3. Analysis Monitor
        analysis.setBounds (r);
    }

    void update()
    {
        const auto& feat = proc.getFeatures();
        const auto& rec  = proc.getRecommendation();
        const auto  current = static_cast<ProcessingMode> (proc.currentMode.load());

        protectCluster.setState (feat, rec);
        reduceCluster .setState (feat, rec);

        const bool overClean = rec.valid && rec.doNotOverClean;

        commandZone.setState (rec.valid,
                              current,
                              rec.valid ? rec.recommendedMode : ProcessingMode::Bypass,
                              rec.valid ? rec.confidence : 0.0f,
                              overClean,
                              rec.valid ? buildWarningDetail (rec) : juce::String());

        commandZone.setSummary (buildSummary (feat, rec));

        analysis.update();
        updateParameterPanel (current, rec);
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (DesignTokens::BG_DEEP));
    }

private:
    void layoutInterpretation (juce::Rectangle<int> area)
    {
        lblProtect.setBounds (area.removeFromTop (14));
        area.removeFromTop (6);
        protectCluster.setBounds (area.removeFromTop (kTileH));
        area.removeFromTop (14);

        lblReduce.setBounds (area.removeFromTop (14));
        area.removeFromTop (6);
        reduceCluster.setBounds (area.removeFromTop (kTileH));
    }

    void layoutSettings (juce::Rectangle<int> area)
    {
        hdrParams.setBounds (area.removeFromTop (16));
        area.removeFromTop (4);
        lblModeNote.setBounds (area.removeFromTop (12));
        area.removeFromTop (4);

        const int rowH   = 52;
        const int rowGap = 2;
        for (auto* row : paramRows())
        {
            row->setBounds (area.removeFromTop (rowH));
            area.removeFromTop (rowGap);
        }

        area.removeFromTop (6);
        auto btnRow = area.removeFromTop (24);
        const int gap = 8;
        const int bW  = (btnRow.getWidth() - gap) / 2;
        btnApplySuggested.setBounds (btnRow.removeFromLeft (bW));
        btnRow.removeFromLeft (gap);
        btnModeDefault   .setBounds (btnRow);
    }

    void updateParameterPanel (ProcessingMode mode, const RecommendationState& rec)
    {
        if (mode == ProcessingMode::Bypass || mode == ProcessingMode::PegBaseline)
            lblModeNote.setText ("No parameters for this mode", juce::dontSendNotification);
        else
            lblModeNote.setText (processingModeName (mode) + " parameters", juce::dontSendNotification);

        ModeSuggestions sugg;
        if (rec.valid) sugg = rec.suggestedParams;

        rowRelease  .updateSuggestion (sugg.releaseMs,      isReleaseApplicable   (mode));
        rowThreshold.updateSuggestion (sugg.thresholdDb,    isThresholdApplicable (mode));
        rowHighBand .updateSuggestion (sugg.highBandGainDb, isHighBandApplicable  (mode));
        rowWetMix   .updateSuggestion (sugg.wetMix,         isWetMixApplicable    (mode));

        rowRelease  .storeSuggestion (sugg.releaseMs);
        rowThreshold.storeSuggestion (sugg.thresholdDb);
        rowHighBand .storeSuggestion (sugg.highBandGainDb);
        rowWetMix   .storeSuggestion (sugg.wetMix);

        const bool hasParams = isWetMixApplicable (mode);
        btnApplySuggested.setEnabled (hasParams && rec.valid);
        btnModeDefault   .setEnabled (hasParams);
    }

    void applySuggested()
    {
        const auto mode = static_cast<ProcessingMode> (proc.currentMode.load());
        auto applyParam = [&] (const char* id, float val, bool ok) {
            if (!ok) return;
            if (auto* param = proc.apvts.getParameter (id))
                param->setValueNotifyingHost (param->convertTo0to1 (val));
        };
        applyParam ("releaseMs",      rowRelease  .suggestedValue(), isReleaseApplicable   (mode));
        applyParam ("thresholdDb",    rowThreshold.suggestedValue(), isThresholdApplicable (mode));
        applyParam ("highBandGainDb", rowHighBand .suggestedValue(), isHighBandApplicable  (mode));
        applyParam ("wetMix",         rowWetMix   .suggestedValue(), isWetMixApplicable    (mode));
    }

    void applyModeDefault()
    {
        applyModeDefaultsToApvts (proc.apvts,
                                  static_cast<ProcessingMode> (proc.currentMode.load()));
    }

    static juce::String buildWarningDetail (const RecommendationState& rec)
    {
        juce::StringArray parts;
        if (hasWarning (rec.overCleanReasons, OverCleanWarning::kTailAtRisk))        parts.add ("tail at risk");
        if (hasWarning (rec.overCleanReasons, OverCleanWarning::kTransientAtRisk))   parts.add ("transients at risk");
        if (hasWarning (rec.overCleanReasons, OverCleanWarning::kResonanceAtRisk))   parts.add ("sustain/resonance at risk");
        if (hasWarning (rec.overCleanReasons, OverCleanWarning::kLowHissContext))    parts.add ("low hiss: avoid HF cut");
        if (hasWarning (rec.overCleanReasons, OverCleanWarning::kFlatHfNoHissLevel)) parts.add ("verify hiss before cutting air");
        if (hasWarning (rec.overCleanReasons, OverCleanWarning::kHumBodyCollision))  parts.add ("hum overlaps body");
        return parts.joinIntoString (", ");
    }

    static juce::String buildSummary (const FeatureState& feat, const RecommendationState& rec)
    {
        if (!feat.valid) return "Waiting for analysis";

        juce::StringArray protecting;
        const bool bodyRisk = rec.valid
            && (rec.resonanceRisk
                || hasWarning (rec.overCleanReasons, OverCleanWarning::kResonanceAtRisk));
        if (bodyRisk || feat.resonanceBandEnergy > 0.30f)
            protecting.add ("body");

        if (feat.tailScore > 0.20f
            || (rec.valid && (rec.tailRisk || hasWarning (rec.overCleanReasons, OverCleanWarning::kTailAtRisk))))
            protecting.add ("tail");

        if (feat.structurePersistence > 0.10f)
            protecting.add ("drone");

        if (feat.transientDensity > 0.30f
            || (rec.valid && (rec.transientRisk || hasWarning (rec.overCleanReasons, OverCleanWarning::kTransientAtRisk))))
            protecting.add ("attack");

        const bool lowHissCtx = rec.valid
            && hasWarning (rec.overCleanReasons, OverCleanWarning::kLowHissContext);
        const bool hfTonal = feat.hfAirFlatness < 0.30f && feat.hfMidFlatness < 0.30f;
        if (lowHissCtx || (hfTonal && feat.hissLevel < 0.25f))
            protecting.add ("air");

        juce::StringArray noise;
        const bool humElev = (rec.valid && rec.humRisk) || feat.humRatio > 0.45f;
        if (humElev) noise.add ("Hum elevated");
        else if (feat.humRatio > 0.25f) noise.add ("Hum watch");

        const bool hissOn = (feat.hissLevel > 0.40f) || (rec.valid && rec.hissRisk);
        if (hissOn) noise.add ("Hiss active");

        const bool flatHf = (feat.hfMidFlatness > 0.55f || feat.hfAirFlatness > 0.55f);
        if (flatHf) noise.add ("Flat HF");

        juce::String result;
        if (protecting.size() > 0)
            result = "Protecting " + protecting.joinIntoString (", ");

        if (noise.size() > 0)
        {
            if (result.isNotEmpty()) result += "  \xc2\xb7  ";
            result += noise.joinIntoString (", ");
        }

        if (rec.valid && rec.doNotOverClean)
        {
            if (result.isNotEmpty()) result += "  \xc2\xb7  ";
            result += "Over-clean risk";
        }

        return result.isEmpty() ? juce::String ("Signal quiet") : result;
    }

    std::array<ParamRowComponent*, 4> paramRows()
    {
        return { &rowRelease, &rowThreshold, &rowHighBand, &rowWetMix };
    }

    // ── Layout budget (editor 1120×780) ───────────────────────────────────────
    // content = 780 - 48 (header) - 26 (tab bar) = 706
    // inner pad 16+16 = 674 usable
    //   command 160 + gap 14 + modules 280 + gap 14 + analysis 206 = 674 ✓
    static constexpr int kCommandZoneH = 160;
    static constexpr int kMiddleZoneH  = 280;
    static constexpr int kZoneGap      = 14;
    static constexpr int kMidColGap    = 16;
    static constexpr int kSettingsColW = 400;
    static constexpr int kTileH        = 88;

    AmpReturnNoiseFixAudioProcessor& proc;

    // Zone 1 — command cockpit
    CommandZoneComponent commandZone;

    // Zone 2 — interpretation modules (left)
    juce::Label              lblProtect, lblReduce;
    ProtectClusterComponent  protectCluster;
    ReduceClusterComponent   reduceCluster;

    // Zone 2 — suggested settings (right)
    SectionHeaderComponent   hdrParams { "Suggested Settings" };
    juce::Label              lblModeNote;
    ParamRowComponent        rowRelease, rowThreshold, rowHighBand, rowWetMix;
    juce::TextButton         btnApplySuggested, btnModeDefault;

    // Zone 3 — analysis monitor
    AnalysisMonitorComponent analysis;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (LiveAssistPage)
};

// ─────────────────────────────────────────────────────────────────────────────
// StatusGaugeComponent  — name | filled track | state text
// ─────────────────────────────────────────────────────────────────────────────

class StatusGaugeComponent : public juce::Component
{
public:
    StatusGaugeComponent (const juce::String& name, juce::Colour fillColour)
        : name_ (name), fillColour_ (fillColour) {}

    void setValue (float v, const juce::String& stateText, juce::Colour c)
    {
        value_      = juce::jlimit (0.0f, 1.0f, v);
        stateText_  = stateText;
        fillColour_ = c;
        repaint();
    }

    void paint (juce::Graphics& g) override
    {
        auto r = getLocalBounds();
        const int nameW  = 72;
        const int stateW = 96;

        g.setFont (juce::Font (12.0f, juce::Font::bold));
        g.setColour (juce::Colour (DesignTokens::TEXT_PRIMARY));
        g.drawText (name_, r.removeFromLeft (nameW), juce::Justification::centredLeft);

        auto stateRect = r.removeFromRight (stateW);
        g.setFont (juce::Font (12.0f));
        g.setColour (fillColour_);
        g.drawText (stateText_, stateRect, juce::Justification::centredRight);

        auto trackArea = r.withSizeKeepingCentre (r.getWidth(), DesignTokens::GAUGE_H);
        g.setColour (juce::Colour (DesignTokens::BG_RAISED));
        g.fillRoundedRectangle (trackArea.toFloat(), 3.0f);
        if (value_ > 0.0f)
        {
            auto fill = trackArea.withWidth (juce::roundToInt (trackArea.getWidth() * value_));
            g.setColour (fillColour_);
            g.fillRoundedRectangle (fill.toFloat(), 3.0f);
        }
    }

private:
    juce::String name_, stateText_;
    float        value_      = 0.0f;
    juce::Colour fillColour_ { DesignTokens::PRESERVE_MID };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (StatusGaugeComponent)
};

// ─────────────────────────────────────────────────────────────────────────────
// LedStatusComponent  — LED dot | name | filled track | state text
// ─────────────────────────────────────────────────────────────────────────────

class LedStatusComponent : public juce::Component
{
public:
    explicit LedStatusComponent (const juce::String& name) : name_ (name) {}

    void update (bool active, float value, const juce::String& stateText,
                 juce::Colour ledColour = juce::Colour (DesignTokens::PRESERVE_STRONG))
    {
        active_    = active;
        value_     = juce::jlimit (0.0f, 1.0f, value);
        stateText_ = stateText;
        ledColour_ = ledColour;
        repaint();
    }

    void setName (const juce::String& n) { name_ = n; repaint(); }

    void paint (juce::Graphics& g) override
    {
        auto r = getLocalBounds();
        const int ledD   = DesignTokens::LED_D;
        const int ledGap = ledD + 6;
        const int nameW  = 70;
        const int stateW = 96;

        // LED dot
        auto ledBounds = r.removeFromLeft (ledGap).withSizeKeepingCentre (ledD, ledD);
        g.setColour (active_ ? ledColour_ : juce::Colour (DesignTokens::TEXT_DISABLED));
        g.fillEllipse (ledBounds.toFloat());
        if (active_)
        {
            g.setColour (ledColour_.withAlpha (0.28f));
            g.fillEllipse (ledBounds.expanded (DesignTokens::LED_GLOW).toFloat());
        }

        // Name
        g.setFont (juce::Font (12.0f, juce::Font::bold));
        g.setColour (juce::Colour (DesignTokens::TEXT_PRIMARY));
        g.drawText (name_, r.removeFromLeft (nameW), juce::Justification::centredLeft);

        // State chip — rounded pill with colour fill when active
        auto stateRect = r.removeFromRight (stateW);
        {
            g.setFont (juce::Font (11.0f));
            if (!stateText_.isEmpty() && stateText_ != "--")
            {
                const int tw = juce::jmin (
                    (int) g.getCurrentFont().getStringWidthFloat (stateText_) + 14, stateW - 2);
                const auto chip = stateRect.withSizeKeepingCentre (tw, 16).toFloat();
                if (active_)
                {
                    g.setColour (ledColour_.withAlpha (0.18f));
                    g.fillRoundedRectangle (chip, 8.0f);
                    g.setColour (ledColour_.withAlpha (0.50f));
                    g.drawRoundedRectangle (chip, 8.0f, 0.75f);
                    g.setColour (ledColour_.brighter (0.1f));
                }
                else
                {
                    g.setColour (juce::Colour (DesignTokens::BG_RAISED));
                    g.fillRoundedRectangle (chip, 8.0f);
                    g.setColour (juce::Colour (DesignTokens::BORDER_SUBTLE));
                    g.drawRoundedRectangle (chip, 8.0f, 0.5f);
                    g.setColour (juce::Colour (DesignTokens::TEXT_SECONDARY));
                }
                g.drawText (stateText_, chip.toNearestInt(), juce::Justification::centred);
            }
        }

        // Track
        auto trackArea = r.withSizeKeepingCentre (r.getWidth(), DesignTokens::GAUGE_H);
        g.setColour (juce::Colour (DesignTokens::BG_RAISED));
        g.fillRoundedRectangle (trackArea.toFloat(), 3.0f);
        if (value_ > 0.0f)
        {
            auto fill = trackArea.withWidth (juce::roundToInt (trackArea.getWidth() * value_));
            g.setColour (active_ ? ledColour_ : juce::Colour (DesignTokens::PRESERVE_DIM));
            g.fillRoundedRectangle (fill.toFloat(), 3.0f);
        }
    }

private:
    juce::String name_, stateText_;
    float        value_    = 0.0f;
    bool         active_   = false;
    juce::Colour ledColour_ { DesignTokens::PRESERVE_STRONG };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (LedStatusComponent)
};

// ─────────────────────────────────────────────────────────────────────────────
// OverCleanWarningPanel  — top-of-page safety warning band
//   Active: unmistakable red-orange warning with reason line.
//   Inactive: quiet green "Protected" pill — clearly readable but not dominant.
// ─────────────────────────────────────────────────────────────────────────────

class OverCleanWarningPanel : public juce::Component
{
public:
    OverCleanWarningPanel() = default;

    void setWarning (bool active, const juce::String& reasonLine)
    {
        if (active_ == active && reasonLine_ == reasonLine) return;
        active_     = active;
        reasonLine_ = reasonLine;
        repaint();
    }

    bool isActive() const { return active_; }

    int getPreferredHeight() const
    {
        return active_ ? DesignTokens::WARNING_H_ACTIVE : DesignTokens::WARNING_H_INACTIVE;
    }

    void paint (juce::Graphics& g) override
    {
        if (!active_)
        {
            // Quiet "Protected" pill
            auto r = getLocalBounds().reduced (0, 4);
            g.setColour (juce::Colour (DesignTokens::SAFE_DIM));
            g.fillRoundedRectangle (r.toFloat(), 4.0f);
            // Dot
            const int dotD = 10;
            auto dotR = r.removeFromLeft (dotD + 12).withSizeKeepingCentre (dotD, dotD);
            g.setColour (juce::Colour (DesignTokens::SAFE_STRONG));
            g.fillEllipse (dotR.toFloat());
            // Text
            g.setFont (juce::Font (12.0f, juce::Font::bold));
            g.setColour (juce::Colour (DesignTokens::SAFE_STRONG));
            g.drawText ("Protected", r, juce::Justification::centredLeft);
            return;
        }

        // Active: deep red-orange warning
        g.fillAll (juce::Colour (DesignTokens::WARN_BG));
        g.setColour (juce::Colour (DesignTokens::WARN_MID));
        g.drawRect (getLocalBounds(), 2);
        // Left accent bar
        g.setColour (juce::Colour (DesignTokens::WARN_STRONG));
        g.fillRect (0, 0, 5, getHeight());

        auto r = getLocalBounds().withTrimmedLeft (14).reduced (0, 4);
        g.setFont (juce::Font (14.0f, juce::Font::bold));
        g.setColour (juce::Colour (DesignTokens::WARN_TEXT));
        g.drawText ("!  Do not over-clean", r.removeFromTop (22),
                    juce::Justification::centredLeft);
        g.setFont (juce::Font (11.0f));
        g.setColour (juce::Colour (DesignTokens::WARN_DETAIL));
        g.drawFittedText (reasonLine_, r.reduced (0, 1),
                          juce::Justification::centredLeft, 1);
    }

private:
    bool         active_     = false;
    juce::String reasonLine_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (OverCleanWarningPanel)
};

// ─────────────────────────────────────────────────────────────────────────────
// NoiseCharacterPanel  — three operator-facing situation rows:
//   Hum  /  Hiss  /  Air
// Replaces the misleading spectralFlatness-driven Tone gauge.
// ─────────────────────────────────────────────────────────────────────────────

class NoiseCharacterPanel : public juce::Component
{
public:
    NoiseCharacterPanel() = default;

    void setState (const FeatureState& feat, const RecommendationState& rec)
    {
        if (!feat.valid)
        {
            hum_  = { "--", juce::Colour (DesignTokens::TEXT_DISABLED) };
            hiss_ = { "--", juce::Colour (DesignTokens::TEXT_DISABLED) };
            air_  = { "--", juce::Colour (DesignTokens::TEXT_DISABLED) };
            repaint();
            return;
        }

        // ── Hum ──────────────────────────────────────────────────────────────
        // kHumBodyCollision takes priority: even if hum is elevated, warn that
        // HumSafe may thin the body.
        {
            const bool bodyOverlap = rec.valid
                && hasWarning (rec.overCleanReasons, OverCleanWarning::kHumBodyCollision);
            const bool humElev = (rec.valid && rec.humRisk) || feat.humRatio > 0.45f;
            const bool humMod  = feat.humRatio > 0.25f;

            if      (bodyOverlap)  hum_ = { "Watch (body)", juce::Colour (DesignTokens::CAUTION_STRONG) };
            else if (humElev)      hum_ = { "Elevated",     juce::Colour (DesignTokens::WARN_TEXT)      };
            else if (humMod)       hum_ = { "Watch",        juce::Colour (DesignTokens::CAUTION_MID)    };
            else                   hum_ = { "Low",          juce::Colour (DesignTokens::TEXT_SECONDARY) };
        }

        // ── Hiss ─────────────────────────────────────────────────────────────
        // kFlatHfNoHissLevel = flat HF but validated hiss estimate is near zero.
        // Do not claim "Active" in this ambiguous case.
        {
            const bool flatHfNoHiss = rec.valid
                && hasWarning (rec.overCleanReasons, OverCleanWarning::kFlatHfNoHissLevel);
            const bool hfFlat = (feat.hfMidFlatness > 0.55f || feat.hfAirFlatness > 0.55f);
            const bool hissActive = (feat.hissLevel > 0.40f)
                                 || (rec.valid && rec.hissRisk);

            if      (hissActive && !flatHfNoHiss)                hiss_ = { "Active",  juce::Colour (DesignTokens::WARN_TEXT)      };
            else if (flatHfNoHiss || (hfFlat && feat.hissLevel < 0.30f)) hiss_ = { "Unclear", juce::Colour (DesignTokens::CAUTION_STRONG) };
            else                                                 hiss_ = { "Low",     juce::Colour (DesignTokens::TEXT_SECONDARY) };
        }

        // ── Air ───────────────────────────────────────────────────────────────
        // Distinguishes musical HF air (tonal, preserve) from flat broadband
        // hiss (possible cut candidate). Defaults to Verify when ambiguous.
        {
            const bool lowHissCtx   = rec.valid
                && hasWarning (rec.overCleanReasons, OverCleanWarning::kLowHissContext);
            const bool flatHfNoHiss = rec.valid
                && hasWarning (rec.overCleanReasons, OverCleanWarning::kFlatHfNoHissLevel);
            const bool hfTonal = feat.hfAirFlatness < 0.30f && feat.hfMidFlatness < 0.30f;
            const bool cutEvidence  = (feat.hissLevel > 0.40f)
                                   && (feat.hfMidFlatness > 0.50f || feat.hfAirFlatness > 0.50f)
                                   && !lowHissCtx && !flatHfNoHiss;

            if      (lowHissCtx || (hfTonal && feat.hissLevel < 0.25f))
                air_ = { "Preserve",      juce::Colour (DesignTokens::PRESERVE_STRONG) };
            else if (cutEvidence)
                air_ = { "Cut candidate", juce::Colour (DesignTokens::CAUTION_STRONG)  };
            else
                air_ = { "Verify",        juce::Colour (DesignTokens::CAUTION_MID)     };
        }

        repaint();
    }

    void paint (juce::Graphics& g) override
    {
        constexpr int rowH  = 20;
        constexpr int gap   =  3;
        constexpr int nameW = 38;

        struct Row { const char* name; const juce::String& text; juce::Colour col; };
        const Row rows[3] = {
            { "Hum:",  hum_.first,  hum_.second  },
            { "Hiss:", hiss_.first, hiss_.second },
            { "Air:",  air_.first,  air_.second  },
        };

        int y = 0;
        for (const auto& row : rows)
        {
            auto r = juce::Rectangle<int> (0, y, getWidth(), rowH);
            g.setFont (juce::Font (11.0f, juce::Font::bold));
            g.setColour (juce::Colour (DesignTokens::TEXT_SECONDARY));
            g.drawText (row.name, r.removeFromLeft (nameW), juce::Justification::centredLeft);
            g.setFont (juce::Font (11.0f));
            g.setColour (row.col);
            g.drawText (row.text, r, juce::Justification::centredLeft);
            y += rowH + gap;
        }
    }

private:
    std::pair<juce::String, juce::Colour> hum_  { "--", juce::Colour (DesignTokens::TEXT_DISABLED) };
    std::pair<juce::String, juce::Colour> hiss_ { "--", juce::Colour (DesignTokens::TEXT_DISABLED) };
    std::pair<juce::String, juce::Colour> air_  { "--", juce::Colour (DesignTokens::TEXT_DISABLED) };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (NoiseCharacterPanel)
};

// ─────────────────────────────────────────────────────────────────────────────
// PreservationPanel  — four separate preservation rows: Body / Tail / Drone / Decay
//   Each row uses LedStatusComponent. Interpretation logic lives here so
//   DiagnosticsPage::update() only calls setState().
// ─────────────────────────────────────────────────────────────────────────────

class PreservationPanel : public juce::Component
{
public:
    PreservationPanel()
        : ledBody_  ("Body"),
          ledTail_  ("Tail"),
          ledDrone_ ("Drone"),
          ledDecay_ ("Decay")
    {
        addAndMakeVisible (ledBody_);
        addAndMakeVisible (ledTail_);
        addAndMakeVisible (ledDrone_);
        addAndMakeVisible (ledDecay_);
    }

    static constexpr int kRowH = 20;
    static constexpr int kGap  =  2;

    int getPreferredHeight() const noexcept { return 4 * kRowH + 3 * kGap; }

    void resized() override
    {
        auto r = getLocalBounds();
        ledBody_ .setBounds (r.removeFromTop (kRowH)); r.removeFromTop (kGap);
        ledTail_ .setBounds (r.removeFromTop (kRowH)); r.removeFromTop (kGap);
        ledDrone_.setBounds (r.removeFromTop (kRowH)); r.removeFromTop (kGap);
        ledDecay_.setBounds (r.removeFromTop (kRowH));
    }

    void setState (const FeatureState& feat, const RecommendationState& rec)
    {
        const juce::Colour dim { DesignTokens::TEXT_DISABLED };
        if (!feat.valid)
        {
            ledBody_ .update (false, 0.0f, "--", dim);
            ledTail_ .update (false, 0.0f, "--", dim);
            ledDrone_.update (false, 0.0f, "--", dim);
            ledDecay_.update (false, 0.0f, "--", dim);
            return;
        }

        // ── Body ─────────────────────────────────────────────────────────────
        // "Preserve" when at risk — do not use a green bar to imply safe-to-cut.
        {
            const float res = feat.resonanceBandEnergy;
            const bool atRisk = rec.valid
                && (rec.resonanceRisk
                    || hasWarning (rec.overCleanReasons, OverCleanWarning::kResonanceAtRisk));
            juce::String state;
            juce::Colour col;
            bool on;
            if (atRisk)           { state = "Preserve"; col = juce::Colour (DesignTokens::CAUTION_STRONG); on = true;  }
            else if (res > 0.30f) { state = "Present";  col = juce::Colour (DesignTokens::PRESERVE_MID);   on = true;  }
            else                  { state = "Thin";     col = juce::Colour (DesignTokens::TEXT_SECONDARY);  on = false; }
            ledBody_.update (on, res, state, col);
        }

        // ── Tail ─────────────────────────────────────────────────────────────
        // "Detected" requires tailScore evidence; risk alone is not enough.
        {
            const float ts = feat.tailScore;
            const bool tailRisk = rec.valid
                && (rec.tailRisk
                    || hasWarning (rec.overCleanReasons, OverCleanWarning::kTailAtRisk));
            juce::String state;
            juce::Colour col;
            bool on;
            float gauge;
            if (ts > 0.20f)   { state = "Detected"; col = juce::Colour (DesignTokens::PRESERVE_STRONG); on = true;  gauge = ts;          }
            else if (tailRisk) { state = "At risk";  col = juce::Colour (DesignTokens::CAUTION_STRONG);  on = true;  gauge = ts * 0.5f;   }
            else               { state = "None";     col = juce::Colour (DesignTokens::TEXT_SECONDARY);   on = false; gauge = 0.0f;        }
            ledTail_.update (on, gauge, state, col);
        }

        // ── Drone ────────────────────────────────────────────────────────────
        // structurePersistence is the primary indicator; spectralFlatness / ZCR
        // are secondary and not used in state labelling to avoid flicker.
        {
            const float sp = feat.structurePersistence;
            const bool droneOn = (sp > 0.10f);
            const bool tailRisk = rec.valid
                && (rec.tailRisk
                    || hasWarning (rec.overCleanReasons, OverCleanWarning::kTailAtRisk));
            juce::String state;
            juce::Colour col;
            bool on;
            if (droneOn && tailRisk) { state = "Protected"; col = juce::Colour (DesignTokens::PRESERVE_STRONG); on = true;  }
            else if (droneOn)        { state = "Holding";   col = juce::Colour (DesignTokens::PRESERVE_MID);   on = true;  }
            else                     { state = "None";      col = juce::Colour (DesignTokens::TEXT_SECONDARY);  on = false; }
            ledDrone_.update (on, sp, state, col);
        }

        // ── Decay ────────────────────────────────────────────────────────────
        // "Gating risk" = warning active while structural evidence is weak
        // (vulnerable zone where a gate would cut without clear musical signal).
        // "Falling" = clearly active decay slope, regardless of risk flag.
        {
            const float ter = feat.tailEnergyRatio;
            const float ds  = feat.decaySlope;
            const float ts  = feat.tailScore;
            const float sp  = feat.structurePersistence;
            const bool tailRisk = rec.valid
                && (rec.tailRisk
                    || hasWarning (rec.overCleanReasons, OverCleanWarning::kTailAtRisk));
            const bool structureWeak = (ts <= 0.20f) && (sp <= 0.10f);
            const bool gatingRisk = tailRisk && structureWeak;
            const bool falling    = (ds < -0.05f) && (ter > 0.15f);
            juce::String state;
            juce::Colour col;
            bool on;
            float gauge;
            if (gatingRisk)    { state = "Gating risk"; col = juce::Colour (DesignTokens::CAUTION_STRONG); on = true;  gauge = ter;                      }
            else if (falling)  { state = "Falling";     col = juce::Colour (DesignTokens::PRESERVE_MID);   on = true;  gauge = juce::jmin (ter, 1.0f);   }
            else               { state = "Stable";      col = juce::Colour (DesignTokens::TEXT_SECONDARY);  on = false; gauge = 0.0f;                     }
            ledDecay_.update (on, gauge, state, col);
        }
    }

private:
    LedStatusComponent ledBody_, ledTail_, ledDrone_, ledDecay_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (PreservationPanel)
};

// ─────────────────────────────────────────────────────────────────────────────
// DiagnosticsPage  — evidence clusters: Safety / Noise Character / Preservation
//                    / Motion / Recommendation / Telemetry / Evidence (collapsed)
// ─────────────────────────────────────────────────────────────────────────────

class DiagnosticsPage : public juce::Component
{
public:
    explicit DiagnosticsPage (AmpReturnNoiseFixAudioProcessor& p)
        : proc (p),
          ledAttack ("Attack"),
          hdrNoise        ("Noise Character"),
          hdrPreservation ("Preservation"),
          hdrMotion       ("Motion"),
          hdrRec          ("Recommendation"),
          hdrTelem        ("Telemetry")
    {
        addAndMakeVisible (warningPanel);
        addAndMakeVisible (noiseCharPanel);
        addAndMakeVisible (preservationPanel);
        addAndMakeVisible (ledAttack);
        addAndMakeVisible (hdrNoise);
        addAndMakeVisible (hdrPreservation);
        addAndMakeVisible (hdrMotion);
        addAndMakeVisible (hdrRec);
        addAndMakeVisible (hdrTelem);

        btnDebugToggle.setButtonText ("+ Evidence");
        btnDebugToggle.setColour (juce::TextButton::buttonColourId,  juce::Colours::transparentBlack);
        btnDebugToggle.setColour (juce::TextButton::buttonOnColourId, juce::Colours::transparentBlack);
        btnDebugToggle.setColour (juce::TextButton::textColourOffId, juce::Colour (DesignTokens::TEXT_TERTIARY));
        btnDebugToggle.setColour (juce::TextButton::textColourOnId,  juce::Colour (DesignTokens::TEXT_TERTIARY));
        addAndMakeVisible (btnDebugToggle);
        btnDebugToggle.onClick = [this] { toggleEvidence(); };

        // Recommendation labels
        lblRecMode.setFont (juce::Font (14.0f, juce::Font::bold));
        lblRecMode.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::TEXT_PRIMARY));
        addAndMakeVisible (lblRecMode);

        lblRecConf.setFont (juce::Font (12.0f));
        lblRecConf.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::TEXT_SECONDARY));
        addAndMakeVisible (lblRecConf);

        lblRecHint.setFont (juce::Font (11.0f, juce::Font::italic));
        lblRecHint.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::CAUTION_MID));
        addAndMakeVisible (lblRecHint);

        // Telemetry
        btnToggleLog.setButtonText ("Start Telemetry Log");
        btnToggleLog.setColour (juce::TextButton::buttonColourId,  juce::Colour (DesignTokens::BG_RAISED));
        btnToggleLog.setColour (juce::TextButton::textColourOffId, juce::Colour (DesignTokens::TEXT_PRIMARY));
        addAndMakeVisible (btnToggleLog);
        btnToggleLog.onClick = [this] { onToggleLog(); };

        lblTelemStatus.setFont (juce::Font (juce::Font::getDefaultMonospacedFontName(), 11.0f, juce::Font::plain));
        lblTelemStatus.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::TEXT_SECONDARY));
        lblTelemStatus.setText ("Telemetry: off", juce::dontSendNotification);
        addAndMakeVisible (lblTelemStatus);

        // Advanced Evidence debug labels
        auto initDbg = [this] (juce::Label& lbl)
        {
            lbl.setFont (juce::Font (juce::Font::getDefaultMonospacedFontName(), 10.5f, juce::Font::plain));
            lbl.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::TEXT_TERTIARY));
            addAndMakeVisible (lbl);
        };
        initDbg (lblCpuAvg);          initDbg (lblCpuMax);
        initDbg (lblCpuP95);          initDbg (lblLatency);
        initDbg (lblV2FftSize);       initDbg (lblV2MeanGain);    initDbg (lblV2SeedWeight);
        initDbg (lblHumRatio);        initDbg (lblHissLevel);     initDbg (lblResonance);
        initDbg (lblTailEnergyRatio); initDbg (lblTailScore);     initDbg (lblTransDensity);
        initDbg (lblZcr);             initDbg (lblDecaySlope);
        initDbg (lblSpectralFlatness); initDbg (lblFlatnessDelta);
        initDbg (lblStructurePersistence);
        initDbg (lblHissLevelAlt);    initDbg (lblHfMidFlatness); initDbg (lblHfAirFlatness);
        initDbg (lblHfAirToHfMidDb);
        initDbg (lblRecRisks);        initDbg (lblRecOverClean);

        setDebugVisible (false);   // evidence collapsed by default
    }

    void resized() override
    {
        auto r = getLocalBounds().reduced (12, 8);

        // ── Safety ────────────────────────────────────────────────────────────
        warningPanel.setBounds (r.removeFromTop (warningPanel.getPreferredHeight()));
        r.removeFromTop (DesignTokens::SP2);

        // ── Noise Character ───────────────────────────────────────────────────
        // noiseCharPanel: 3 rows × 20px + 2 gaps × 3px = 66px
        hdrNoise.setBounds (r.removeFromTop (DesignTokens::SECTION_H));
        r.removeFromTop (DesignTokens::SP1);
        noiseCharPanel.setBounds (r.removeFromTop (66));
        r.removeFromTop (DesignTokens::SP1);

        // ── Preservation ──────────────────────────────────────────────────────
        hdrPreservation.setBounds (r.removeFromTop (DesignTokens::SECTION_H));
        r.removeFromTop (DesignTokens::SP1);
        preservationPanel.setBounds (r.removeFromTop (preservationPanel.getPreferredHeight()));
        r.removeFromTop (DesignTokens::SP2);

        // ── Motion ────────────────────────────────────────────────────────────
        hdrMotion.setBounds (r.removeFromTop (DesignTokens::SECTION_H));
        r.removeFromTop (DesignTokens::SP1);
        ledAttack.setBounds (r.removeFromTop (26));
        r.removeFromTop (DesignTokens::SP2);

        // ── Recommendation ────────────────────────────────────────────────────
        hdrRec.setBounds (r.removeFromTop (DesignTokens::SECTION_H));
        r.removeFromTop (DesignTokens::SP1);
        lblRecMode.setBounds (r.removeFromTop (22));
        lblRecConf.setBounds (r.removeFromTop (16));
        lblRecHint.setBounds (r.removeFromTop (16));
        r.removeFromTop (DesignTokens::SP2);

        // ── Telemetry ─────────────────────────────────────────────────────────
        hdrTelem.setBounds (r.removeFromTop (DesignTokens::SECTION_H));
        r.removeFromTop (DesignTokens::SP1);
        { auto rr = r.removeFromTop (DesignTokens::BTN_H); btnToggleLog.setBounds (rr.removeFromLeft (180)); }
        r.removeFromTop (DesignTokens::SP1);
        lblTelemStatus.setBounds (r.removeFromTop (14));

        // ── Evidence toggle ───────────────────────────────────────────────────
        r.removeFromTop (DesignTokens::SP2);
        debugSeparatorY = r.getY();
        r.removeFromTop (1 + DesignTokens::SP1);
        btnDebugToggle.setBounds (r.removeFromTop (DesignTokens::SECTION_H));

        if (evidenceExpanded)
        {
            r.removeFromTop (DesignTokens::SP1);

            const int dbgRow  = 13;
            const int dbgColW = r.getWidth() / 3;

            auto dbg3 = [&] (juce::Label& a, juce::Label& b, juce::Label& c) {
                auto rr = r.removeFromTop (dbgRow);
                a.setBounds (rr.removeFromLeft (dbgColW));
                b.setBounds (rr.removeFromLeft (dbgColW));
                c.setBounds (rr);
            };

            dbg3 (lblCpuAvg,           lblCpuMax,           lblCpuP95);
            dbg3 (lblLatency,          lblV2FftSize,         lblV2MeanGain);
            dbg3 (lblV2SeedWeight,     lblHumRatio,          lblHissLevel);
            dbg3 (lblResonance,        lblTailEnergyRatio,   lblTailScore);
            dbg3 (lblTransDensity,     lblZcr,               lblDecaySlope);
            dbg3 (lblSpectralFlatness, lblFlatnessDelta,     lblStructurePersistence);
            dbg3 (lblHissLevelAlt,     lblHfMidFlatness,     lblHfAirFlatness);
            { auto rr = r.removeFromTop (dbgRow); lblHfAirToHfMidDb.setBounds (rr.removeFromLeft (dbgColW * 2)); }
            {
                auto rr = r.removeFromTop (dbgRow);
                lblRecRisks    .setBounds (rr.removeFromLeft (dbgColW * 2));
                lblRecOverClean.setBounds (rr);
            }
        }
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (DesignTokens::BG_PANEL));
        if (debugSeparatorY > 0)
        {
            g.setColour (juce::Colour (DesignTokens::BORDER_SUBTLE));
            g.drawLine (12.0f, (float) debugSeparatorY,
                        (float) (getWidth() - 12), (float) debugSeparatorY, 0.5f);
        }
    }

    void update()
    {
        const auto& feat = proc.getFeatures();
        const auto& rec  = proc.getRecommendation();

        // ── Safety: over-clean warning ────────────────────────────────────────
        const auto current = static_cast<ProcessingMode> (proc.currentMode.load());
        if (overCleanShouldBeProminent (rec, current))
        {
            juce::StringArray parts;
            if (hasWarning (rec.overCleanReasons, OverCleanWarning::kTailAtRisk))
                parts.add ("preserve tail/decay");
            if (hasWarning (rec.overCleanReasons, OverCleanWarning::kTransientAtRisk))
                parts.add ("attack may clip");
            if (hasWarning (rec.overCleanReasons, OverCleanWarning::kResonanceAtRisk))
                parts.add ("body/sustain at risk");
            if (hasWarning (rec.overCleanReasons, OverCleanWarning::kLowHissContext))
                parts.add ("low hiss: avoid HF cut");
            if (hasWarning (rec.overCleanReasons, OverCleanWarning::kFlatHfNoHissLevel))
                parts.add ("verify hiss before cutting air");
            if (hasWarning (rec.overCleanReasons, OverCleanWarning::kHumBodyCollision))
                parts.add ("hum overlaps body");
            warningPanel.setWarning (true, parts.joinIntoString ("  \xc2\xb7  "));
        }
        else
        {
            warningPanel.setWarning (false, {});
        }

        // ── Noise Character ───────────────────────────────────────────────────
        noiseCharPanel.setState (feat, rec);

        if (feat.valid)
        {
            // ── Preservation ──────────────────────────────────────────────────
            preservationPanel.setState (feat, rec);

            // ── Motion: Attack ────────────────────────────────────────────────
            {
                const float td = feat.transientDensity;
                juce::String state;
                juce::Colour c;
                bool         on;
                if (td > 0.40f)      { state = "Active";  c = juce::Colour (DesignTokens::CAUTION_STRONG); on = true;  }
                else if (td > 0.20f) { state = "Present"; c = juce::Colour (DesignTokens::PRESERVE_MID);   on = true;  }
                else                 { state = "Stable";  c = juce::Colour (DesignTokens::TEXT_SECONDARY);  on = false; }
                ledAttack.update (on, td, state, c);
            }
        }

        // ── Recommendation ────────────────────────────────────────────────────
        if (rec.valid)
        {
            const juce::Colour modeColour =
                rec.confidence > 0.70f ? juce::Colour (DesignTokens::SAFE_STRONG)
              : rec.confidence > 0.40f ? juce::Colour (DesignTokens::CAUTION_STRONG)
                                       : juce::Colour (DesignTokens::WARN_TEXT);
            lblRecMode.setColour (juce::Label::textColourId, modeColour);
            lblRecMode.setText ("Recommended:  " + processingModeName (rec.recommendedMode),
                                juce::dontSendNotification);

            const int confPct = (int) std::round (rec.confidence * 100.0f);
            const juce::String confLabel = rec.confidence > 0.70f ? "High"
                                         : rec.confidence > 0.40f ? "Medium" : "Low";
            lblRecConf.setText ("Confidence:  " + confLabel + "  (" + juce::String (confPct) + "%)",
                                juce::dontSendNotification);

            const int curMode = proc.currentMode.load();
            const int recMode = static_cast<int> (rec.recommendedMode);
            if (curMode != recMode)
            {
                lblRecHint.setText ("Current: "
                                    + processingModeName (static_cast<ProcessingMode> (curMode))
                                    + "  \xe2\x80\x94  consider switching",
                                    juce::dontSendNotification);
                lblRecHint.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::CAUTION_MID));
            }
            else
            {
                lblRecHint.setText ("Mode aligned", juce::dontSendNotification);
                lblRecHint.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::SAFE_MID));
            }
        }
        else
        {
            lblRecMode.setText ("Recommended:  --", juce::dontSendNotification);
            lblRecConf.setText ("Confidence:  --",  juce::dontSendNotification);
            lblRecHint.setText ("",                 juce::dontSendNotification);
        }

        // ── Telemetry button sync ─────────────────────────────────────────────
        if (proc.isEvaluationLogging())
        {
            btnToggleLog.setButtonText ("Stop Telemetry Log");
            btnToggleLog.setColour (juce::TextButton::buttonColourId, juce::Colour (0xFF3E0E00));
            if (!telemFailed)
            {
                lblTelemStatus.setText ("Telemetry: logging", juce::dontSendNotification);
                lblTelemStatus.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::WARN_TEXT));
            }
        }
        else if (!telemFailed)
        {
            btnToggleLog.setButtonText ("Start Telemetry Log");
            btnToggleLog.setColour (juce::TextButton::buttonColourId, juce::Colour (DesignTokens::BG_RAISED));
            lblTelemStatus.setText ("Telemetry: off", juce::dontSendNotification);
            lblTelemStatus.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::TEXT_SECONDARY));
        }

        // ── Advanced Evidence: debug labels ──────────────────────────────────
        auto f2 = [] (float v) { return juce::String (v, 2); };
        auto f3 = [] (float v) { return juce::String (v, 3); };

        lblCpuAvg .setText ("avg: "  + f2 (proc.cpuMsAvg.load())     + " ms", juce::dontSendNotification);
        lblCpuMax .setText ("max: "  + f2 (proc.cpuMsMax.load())     + " ms", juce::dontSendNotification);
        lblCpuP95 .setText ("p95: "  + f2 (proc.cpuMsP95.load())     + " ms", juce::dontSendNotification);
        lblLatency.setText ("lat: "  + f2 (proc.estLatencyMs.load()) + " ms", juce::dontSendNotification);

        const int fftSz = proc.v2FftSize.load();
        lblV2FftSize  .setText (fftSz > 0 ? "fft: "  + juce::String (fftSz)          : "fft: --",  juce::dontSendNotification);
        lblV2MeanGain .setText (fftSz > 0 ? "gain: " + f2 (proc.v2MeanGain.load())   : "gain: --", juce::dontSendNotification);
        lblV2SeedWeight.setText(fftSz > 0 ? "seed: " + f2 (proc.v2SeedWeight.load()) : "seed: --", juce::dontSendNotification);

        if (feat.valid)
        {
            lblHumRatio       .setText ("hum: "    + f3 (feat.humRatio),            juce::dontSendNotification);
            lblHissLevel      .setText ("hiss: "   + f3 (feat.hissLevel),           juce::dontSendNotification);
            lblResonance      .setText ("res: "    + f3 (feat.resonanceBandEnergy), juce::dontSendNotification);
            lblTailEnergyRatio.setText ("tail_e: " + f3 (feat.tailEnergyRatio),     juce::dontSendNotification);
            lblTailScore      .setText ("ts: "     + f3 (feat.tailScore),           juce::dontSendNotification);
            lblTransDensity   .setText ("trans: "  + f3 (feat.transientDensity),    juce::dontSendNotification);
            lblZcr            .setText ("zcr: "    + f3 (feat.zeroCrossingRate),    juce::dontSendNotification);
            lblDecaySlope     .setText ("decay: "  + f3 (feat.decaySlope),          juce::dontSendNotification);
            lblSpectralFlatness.setText    ("flat: "      + f3 (feat.spectralFlatness),       juce::dontSendNotification);
            lblFlatnessDelta  .setText     ("flat_d: "   + f3 (feat.flatnessDelta),           juce::dontSendNotification);
            lblStructurePersistence.setText ("structure: " + f3 (feat.structurePersistence),  juce::dontSendNotification);
            lblHissLevelAlt   .setText ("hiss_alt: " + f3 (feat.hissLevelAlt),                juce::dontSendNotification);
            lblHfMidFlatness  .setText ("hfMid: "    + f3 (feat.hfMidFlatness),               juce::dontSendNotification);
            lblHfAirFlatness  .setText ("hfAir: "    + f3 (feat.hfAirFlatness),               juce::dontSendNotification);
            lblHfAirToHfMidDb .setText ("airDb: "    + f2 (feat.hfAirToHfMidEnergyDb) + " dB", juce::dontSendNotification);
        }
        else
        {
            for (auto* l : { &lblHumRatio, &lblHissLevel, &lblResonance, &lblTailEnergyRatio,
                              &lblTailScore, &lblTransDensity, &lblZcr, &lblDecaySlope,
                              &lblSpectralFlatness, &lblFlatnessDelta, &lblStructurePersistence,
                              &lblHissLevelAlt, &lblHfMidFlatness, &lblHfAirFlatness, &lblHfAirToHfMidDb })
                l->setText ("--", juce::dontSendNotification);
        }

        if (rec.valid)
        {
            juce::String risks;
            if (rec.humRisk)       risks += "hum ";
            if (rec.hissRisk)      risks += "hiss ";
            if (rec.tailRisk)      risks += "tail ";
            if (rec.transientRisk) risks += "trans ";
            if (rec.resonanceRisk) risks += "res ";
            lblRecRisks.setText ("r:" + (risks.isEmpty() ? "none" : risks.trimEnd()),
                                 juce::dontSendNotification);

            if (rec.doNotOverClean)
            {
                juce::String flags;
                if (hasWarning (rec.overCleanReasons, OverCleanWarning::kTailAtRisk))
                    flags += "TailRisk ";
                if (hasWarning (rec.overCleanReasons, OverCleanWarning::kTransientAtRisk))
                    flags += "TransRisk ";
                if (hasWarning (rec.overCleanReasons, OverCleanWarning::kResonanceAtRisk))
                    flags += "ResRisk ";
                if (hasWarning (rec.overCleanReasons, OverCleanWarning::kLowHissContext))
                    flags += "LowHiss ";
                if (hasWarning (rec.overCleanReasons, OverCleanWarning::kFlatHfNoHissLevel))
                    flags += "FlatHf ";
                if (hasWarning (rec.overCleanReasons, OverCleanWarning::kHumBodyCollision))
                    flags += "HumBody ";
                lblRecOverClean.setText ("oc: " + flags.trimEnd(), juce::dontSendNotification);
                lblRecOverClean.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::WARN_TEXT));
            }
            else
            {
                lblRecOverClean.setText ("oc: none", juce::dontSendNotification);
                lblRecOverClean.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::TEXT_TERTIARY));
            }
        }
        else
        {
            lblRecRisks    .setText ("r: --",  juce::dontSendNotification);
            lblRecOverClean.setText ("oc: --", juce::dontSendNotification);
        }
    }

private:
    void onToggleLog()
    {
        if (proc.isEvaluationLogging())
        {
            proc.stopEvaluationLog();
            telemFailed = false;
            lblTelemStatus.setText ("Telemetry: off", juce::dontSendNotification);
            lblTelemStatus.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::TEXT_SECONDARY));
            return;
        }

        auto telemDir = juce::File::getSpecialLocation (juce::File::userDocumentsDirectory)
                            .getChildFile ("AmpReturnNoiseFix")
                            .getChildFile ("Telemetry");
        telemDir.createDirectory();
        const auto ts          = juce::Time::getCurrentTime().formatted ("%Y%m%d_%H%M%S");
        const auto defaultFile = telemDir.getChildFile ("AmpReturnNoiseFix_" + ts + ".csv");

        fileChooser = std::make_shared<juce::FileChooser> (
            "Save Telemetry CSV", defaultFile, "*.csv");

        const auto flags = juce::FileBrowserComponent::saveMode
                         | juce::FileBrowserComponent::canSelectFiles;

        fileChooser->launchAsync (flags, [this] (const juce::FileChooser& fc)
        {
            const auto f = fc.getResult();
            if (f == juce::File())
                return;

            telemFailed = false;
            if (!proc.startEvaluationLog (f, "manual_session", "", false))
            {
                telemFailed = true;
                lblTelemStatus.setText ("Telemetry: failed to start", juce::dontSendNotification);
                lblTelemStatus.setColour (juce::Label::textColourId, juce::Colour (DesignTokens::WARN_STRONG));
            }
        });
    }

    AmpReturnNoiseFixAudioProcessor& proc;

    // ── Performer-facing clusters ─────────────────────────────────────────────
    OverCleanWarningPanel warningPanel;
    NoiseCharacterPanel   noiseCharPanel;
    PreservationPanel     preservationPanel;
    LedStatusComponent    ledAttack;

    // ── Cluster section headers ───────────────────────────────────────────────
    SectionHeaderComponent hdrNoise, hdrPreservation, hdrMotion;
    SectionHeaderComponent hdrRec, hdrTelem;

    // ── Evidence toggle ───────────────────────────────────────────────────────
    juce::TextButton btnDebugToggle;
    bool             evidenceExpanded = false;

    // ── Recommendation ────────────────────────────────────────────────────────
    juce::Label lblRecMode, lblRecConf, lblRecHint;

    // ── Telemetry ─────────────────────────────────────────────────────────────
    juce::TextButton btnToggleLog;
    juce::Label      lblTelemStatus;
    bool             telemFailed = false;
    std::shared_ptr<juce::FileChooser> fileChooser;

    // ── Advanced Evidence (debug) ─────────────────────────────────────────────
    juce::Label lblCpuAvg, lblCpuMax, lblCpuP95, lblLatency;
    juce::Label lblV2FftSize, lblV2MeanGain, lblV2SeedWeight;
    juce::Label lblHumRatio, lblHissLevel, lblResonance;
    juce::Label lblTailEnergyRatio, lblTailScore;
    juce::Label lblTransDensity, lblZcr, lblDecaySlope;
    juce::Label lblSpectralFlatness, lblFlatnessDelta, lblStructurePersistence;
    juce::Label lblHissLevelAlt, lblHfMidFlatness, lblHfAirFlatness, lblHfAirToHfMidDb;
    juce::Label lblRecRisks, lblRecOverClean;

    int debugSeparatorY = 0;

    void setDebugVisible (bool v)
    {
        for (auto* l : { &lblCpuAvg, &lblCpuMax, &lblCpuP95, &lblLatency,
                          &lblV2FftSize, &lblV2MeanGain, &lblV2SeedWeight,
                          &lblHumRatio, &lblHissLevel, &lblResonance,
                          &lblTailEnergyRatio, &lblTailScore, &lblTransDensity,
                          &lblZcr, &lblDecaySlope, &lblSpectralFlatness,
                          &lblFlatnessDelta, &lblStructurePersistence,
                          &lblHissLevelAlt, &lblHfMidFlatness, &lblHfAirFlatness,
                          &lblHfAirToHfMidDb, &lblRecRisks, &lblRecOverClean })
            l->setVisible (v);
    }

    void toggleEvidence()
    {
        evidenceExpanded = !evidenceExpanded;
        btnDebugToggle.setButtonText (evidenceExpanded ? "- Evidence" : "+ Evidence");
        setDebugVisible (evidenceExpanded);
        resized();
    }

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (DiagnosticsPage)
};

// ─────────────────────────────────────────────────────────────────────────────
// AmpReturnNoiseFixAudioProcessorEditor
//
//  Size: 900 x 580
//    header (54px)  — GlobalHeaderComponent
//    tabs   (rest)  — Live Assist | Diagnostics
// ─────────────────────────────────────────────────────────────────────────────

class AmpReturnNoiseFixAudioProcessorEditor : public juce::AudioProcessorEditor,
                                              private juce::Timer
{
public:
    explicit AmpReturnNoiseFixAudioProcessorEditor (AmpReturnNoiseFixAudioProcessor& p)
        : juce::AudioProcessorEditor (&p), processor (p), header (p)
    {
        setLookAndFeel (&laf);
        setSize (1120, 780);

        addAndMakeVisible (header);

        auto* la = new LiveAssistPage  (processor);
        auto* dp = new DiagnosticsPage (processor);
        liveAssist  = la;
        diagnostics = dp;

        tabs.addTab ("Live Assist",  juce::Colour (DesignTokens::BG_PANEL), la, true);
        tabs.addTab ("Diagnostics",  juce::Colour (DesignTokens::BG_DEEP), dp, true);
        addAndMakeVisible (tabs);

        startTimerHz (12);
        resized();
    }

    ~AmpReturnNoiseFixAudioProcessorEditor() override
    {
        setLookAndFeel (nullptr);
        stopTimer();
    }

    void resized() override
    {
        auto r = getLocalBounds();
        header.setBounds (r.removeFromTop (48));
        tabs  .setBounds (r);
    }

private:
    void timerCallback() override
    {
        header.update();
        if (liveAssist)  liveAssist ->update();
        if (diagnostics) diagnostics->update();
    }

    AmpReturnNoiseFixAudioProcessor& processor;

    ProductLookAndFeel laf;
    GlobalHeaderComponent header;

    LiveAssistPage*   liveAssist  = nullptr;
    DiagnosticsPage*  diagnostics = nullptr;
    juce::TabbedComponent tabs { juce::TabbedButtonBar::TabsAtTop };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (AmpReturnNoiseFixAudioProcessorEditor)
};
