#pragma once
#include <juce_dsp/juce_dsp.h>

struct NoiseGate {
    void prepare (const juce::dsp::ProcessSpec& spec) {
        sr = spec.sampleRate; ch = (int) spec.numChannels;
        env.assign(ch, 0.0f); openState.assign(ch, false);
        setParams(-45.f, 6.f, 2.f, 120.f, -60.f);
    }
    void reset() { std::fill(env.begin(), env.end(), 0.0f); std::fill(openState.begin(), openState.end(), false); }

    void setParams(float threshDb, float hystDb, float attMs, float relMs, float floorDb) {
        thrOpen  = juce::Decibels::decibelsToGain(threshDb);
        thrClose = juce::Decibels::decibelsToGain(threshDb - hystDb);
        aCoeff = std::exp(-1.0f / ((attMs  * 0.001f) * (float)sr ));
        rCoeff = std::exp(-1.0f / ((relMs  * 0.001f) * (float)sr ));
        floor  = juce::Decibels::decibelsToGain(floorDb);
    }

    void process(juce::AudioBuffer<float>& buf) {
        const int n = buf.getNumSamples();
        for (int c = 0; c < buf.getNumChannels(); ++c) {
            auto* x = buf.getWritePointer(c);
            for (int i = 0; i < n; ++i) {
                float rect = std::abs(x[i]);
                float coeff = (rect > env[c]) ? aCoeff : rCoeff;
                env[c] = rect + coeff * (env[c] - rect);
                if (!openState[c] && env[c] >= thrOpen)  openState[c] = true;
                if ( openState[c] && env[c] <= thrClose) openState[c] = false;
                float g = openState[c] ? 1.0f : floor;
                x[i] *= g;
            }
        }
    }

private:
    double sr {44100.0}; int ch {2};
    std::vector<float> env; std::vector<bool> openState;
    float thrOpen {0.01f}, thrClose {0.005f}, aCoeff {0.99f}, rCoeff {0.999f}, floor {0.0f};
};
