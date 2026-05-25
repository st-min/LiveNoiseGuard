#pragma once
#include <juce_dsp/juce_dsp.h>

struct HPF {
    void prepare (const juce::dsp::ProcessSpec& spec) {
        f.prepare(spec);
        update(70.0f, 0.707f, spec.sampleRate);
    }
    void reset() { f.reset(); }

    void update(float cutoffHz, float q, double sr) {
        auto coeffs = juce::dsp::IIR::Coefficients<float>::makeHighPass(sr, cutoffHz, q);
        f.coefficients = coeffs;
    }

    void process(juce::AudioBuffer<float>& b) {
        juce::dsp::AudioBlock<float> block (b);
        juce::dsp::ProcessContextReplacing<float> ctx (block);
        f.process(ctx);
    }

    juce::dsp::IIR::Filter<float> f;
};
