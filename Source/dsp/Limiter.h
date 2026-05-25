#pragma once
#include <juce_dsp/juce_dsp.h>

struct SimpleLimiter {
    void prepare (const juce::dsp::ProcessSpec& spec) {
        sr = spec.sampleRate; ch = (int) spec.numChannels;
        setParams(-0.8f, 60.f, 1.0f);
        delay.assign(ch, {});
        env.assign(ch, 1.0f);
        resizeDelay();
    }
    void reset() { for (auto& d : delay) d.clear(); std::fill(env.begin(), env.end(), 1.0f); }

    void setParams(float ceilingDb, float releaseMs, float lookaheadMs) {
        ceiling = juce::Decibels::decibelsToGain(ceilingDb);
        relCoeff = std::exp(-1.0f / ((releaseMs * 0.001f) * (float)sr ));
        lookahead = juce::jlimit(0.0f, 10.0f, lookaheadMs);
        resizeDelay();
    }

    void process(juce::AudioBuffer<float>& buf) {
        int n = buf.getNumSamples();
        for (int c = 0; c < buf.getNumChannels(); ++c) {
            auto* x = buf.getWritePointer(c);
            auto& q = delay[c];
            for (int i = 0; i < n; ++i) {
                q.push(x[i]);
                float in = x[i];
                float peak = std::abs(in);
                float needed = (peak > 0.f) ? juce::jmin(1.0f, ceiling / peak) : 1.0f;
                float targetEnv = juce::jmin(env[c], needed);
                env[c] = targetEnv + relCoeff * (env[c] - targetEnv);
                float y = q.pop() * env[c];
                y = juce::jlimit(-ceiling, ceiling, y);
                x[i] = y;
            }
        }
    }

private:
    struct LAQueue {
        void resize(int sz) { buf.assign(sz, 0.0f); w=0; r=0; }
        void clear() { std::fill(buf.begin(), buf.end(), 0.0f); w=r=0; }
        void push(float v){ buf[w]=v; w = (w+1)%buf.size(); }
        float pop(){ float v = buf[r]; r = (r+1)%buf.size(); return v; }
        std::vector<float> buf; int w{0}, r{0};
    };

    void resizeDelay(){
        int laSamples = (int) std::round(lookahead * 0.001 * sr);
        laSamples = juce::jmax(1, laSamples);
        for (auto& d : delay) d.resize(laSamples);
    }

    double sr {44100.0}; int ch {2};
    float ceiling {0.99f}; float relCoeff {0.999f}; float lookahead {1.0f};
    std::vector<LAQueue> delay; std::vector<float> env;
};
