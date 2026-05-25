#include "PluginProcessor.h"
#ifndef RENDERER_BUILD
#include "PluginEditor.h"
#endif
#include <algorithm>

// ===================== 유틸 ==========================
static void nthQuantileInPlace (float* data, int n, float q)
{
    // q ∈ [0,1], 0.5=median. 간단 nth_element (짝수시 하한 사용)
    q = juce::jlimit (0.0f, 1.0f, q);
    int idx = (int) std::floor (q * (n - 1));
    std::nth_element (data, data + idx, data + n);
    // data[idx] 가 분위수 근사
}

// ================== Processor ========================

AmpReturnNoiseFixAudioProcessor::AmpReturnNoiseFixAudioProcessor()
: juce::AudioProcessor (BusesProperties().withInput  ("Input",  juce::AudioChannelSet::stereo(), true)
                                         .withOutput ("Output", juce::AudioChannelSet::stereo(), true))
, apvts (*this, nullptr, "PARAMS", createLayout())
{
}

bool AmpReturnNoiseFixAudioProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
    return layouts.getMainInputChannelSet()  == juce::AudioChannelSet::stereo()
        && layouts.getMainOutputChannelSet() == juce::AudioChannelSet::stereo();
}

void AmpReturnNoiseFixAudioProcessor::prepareToPlay (double sampleRate, int samplesPerBlock)
{
    juce::dsp::ProcessSpec spec { sampleRate,
                                  (juce::uint32) samplesPerBlock,
                                  (juce::uint32) getTotalNumOutputChannels() };

    gate.prepare (spec);
    hpf.prepare  (spec);
    limiter.prepare (spec);

    // Analyze 초기화
    spectrumFifo.setSize (1, kFftSize / 2);
    spectrumFifo.clear();
    spectrumReady.store (false);

    window = std::make_unique<juce::dsp::WindowingFunction<float>>(
                kFftSize, juce::dsp::WindowingFunction<float>::hann);

    timeDomainBuffer.assign (kFftSize, 0.0f);
    fifoBuffer.assign       (kFftSize, 0.0f);
    fifoIndex = 0;
    fftFreqBuffer.assign     (kFftSize, std::complex<float> {});
    fftMagLinBuffer.assign   (kFftSize / 2, 0.0f);
    capQuantileScratch.assign (kHistFrames, 0.0f);
    p95Counter = 0;

    noiseProfile.assign (kFftSize / 2, 0.0f);
    hasNoiseProfile.store (false);

    capHist.assign (kHistFrames * (kFftSize / 2), 0.0f);
    capWrite = 0; capCount = 0;

    featureExtractor.prepare (sampleRate, kFftSize);
    modeRecommender.prepare  (sampleRate, kFftSize);

    // Intentionally do NOT reset currentMode here — survives prepareToPlay calls.
    backendPeg.prepare      (sampleRate, samplesPerBlock, getTotalNumOutputChannels());
    backendHumSafe.prepare  (sampleRate, samplesPerBlock, getTotalNumOutputChannels());
    backendHissSafe.prepare (sampleRate, samplesPerBlock, getTotalNumOutputChannels());
    backendTailSafe.prepare (sampleRate, samplesPerBlock, getTotalNumOutputChannels());
    backendBalanced.prepare (sampleRate, samplesPerBlock, getTotalNumOutputChannels());
    activeBackend  = nullptr;
    activeMode     = -1;
    fadeOutBackend = nullptr;
    fadeOutMode    = -1;
    xfadeScratch.setSize (getTotalNumOutputChannels(), juce::jmax (samplesPerBlock, 1));
    xfadeScratch.clear();
    levelMatchRef.setSize (getTotalNumOutputChannels(), juce::jmax (samplesPerBlock, 1));
    levelMatchRef.clear();
    levelMatchGain = 1.0f;
    modeAlignDelay.setSize (getTotalNumOutputChannels() * 6, kGlobalLatencySamples);
    modeAlignDelay.clear();
    for (auto& modeWrites : modeAlignWrite)
        for (auto& w : modeWrites)
            w = 0;
    xfadePos = 0;
    xfadeLen = 0;

    // CPU 초기화
    cpuMsAvg.store (0.0f); cpuMsMax.store (0.0f); cpuMsP95.store (0.0f);
    for (int i=0;i<kCpuWin;++i) cpuRing[i]=0.0f; cpuHead=0; cpuFilled=0;
    estLatencyMs.store (0.0f);
    v2MeanGain.store (1.0f); v2SeedWeight.store (0.0f); v2FftSize.store (0);
    v2MeanGainLow.store (1.0f); v2MeanGainHfMid.store (1.0f);
    v2MeanGainHfAir.store (1.0f); v2FloorDominatedFraction.store (0.0f);
    v2MeanFloorHfMid.store (1.0f); v2FloorDominatedFractionHfMid.store (0.0f);
    v2MeanFloorHfAir.store (1.0f); v2FloorDominatedFractionHfAir.store (0.0f);
    v2FloorWinHfBaseFraction.store (0.0f); v2FloorWinHfStructureFraction.store (0.0f);
    v2FloorWinHfLowZcrFraction.store (0.0f); v2FloorWinHfDecayFraction.store (0.0f);
    v2FloorWinHfTonalFraction.store (0.0f); v2FloorWinHfTransientFraction.store (0.0f);
    v2FloorWinHfThresholdFraction.store (0.0f);
    v2ActualWetMix.store (0.0f); v2DryPathRms.store (0.0f);
    v2WetPathRms.store (0.0f); v2PostMixRms.store (0.0f);
    pendingLatencySamples.store (kGlobalLatencySamples, std::memory_order_relaxed);
    setLatencySamples (kGlobalLatencySamples);

    // Reset telemetry state; leave logging active if already running (e.g. DAW restart).
    totalSamplesProcessed = 0;
    telemetryFramePending = false;
    lastLoggedMode        = -1;  // re-arm mode-change detection for the new session

    // Auto-routing holdoff: require the desired state to hold for >=100 ms before switching.
    autoActiveState   = 0;
    autoLastDesired   = 0;
    autoHoldoffCount  = 0;
    autoHoldoffThresh = (int) (0.1 * sampleRate);
    resolvedRoutingState.store (0);

    // Silence-aware CPU bypass: 2 s of digital silence required before sleeping.
    silenceHoldoffSamples = (int) (2.0 * sampleRate);
    silenceCounter = 0;
    sleepActive    = false;
    cpuSleepActive.store (false);

    // PEG 디버그 초기화
    pegDebugValid.store (false);
    for (int b = 0; b < kPegNumBands; ++b)
    {
        pegBandNoise [b] = -120.0f;
        pegBandEnergy[b] = -120.0f;
        pegBandGain  [b] = 0.0f;
    }
}

static int latencyForMode (ProcessingMode mode) noexcept
{
    switch (mode)
    {
        case ProcessingMode::HissSafe: return HissSafeBackend::kHissSafeFftSize - 1;
        case ProcessingMode::TailSafe: return TailSafeBackend::kTailSafeFftSize - 1;
        case ProcessingMode::Balanced: return BalancedBackend::kBalancedFftSize  - 1;
        default: return 0;
    }
}

static int alignmentDelayForMode (ProcessingMode mode) noexcept
{
    return juce::jmax (0, AmpReturnNoiseFixAudioProcessor::kGlobalLatencySamples - latencyForMode (mode));
}

static float blockRmsForFade (const juce::AudioBuffer<float>& buffer, int numChannels, int numSamples) noexcept
{
    if (numChannels <= 0 || numSamples <= 0)
        return 0.0f;

    double sum = 0.0;
    for (int ch = 0; ch < numChannels; ++ch)
    {
        const float* p = buffer.getReadPointer (ch);
        for (int i = 0; i < numSamples; ++i)
            sum += (double) p[i] * (double) p[i];
    }

    return std::sqrt ((float) (sum / (double) (numChannels * numSamples)));
}

void AmpReturnNoiseFixAudioProcessor::applyModeAlignmentDelay (juce::AudioBuffer<float>& buffer,
                                                               ProcessingMode mode) noexcept
{
    const int delay = alignmentDelayForMode (mode);
    if (delay <= 0 || modeAlignDelay.getNumSamples() < delay)
        return;

    const int modeIdx = juce::jlimit (0, 5, static_cast<int> (mode));
    const int nCh = juce::jmin (buffer.getNumChannels(), getTotalNumOutputChannels(), 2);
    const int n = buffer.getNumSamples();

    for (int ch = 0; ch < nCh; ++ch)
    {
        const int delayCh = modeIdx * getTotalNumOutputChannels() + ch;
        if (delayCh >= modeAlignDelay.getNumChannels())
            continue;

        float* data = buffer.getWritePointer (ch);
        float* dly  = modeAlignDelay.getWritePointer (delayCh);
        int w = modeAlignWrite[modeIdx][ch];

        for (int i = 0; i < n; ++i)
        {
            const float delayed = dly[w];
            dly[w] = data[i];
            data[i] = delayed;
            if (++w >= delay)
                w = 0;
        }

        modeAlignWrite[modeIdx][ch] = w;
    }
}

void AmpReturnNoiseFixAudioProcessor::applyOutputLevelMatch (juce::AudioBuffer<float>& buffer,
                                                             const juce::AudioBuffer<float>& reference,
                                                             ProcessingMode mode,
                                                             bool fast) noexcept
{
    const int n = buffer.getNumSamples();
    const int nCh = juce::jmin (buffer.getNumChannels(), reference.getNumChannels(), getTotalNumOutputChannels());
    if (n <= 0 || nCh <= 0)
        return;

    float target = 1.0f;

    if (mode != ProcessingMode::Bypass)
    {
        const float refRms = blockRmsForFade (reference, nCh, n);
        const float outRms = blockRmsForFade (buffer,    nCh, n);

        // Match only real playing levels. Below this, boosting would raise idle
        // noise or reverb decay instead of fixing mode-to-mode loudness.
        if (refRms > 3.0e-3f && outRms > 1.0e-5f)
        {
            float maxBoost = 1.35f;
            if (mode == ProcessingMode::HumSafe)
                maxBoost = 1.20f;
            else if (mode == ProcessingMode::PegBaseline)
                maxBoost = 1.60f;

            target = juce::jlimit (0.80f, maxBoost, refRms / outRms);
        }
    }

    const float alpha = fast ? 0.25f : 0.08f;
    const float startGain = levelMatchGain;
    const float endGain = startGain + alpha * (target - startGain);

    if (std::abs (endGain - 1.0f) < 0.001f && std::abs (startGain - 1.0f) < 0.001f)
    {
        levelMatchGain = 1.0f;
        return;
    }

    for (int ch = 0; ch < nCh; ++ch)
        buffer.applyGainRamp (ch, 0, n, startGain, endGain);

    levelMatchGain = endGain;
}

// NOTE — backend activation and retained state:
// Backends are prebuilt instances (no heap allocation on switch). When a backend becomes
// inactive it retains its internal state (OLA overlap buffers, noise PSD tracker, IIR
// filter state). When reactivated, it resumes from that state rather than starting cold.
//
// Retained state is intentional for short toggles (e.g., bypass→mode→bypass): it avoids
// the PSD tracker cold-start artefact and OLA discontinuity that would occur on a full
// reset. For long inactivity the state can become stale, but this is currently accepted.
//
// TODO (warm-start): For production use, define an activation reset policy per backend —
// probably gated on how long the backend was inactive (e.g., reset if inactive > 2 s).
// STFT/OLA backends (HissSafe, TailSafe, Balanced) are the highest-risk cases because
// their OLA accumulation buffers carry audible artefacts if the overlap phase is stale.
// Implement via IProcessingBackend::activationReset() called here before setting
// activeBackend, after the new mode is selected.
void AmpReturnNoiseFixAudioProcessor::updateBackendIfNeeded()
{
    const int modeIdx = currentMode.load();
    if (modeIdx == activeMode)
        return;

    const auto newMode = static_cast<ProcessingMode> (modeIdx);

    // If a prior crossfade is still running, cancel it cleanly — cutting it short
    // is less harmful than layering a second crossfade on top of an incomplete one.
    if (xfadePos < xfadeLen)
    {
        fadeOutBackend = nullptr;
        fadeOutMode    = -1;
        xfadePos = 0;
        xfadeLen = 0;
    }

    fadeOutBackend = activeBackend;
    fadeOutMode    = activeMode;

    // TailSafe carries the longest STFT latency, so give it more blend time.
    // 40 ms gives the 1024-point OLA path enough room to warm into the blend.
    const bool tailInvolved = (newMode == ProcessingMode::TailSafe)
        || (activeMode != -1 && static_cast<ProcessingMode> (activeMode) == ProcessingMode::TailSafe);
    const float xfadeMs = tailInvolved ? 40.0f : 10.0f;

    // Skip crossfade on first activation (activeMode == -1) — nothing to blend from.
    xfadeLen = (activeMode == -1)
             ? 0
             : (int) std::round (xfadeMs * 0.001 * getSampleRate());
    xfadePos = 0;

    activeMode = modeIdx;
    switch (newMode)
    {
        case ProcessingMode::PegBaseline: activeBackend = &backendPeg;      break;
        case ProcessingMode::HumSafe:     activeBackend = &backendHumSafe;  break;
        case ProcessingMode::HissSafe:    activeBackend = &backendHissSafe; break;
        case ProcessingMode::TailSafe:    activeBackend = &backendTailSafe; break;
        case ProcessingMode::Balanced:    activeBackend = &backendBalanced; break;
        case ProcessingMode::Bypass:
        default:                          activeBackend = nullptr;           break;
    }

    // Commercial-host-safe policy: report the maximum processing latency at all times.
    // Shorter-latency modes are internally delayed by applyModeAlignmentDelay().
    pendingLatencySamples.store (kGlobalLatencySamples, std::memory_order_relaxed);
    triggerAsyncUpdate();
}

void AmpReturnNoiseFixAudioProcessor::dispatchProcessing (juce::AudioBuffer<float>& buffer,
                                                          juce::MidiBuffer& midi)
{
    const auto mode = static_cast<ProcessingMode> (activeMode);

    // Unified NoiseFrameView — all fields populated so PEG and v2 backends both work
    // correctly, including during crossfade when both run simultaneously.
    NoiseFrameView nv;
    nv.sampleRate  = getSampleRate();
    nv.fftSize     = kFftSize;
    nv.numBins     = kFftSize / 2;
    nv.profile     = hasNoiseProfile ? noiseProfile.data() : nullptr;
    nv.hasProfile  = hasNoiseProfile.load();
    nv.features    = &featureExtractor.getFeatures();
    if (auto* p = apvts.getRawParameterValue ("pegReduceDb")) nv.pegReduceDb = p->load();
    if (auto* p = apvts.getRawParameterValue ("pegQuantile")) nv.pegQuantile = p->load();
    nv.pegWetMix       = 0.85f;
    nv.hasCustomParams = true;
    if (auto* p = apvts.getRawParameterValue ("releaseMs"))      nv.releaseMs      = p->load();
    if (auto* p = apvts.getRawParameterValue ("thresholdDb"))    nv.thresholdDb    = p->load();
    if (auto* p = apvts.getRawParameterValue ("highBandGainDb")) nv.highBandGainDb = p->load();
    if (auto* p = apvts.getRawParameterValue ("wetMix"))         nv.wetMix         = p->load();

    // PEG debug output only during steady-state PEG — not during crossfade, because
    // both backends run simultaneously then and the arrays would receive mixed writes.
    // PEG's null-pointer guard in ProfileEnergyGate means leaving dbg* null is safe.
    if (mode == ProcessingMode::PegBaseline && xfadePos >= xfadeLen)
    {
        nv.dbgNumBands   = kPegNumBands;
        nv.dbgBandNoise  = pegBandNoise;
        nv.dbgBandEnergy = pegBandEnergy;
        nv.dbgBandGain   = pegBandGain;
        pegDebugValid.store (true, std::memory_order_relaxed);
    }
    else
    {
        pegDebugValid.store (false, std::memory_order_relaxed);
    }

    if (xfadePos < xfadeLen)
    {
        // === Crossfade: blend fade-out backend output into new backend output. ===
        const int n   = buffer.getNumSamples();
        const int nCh = juce::jmin (buffer.getNumChannels(), xfadeScratch.getNumChannels());

        // How many samples of fade remain, and how many of this block fall inside it.
        // Samples beyond fadeSamples are already the new backend output; leave them.
        const int remaining   = xfadeLen - xfadePos;
        const int fadeSamples = juce::jmin (n, remaining);

        // Copy pre-processing audio into scratch for the fade-out backend.
        // Copy the full block so both backends receive identical raw input.
        for (int ch = 0; ch < nCh; ++ch)
            xfadeScratch.copyFrom (ch, 0, buffer, ch, 0, n);

        // Process new (fade-in) backend into buffer; fade-out backend into scratch.
        if (activeBackend != nullptr)
            activeBackend->process (buffer, midi, nv);
        applyModeAlignmentDelay (buffer, mode);

        if (fadeOutBackend != nullptr)
            fadeOutBackend->process (xfadeScratch, midi, nv);
        if (fadeOutMode >= 0)
            applyModeAlignmentDelay (xfadeScratch, static_cast<ProcessingMode> (fadeOutMode));

        const float oldRms = blockRmsForFade (xfadeScratch, nCh, fadeSamples);
        const float newRms = blockRmsForFade (buffer,       nCh, fadeSamples);
        const float newToOldGain = juce::jlimit (0.70f, 1.40f, oldRms / (newRms + 1.0e-8f));
        const float oldToNewGain = juce::jlimit (0.70f, 1.40f, newRms / (oldRms + 1.0e-8f));

        // Equal-power blend: cosA * old + sinA * new, alpha ramps 0→1 over xfadeLen.
        // Only blend samples [0, fadeSamples); samples [fadeSamples, n) are already
        // the new backend's output and must not be touched.
        // Denominator (xfadeLen - 1) so the very last fade sample reaches alpha = 1.0
        // exactly, avoiding overshoot (cos goes negative above π/2).
        const float denomF = (float) juce::jmax (1, xfadeLen - 1);
        for (int i = 0; i < fadeSamples; ++i)
        {
            const float alpha = juce::jlimit (0.0f, 1.0f, (float)(xfadePos + i) / denomF);
            const float sinA  = std::sin (alpha * juce::MathConstants<float>::halfPi);
            const float cosA  = std::cos (alpha * juce::MathConstants<float>::halfPi);
            const float oldLevelTrim = 1.0f + (oldToNewGain - 1.0f) * alpha;
            const float newLevelTrim = 1.0f + (newToOldGain - 1.0f) * (1.0f - alpha);
            for (int ch = 0; ch < nCh; ++ch)
            {
                float*       dst  = buffer.getWritePointer (ch);
                const float* prev = xfadeScratch.getReadPointer (ch);
                dst[i] = cosA * oldLevelTrim * prev[i] + sinA * newLevelTrim * dst[i];
            }
        }

        xfadePos += fadeSamples;
        if (xfadePos >= xfadeLen)
        {
            fadeOutBackend = nullptr;
            fadeOutMode    = -1;
        }
    }
    else
    {
        // === Steady state: single active backend, then fixed-latency alignment. ===
        if (activeBackend != nullptr)
            activeBackend->process (buffer, midi, nv);
        applyModeAlignmentDelay (buffer, mode);
    }
}

void AmpReturnNoiseFixAudioProcessor::pushFftAndCompute (const juce::AudioBuffer<float>& in)
{
    const int n = in.getNumSamples();
    const int chans = juce::jmin (2, in.getNumChannels());

    for (int i = 0; i < n; ++i)
    {
        float s = 0.0f;
        for (int c = 0; c < chans; ++c) s += in.getReadPointer(c)[i];
        s *= (chans > 0 ? 1.0f / (float)chans : 1.0f);

        fifoBuffer[fifoIndex] = s;
        ++fifoIndex;

        if (fifoIndex >= kFftSize)
        {
            fifoIndex = 0;
            std::copy (fifoBuffer.begin(), fifoBuffer.end(), timeDomainBuffer.begin());
            window->multiplyWithWindowingTable (timeDomainBuffer.data(), kFftSize);

            for (int k = 0; k < kFftSize; ++k)
                fftFreqBuffer[k] = { timeDomainBuffer[k], 0.0f };

            fft.perform (fftFreqBuffer.data(), fftFreqBuffer.data(), false);

            auto* dstDb = spectrumFifo.getWritePointer (0);

            for (int k = 0; k < kFftSize / 2; ++k)
            {
                const float re = fftFreqBuffer[k].real();
                const float im = fftFreqBuffer[k].imag();
                const float mag = std::sqrt (re*re + im*im) / (float) kFftSize;
                fftMagLinBuffer[k] = mag;
                dstDb[k]  = juce::Decibels::gainToDecibels (mag + 1.0e-9f);
            }
            spectrumReady.store (true);

            // Feature extraction — runs once per FFT frame, no allocation.
            // fifoBuffer holds the raw (unwindowed) samples for this frame; used for ZCR.
            featureExtractor.update (fftMagLinBuffer.data(), kFftSize / 2,
                                     fifoBuffer.data(), kFftSize);

            // Mode recommendation — consumes the feature snapshot just written above.
            // No allocation; O(1) per frame.
            modeRecommender.update (featureExtractor.getFeatures());

            // Signal to processBlock that a new FFT frame (and feature snapshot) is ready.
            // processBlock will push a telemetry frame after V2 diagnostics are also updated.
            telemetryFramePending = true;

            // 캡처 중이면 히스토리에 push
            if (capturingNoise.load())
            {
                const int bins = kFftSize / 2;
                float* row = capHist.data() + (capWrite * bins);
                std::memcpy (row, fftMagLinBuffer.data(), sizeof(float)*bins);

                capWrite = (capWrite + 1) % kHistFrames;
                capCount = juce::jmin (capCount + 1, kHistFrames);

                if (capCount >= 4)
                {
                    // ★ APVTS에서 pegQuantile 가져오기 (0.3~0.9 범위 클램프)
                    float q = 0.6f;
                    if (auto* pQ = apvts.getRawParameterValue ("pegQuantile"))
                        q = juce::jlimit (0.3f, 0.9f, pQ->load());

                    for (int k = 0; k < bins; ++k)
                    {
                        for (int r = 0; r < capCount; ++r)
                        {
                            const int idxRow = ((capWrite - capCount + r + kHistFrames) % kHistFrames);
                            capQuantileScratch[(size_t) r] = capHist[(size_t) idxRow * (size_t) bins + (size_t) k];
                        }

                        nthQuantileInPlace (capQuantileScratch.data(), capCount, q);
                        const int idx = (int) std::floor (q * (capCount - 1));
                        noiseProfile[(size_t) k] = capQuantileScratch[(size_t) idx];
                    }

                    hasNoiseProfile.store (true);
                }
            }
        }
    }
}

void AmpReturnNoiseFixAudioProcessor::processBlock (juce::AudioBuffer<float>& buffer,
                                                    juce::MidiBuffer& midi)
{
    juce::ScopedNoDenormals noDenormals;

    // 입력 채널 수 < 출력 채널 수일 때 나머지 채널은 0으로
    for (int ch = getTotalNumInputChannels(); ch < getTotalNumOutputChannels(); ++ch)
        buffer.clear (ch, 0, buffer.getNumSamples());

    updateBackendIfNeeded();

    const double t0 = juce::Time::getMillisecondCounterHiRes();

    // (레거시 체인: 필요시 언주석)
    // hpf.process (buffer);
    // gate.process(buffer);
    // limiter.process(buffer);

    // Analyze on raw (pre-routing) input so spectrum and features reflect the source signal.
    pushFftAndCompute (buffer);

    // --- Silence-aware CPU bypass ---
    // Conditions for sleep entry (ALL must hold):
    //   1. Block peak < ~-100 dBFS — genuine digital silence, not expressive decay.
    //   2. Active mode is not TailSafe — TailSafe exists specifically to protect
    //      low-level tails; sleeping in that mode defeats its purpose.
    //   3. No crossfade in progress — crossfade relies on dispatchProcessing running.
    //   4. Feature-based tail guard — tailScore and tailEnergyRatio block sleep while
    //      a decaying tail or drone is still measurable in the feature state.
    //      This catches the case where peak just crossed below -100 dBFS but a
    //      reverb tail is still present in the recent-peak-relative energy window.
    {
        // Peak across every declared input channel before routing, so MonoR_LR and
        // Auto routing with a right-channel source cannot be misclassified as silence.
        float blockPeak = 0.0f;
        {
            const int numInputCh = juce::jmin (getTotalNumInputChannels(), buffer.getNumChannels());
            const int nSamples   = buffer.getNumSamples();
            for (int ch = 0; ch < numInputCh; ++ch)
                blockPeak = juce::jmax (blockPeak, buffer.getMagnitude (ch, 0, nSamples));
        }

        const auto  curMode      = static_cast<ProcessingMode> (activeMode);
        const bool  tailSafeMode = (curMode == ProcessingMode::TailSafe);
        const auto& feats        = featureExtractor.getFeatures();
        const bool  tailRisk     = feats.valid
                                && (feats.tailScore > 0.1f || feats.tailEnergyRatio > 0.05f);
        const bool  inXfade      = (xfadePos < xfadeLen);

        if (blockPeak < kSilenceThreshold && !tailSafeMode && !tailRisk && !inXfade)
            silenceCounter = juce::jmin (silenceCounter + buffer.getNumSamples(),
                                         silenceHoldoffSamples);
        else
            silenceCounter = 0;

        sleepActive = (silenceCounter >= silenceHoldoffSamples);
        cpuSleepActive.store (sleepActive, std::memory_order_relaxed);
    }

    // Normalize input channels according to routing policy.  From here both the dry path and
    // the wet path inside each backend see the same routed buffer.
    applyRouting (buffer);

    const int levelMatchChans = juce::jmin (buffer.getNumChannels(), levelMatchRef.getNumChannels());
    for (int ch = 0; ch < levelMatchChans; ++ch)
        levelMatchRef.copyFrom (ch, 0, buffer, ch, 0, buffer.getNumSamples());

    const int levelMatchSamples = buffer.getNumSamples();
    const int levelMatchMeterChans = juce::jmin (buffer.getNumChannels(),
                                                 levelMatchRef.getNumChannels(),
                                                 getTotalNumOutputChannels());
    float telemetryLevelMatchRefRms = 0.0f;
    float telemetryPreLevelMatchRms = 0.0f;
    float telemetryPostLevelMatchRms = 0.0f;
    float telemetryLevelMatchGain = levelMatchGain;

    if (!sleepActive)
    {
        const bool wasXfade = (xfadePos < xfadeLen);
        dispatchProcessing (buffer, midi);
        telemetryLevelMatchRefRms = blockRmsForFade (levelMatchRef, levelMatchMeterChans, levelMatchSamples);
        telemetryPreLevelMatchRms = blockRmsForFade (buffer,        levelMatchMeterChans, levelMatchSamples);
        applyOutputLevelMatch (buffer, levelMatchRef, static_cast<ProcessingMode> (activeMode), wasXfade);
        telemetryPostLevelMatchRms = blockRmsForFade (buffer, levelMatchMeterChans, levelMatchSamples);
        telemetryLevelMatchGain = levelMatchGain;

        {
            V2DiagReport diag;
            if (activeBackend && activeBackend->getV2Diag (diag))
            {
                v2MeanGain.store    (diag.meanGain,      std::memory_order_relaxed);
                v2MeanGainLow.store (diag.meanGainLow,   std::memory_order_relaxed);
                v2MeanGainHfMid.store (diag.meanGainHfMid, std::memory_order_relaxed);
                v2MeanGainHfAir.store (diag.meanGainHfAir, std::memory_order_relaxed);
                v2FloorDominatedFraction.store (diag.floorDominatedFraction, std::memory_order_relaxed);
                v2MeanFloorHfMid.store (diag.meanFloorHfMid, std::memory_order_relaxed);
                v2FloorDominatedFractionHfMid.store (diag.floorDominatedFractionHfMid, std::memory_order_relaxed);
                v2MeanFloorHfAir.store (diag.meanFloorHfAir, std::memory_order_relaxed);
                v2FloorDominatedFractionHfAir.store (diag.floorDominatedFractionHfAir, std::memory_order_relaxed);
                v2FloorWinHfBaseFraction.store (diag.floorWinHfBaseFraction, std::memory_order_relaxed);
                v2FloorWinHfStructureFraction.store (diag.floorWinHfStructureFraction, std::memory_order_relaxed);
                v2FloorWinHfLowZcrFraction.store (diag.floorWinHfLowZcrFraction, std::memory_order_relaxed);
                v2FloorWinHfDecayFraction.store (diag.floorWinHfDecayFraction, std::memory_order_relaxed);
                v2FloorWinHfTonalFraction.store (diag.floorWinHfTonalFraction, std::memory_order_relaxed);
                v2FloorWinHfTransientFraction.store (diag.floorWinHfTransientFraction, std::memory_order_relaxed);
                v2FloorWinHfThresholdFraction.store (diag.floorWinHfThresholdFraction, std::memory_order_relaxed);
                v2MeanMmseGainHfMid.store       (diag.meanMmseGainHfMid,       std::memory_order_relaxed);
                v2MeanMmseGainHfAir.store       (diag.meanMmseGainHfAir,       std::memory_order_relaxed);
                v2MeanSignalPresenceHfMid.store (diag.meanSignalPresenceHfMid, std::memory_order_relaxed);
                v2MeanSignalPresenceHfAir.store (diag.meanSignalPresenceHfAir, std::memory_order_relaxed);
                v2MeanXiHfMid.store             (diag.meanXiHfMid,             std::memory_order_relaxed);
                v2MeanXiHfAir.store             (diag.meanXiHfAir,             std::memory_order_relaxed);
                v2MeanGammaHfMid.store          (diag.meanGammaHfMid,          std::memory_order_relaxed);
                v2MeanGammaHfAir.store          (diag.meanGammaHfAir,          std::memory_order_relaxed);
                v2MeanFloorGapHfMid.store       (diag.meanFloorGapHfMid,       std::memory_order_relaxed);
                v2MeanFloorGapHfAir.store       (diag.meanFloorGapHfAir,       std::memory_order_relaxed);
                v2SmoothedHfAirFlatness.store    (diag.smoothedHfAirFlatness,    std::memory_order_relaxed);
                v2CandAHfAirActiveFraction.store (diag.candAHfAirActiveFraction, std::memory_order_relaxed);
                v2CandAHfAirEnergyRatioBlockedFraction.store (diag.candAHfAirEnergyRatioBlockedFraction,
                                                              std::memory_order_relaxed);
                v2CandBHfAirEnergyRatioBlockedFraction.store (diag.candBHfAirEnergyRatioBlockedFraction,
                                                              std::memory_order_relaxed);
                v2HfUpwardSlewLimitedFraction.store (diag.hfUpwardSlewLimitedFraction,
                                                     std::memory_order_relaxed);
                v2EventAwarePenaltyFraction.store (diag.eventAwarePenaltyFraction,
                                                   std::memory_order_relaxed);
                v2SeedWeight.store  (diag.seedWeight,     std::memory_order_relaxed);
                v2FftSize.store     (diag.activeFftSize,  std::memory_order_relaxed);
                v2OnsetActive.store (diag.onsetActive,    std::memory_order_relaxed);
                v2ActualWetMix.store (diag.actualWetMix,   std::memory_order_relaxed);
                v2DryPathRms.store   (diag.dryPathRms,     std::memory_order_relaxed);
                v2WetPathRms.store   (diag.wetPathRms,     std::memory_order_relaxed);
                v2PostMixRms.store   (diag.postMixRms,     std::memory_order_relaxed);
                estLatencyMs.store  ((float) (diag.activeFftSize - 1) / (float) getSampleRate() * 1000.0f,
                                     std::memory_order_relaxed);
            }
            else
            {
                v2MeanGain.store    (1.0f,  std::memory_order_relaxed);
                v2MeanGainLow.store (1.0f,  std::memory_order_relaxed);
                v2MeanGainHfMid.store (1.0f, std::memory_order_relaxed);
                v2MeanGainHfAir.store (1.0f, std::memory_order_relaxed);
                v2FloorDominatedFraction.store (0.0f, std::memory_order_relaxed);
                v2MeanFloorHfMid.store (1.0f, std::memory_order_relaxed);
                v2FloorDominatedFractionHfMid.store (0.0f, std::memory_order_relaxed);
                v2MeanFloorHfAir.store (1.0f, std::memory_order_relaxed);
                v2FloorDominatedFractionHfAir.store (0.0f, std::memory_order_relaxed);
                v2FloorWinHfBaseFraction.store (0.0f, std::memory_order_relaxed);
                v2FloorWinHfStructureFraction.store (0.0f, std::memory_order_relaxed);
                v2FloorWinHfLowZcrFraction.store (0.0f, std::memory_order_relaxed);
                v2FloorWinHfDecayFraction.store (0.0f, std::memory_order_relaxed);
                v2FloorWinHfTonalFraction.store (0.0f, std::memory_order_relaxed);
                v2FloorWinHfTransientFraction.store (0.0f, std::memory_order_relaxed);
                v2FloorWinHfThresholdFraction.store (0.0f, std::memory_order_relaxed);
                v2MeanMmseGainHfMid.store       (1.0f, std::memory_order_relaxed);
                v2MeanMmseGainHfAir.store       (1.0f, std::memory_order_relaxed);
                v2MeanSignalPresenceHfMid.store (0.0f, std::memory_order_relaxed);
                v2MeanSignalPresenceHfAir.store (0.0f, std::memory_order_relaxed);
                v2MeanXiHfMid.store             (0.0f, std::memory_order_relaxed);
                v2MeanXiHfAir.store             (0.0f, std::memory_order_relaxed);
                v2MeanGammaHfMid.store          (1.0f, std::memory_order_relaxed);
                v2MeanGammaHfAir.store          (1.0f, std::memory_order_relaxed);
                v2MeanFloorGapHfMid.store       (0.0f, std::memory_order_relaxed);
                v2MeanFloorGapHfAir.store       (0.0f, std::memory_order_relaxed);
                v2SmoothedHfAirFlatness.store    (0.0f, std::memory_order_relaxed);
                v2CandAHfAirActiveFraction.store (0.0f, std::memory_order_relaxed);
                v2CandAHfAirEnergyRatioBlockedFraction.store (0.0f, std::memory_order_relaxed);
                v2CandBHfAirEnergyRatioBlockedFraction.store (0.0f, std::memory_order_relaxed);
                v2HfUpwardSlewLimitedFraction.store (0.0f, std::memory_order_relaxed);
                v2EventAwarePenaltyFraction.store (0.0f, std::memory_order_relaxed);
                v2SeedWeight.store  (0.0f,  std::memory_order_relaxed);
                v2FftSize.store     (0,     std::memory_order_relaxed);
                v2OnsetActive.store (false, std::memory_order_relaxed);
                v2ActualWetMix.store (0.0f, std::memory_order_relaxed);
                v2DryPathRms.store   (0.0f, std::memory_order_relaxed);
                v2WetPathRms.store   (0.0f, std::memory_order_relaxed);
                v2PostMixRms.store   (0.0f, std::memory_order_relaxed);
                estLatencyMs.store  (0.0f,  std::memory_order_relaxed);
            }
        }
    }
    else
    {
        applyModeAlignmentDelay (buffer, static_cast<ProcessingMode> (activeMode));
        telemetryLevelMatchRefRms = blockRmsForFade (levelMatchRef, levelMatchMeterChans, levelMatchSamples);
        telemetryPreLevelMatchRms = blockRmsForFade (buffer,        levelMatchMeterChans, levelMatchSamples);
        applyOutputLevelMatch (buffer, levelMatchRef, static_cast<ProcessingMode> (activeMode), false);
        telemetryPostLevelMatchRms = blockRmsForFade (buffer, levelMatchMeterChans, levelMatchSamples);
        telemetryLevelMatchGain = levelMatchGain;

        // Silence-aware bypass is active — clear v2 diagnostics so telemetry does not
        // report stale processing metrics while the CPU sleep is engaged.
        // cpu_sleep_active is already set above; estLatencyMs is cleared so the
        // field reliably reads 0 during sleep (use plugin_reported_latency_samples
        // from the CSV header for the true backend latency).
        v2MeanGain.store    (1.0f,  std::memory_order_relaxed);
        v2MeanGainLow.store (1.0f,  std::memory_order_relaxed);
        v2MeanGainHfMid.store (1.0f, std::memory_order_relaxed);
        v2MeanGainHfAir.store (1.0f, std::memory_order_relaxed);
        v2FloorDominatedFraction.store (0.0f, std::memory_order_relaxed);
        v2MeanFloorHfMid.store (1.0f, std::memory_order_relaxed);
        v2FloorDominatedFractionHfMid.store (0.0f, std::memory_order_relaxed);
        v2MeanFloorHfAir.store (1.0f, std::memory_order_relaxed);
        v2FloorDominatedFractionHfAir.store (0.0f, std::memory_order_relaxed);
        v2FloorWinHfBaseFraction.store (0.0f, std::memory_order_relaxed);
        v2FloorWinHfStructureFraction.store (0.0f, std::memory_order_relaxed);
        v2FloorWinHfLowZcrFraction.store (0.0f, std::memory_order_relaxed);
        v2FloorWinHfDecayFraction.store (0.0f, std::memory_order_relaxed);
        v2FloorWinHfTonalFraction.store (0.0f, std::memory_order_relaxed);
        v2FloorWinHfTransientFraction.store (0.0f, std::memory_order_relaxed);
        v2FloorWinHfThresholdFraction.store (0.0f, std::memory_order_relaxed);
        v2SmoothedHfAirFlatness.store    (0.0f, std::memory_order_relaxed);
        v2CandAHfAirActiveFraction.store (0.0f, std::memory_order_relaxed);
        v2CandAHfAirEnergyRatioBlockedFraction.store (0.0f, std::memory_order_relaxed);
        v2CandBHfAirEnergyRatioBlockedFraction.store (0.0f, std::memory_order_relaxed);
        v2HfUpwardSlewLimitedFraction.store (0.0f, std::memory_order_relaxed);
        v2EventAwarePenaltyFraction.store (0.0f, std::memory_order_relaxed);
        v2SeedWeight.store  (0.0f,  std::memory_order_relaxed);
        v2FftSize.store     (0,     std::memory_order_relaxed);
        v2OnsetActive.store (false, std::memory_order_relaxed);
        v2ActualWetMix.store (0.0f,  std::memory_order_relaxed);
        v2DryPathRms.store   (0.0f,  std::memory_order_relaxed);
        v2WetPathRms.store   (0.0f,  std::memory_order_relaxed);
        v2PostMixRms.store   (0.0f,  std::memory_order_relaxed);
        estLatencyMs.store  (0.0f,  std::memory_order_relaxed);
    }

    diagLevelMatchGain.store    (telemetryLevelMatchGain,    std::memory_order_relaxed);
    diagLevelMatchRefRms.store  (telemetryLevelMatchRefRms,  std::memory_order_relaxed);
    diagPreLevelMatchRms.store  (telemetryPreLevelMatchRms,  std::memory_order_relaxed);
    diagPostLevelMatchRms.store (telemetryPostLevelMatchRms, std::memory_order_relaxed);

    const double t1 = juce::Time::getMillisecondCounterHiRes();
    const float ms = (float) juce::jmax (0.0, t1 - t0);

    // CPU 통계
    cpuMsAvg.store (0.9f * cpuMsAvg.load() + 0.1f * ms);
    cpuMsMax.store (juce::jmax (cpuMsMax.load(), ms));

    cpuRing[cpuHead] = ms;
    cpuHead = (cpuHead + 1) % kCpuWin;
    cpuFilled = juce::jmin (cpuFilled + 1, kCpuWin);

    // P95 갱신(저주파수: 10프레임마다)
    if ((++p95Counter % 10) == 0)
    {
        float tmp[kCpuWin];
        std::copy (cpuRing, cpuRing + cpuFilled, tmp);
        if (cpuFilled > 0)
        {
            int idx = (int) std::floor (0.95f * (float) (cpuFilled - 1));
            std::nth_element (tmp, tmp + idx, tmp + cpuFilled);
            cpuMsP95.store (tmp[idx]);
        }
    }

    // Telemetry: push one frame per FFT analysis window, after V2 diagnostics are updated.
    // No allocation or file IO here — pushFrame() is a lock-free ring buffer push.
    totalSamplesProcessed += buffer.getNumSamples();
    if (telemetryFramePending && telemetryLogger.isLogging())
    {
        telemetryFramePending = false;

        const auto& feat = featureExtractor.getFeatures();
        const auto& rec  = modeRecommender.getRecommendation();

        TelemetryFrame tf;
        tf.time_sec              = (double) totalSamplesProcessed / getSampleRate();
        tf.sample_index          = totalSamplesProcessed;
        tf.selected_mode         = activeMode;  // what was actually dispatched this block
        tf.recommended_mode      = static_cast<int> (rec.recommendedMode);
        tf.recommendation_confidence = rec.confidence;
        tf.do_not_overclean      = rec.doNotOverClean;
        tf.over_clean_reasons    = static_cast<uint8_t> (rec.overCleanReasons);
        tf.hum_risk              = rec.humRisk;
        tf.hiss_risk             = rec.hissRisk;
        tf.tail_risk             = rec.tailRisk;
        tf.transient_risk        = rec.transientRisk;
        tf.resonance_risk        = rec.resonanceRisk;
        tf.hum_ratio             = feat.humRatio;
        tf.hiss_level            = feat.hissLevel;
        tf.hiss_level_alt        = feat.hissLevelAlt;
        tf.transient_density     = feat.transientDensity;
        tf.tail_energy_ratio     = feat.tailEnergyRatio;
        tf.resonance_band_energy = feat.resonanceBandEnergy;
        tf.spectral_flatness     = feat.spectralFlatness;
        tf.flatness_delta        = feat.flatnessDelta;
        tf.zero_crossing_rate    = feat.zeroCrossingRate;
        tf.decay_slope           = feat.decaySlope;
        tf.tail_score            = feat.tailScore;
        tf.structure_persistence = feat.structurePersistence;
        tf.v2_mean_gain          = v2MeanGain.load   (std::memory_order_relaxed);
        tf.v2_mean_gain_low      = v2MeanGainLow.load (std::memory_order_relaxed);
        tf.v2_mean_gain_hf_mid   = v2MeanGainHfMid.load (std::memory_order_relaxed);
        tf.v2_mean_gain_hf_air   = v2MeanGainHfAir.load (std::memory_order_relaxed);
        tf.v2_floor_dominated_fraction = v2FloorDominatedFraction.load (std::memory_order_relaxed);
        tf.v2_mean_floor_hf_mid              = v2MeanFloorHfMid.load (std::memory_order_relaxed);
        tf.v2_floor_dominated_fraction_hf_mid = v2FloorDominatedFractionHfMid.load (std::memory_order_relaxed);
        tf.v2_mean_floor_hf_air              = v2MeanFloorHfAir.load (std::memory_order_relaxed);
        tf.v2_floor_dominated_fraction_hf_air = v2FloorDominatedFractionHfAir.load (std::memory_order_relaxed);
        tf.v2_floor_win_hf_base_fraction      = v2FloorWinHfBaseFraction.load (std::memory_order_relaxed);
        tf.v2_floor_win_hf_structure_fraction = v2FloorWinHfStructureFraction.load (std::memory_order_relaxed);
        tf.v2_floor_win_hf_low_zcr_fraction   = v2FloorWinHfLowZcrFraction.load (std::memory_order_relaxed);
        tf.v2_floor_win_hf_decay_fraction     = v2FloorWinHfDecayFraction.load (std::memory_order_relaxed);
        tf.v2_floor_win_hf_tonal_fraction     = v2FloorWinHfTonalFraction.load (std::memory_order_relaxed);
        tf.v2_floor_win_hf_transient_fraction = v2FloorWinHfTransientFraction.load (std::memory_order_relaxed);
        tf.v2_floor_win_hf_threshold_fraction = v2FloorWinHfThresholdFraction.load (std::memory_order_relaxed);
        tf.v2_mean_mmse_gain_hf_mid        = v2MeanMmseGainHfMid.load       (std::memory_order_relaxed);
        tf.v2_mean_mmse_gain_hf_air        = v2MeanMmseGainHfAir.load       (std::memory_order_relaxed);
        tf.v2_mean_signal_presence_hf_mid  = v2MeanSignalPresenceHfMid.load (std::memory_order_relaxed);
        tf.v2_mean_signal_presence_hf_air  = v2MeanSignalPresenceHfAir.load (std::memory_order_relaxed);
        tf.v2_mean_xi_hf_mid               = v2MeanXiHfMid.load             (std::memory_order_relaxed);
        tf.v2_mean_xi_hf_air               = v2MeanXiHfAir.load             (std::memory_order_relaxed);
        tf.v2_mean_gamma_hf_mid            = v2MeanGammaHfMid.load          (std::memory_order_relaxed);
        tf.v2_mean_gamma_hf_air            = v2MeanGammaHfAir.load          (std::memory_order_relaxed);
        tf.v2_mean_floor_gap_hf_mid        = v2MeanFloorGapHfMid.load       (std::memory_order_relaxed);
        tf.v2_mean_floor_gap_hf_air        = v2MeanFloorGapHfAir.load       (std::memory_order_relaxed);
        tf.v2_seed_weight        = v2SeedWeight.load (std::memory_order_relaxed);
        tf.v2_fft_size           = v2FftSize.load    (std::memory_order_relaxed);
        tf.v2_onset_active       = v2OnsetActive.load(std::memory_order_relaxed);
        tf.actual_wet_mix        = v2ActualWetMix.load (std::memory_order_relaxed);
        tf.v2_dry_path_rms       = v2DryPathRms.load   (std::memory_order_relaxed);
        tf.v2_wet_path_rms       = v2WetPathRms.load   (std::memory_order_relaxed);
        tf.v2_post_mix_rms       = v2PostMixRms.load   (std::memory_order_relaxed);
        tf.level_match_gain      = telemetryLevelMatchGain;
        tf.level_match_ref_rms   = telemetryLevelMatchRefRms;
        tf.pre_levelmatch_rms    = telemetryPreLevelMatchRms;
        tf.post_levelmatch_rms   = telemetryPostLevelMatchRms;
        tf.est_latency_ms        = estLatencyMs.load (std::memory_order_relaxed);
        tf.has_noise_profile     = hasNoiseProfile.load (std::memory_order_relaxed);
        tf.capturing_noise       = capturingNoise.load  (std::memory_order_relaxed);
        // dropped_frames_count is set inside pushFrame() to avoid losing the
        // count when the ring is full and the carrying frame is itself dropped.

        // Extended session / context fields
        tf.mode_change_marker = (lastLoggedMode >= 0 && tf.selected_mode != lastLoggedMode);
        lastLoggedMode        = tf.selected_mode;

        tf.routing_mode    = resolvedRoutingState.load (std::memory_order_relaxed);
        tf.hf_mid_flatness = feat.hfMidFlatness;
        tf.hf_air_flatness = feat.hfAirFlatness;
        tf.hf_air_to_hf_mid_energy_db = feat.hfAirToHfMidEnergyDb;
        tf.cpu_sleep_active = sleepActive;

        // HumSafe-specific diagnostics: only meaningful when HumSafe is the active mode
        const bool humIsActive = (tf.selected_mode == static_cast<int> (ProcessingMode::HumSafe));
        tf.hum_50_score  = humIsActive ? backendHumSafe.getHum50Score() : 0.0f;
        tf.hum_60_score  = humIsActive ? backendHumSafe.getHum60Score() : 0.0f;
        tf.hum_active_hz = humIsActive ? backendHumSafe.getActiveHz()   : 0.0f;

        tf.v2_smoothed_hf_air_flatness      = v2SmoothedHfAirFlatness.load    (std::memory_order_relaxed);
        tf.v2_cand_a_hf_air_active_fraction = v2CandAHfAirActiveFraction.load (std::memory_order_relaxed);
        tf.v2_cand_a_hf_air_energy_ratio_blocked_fraction =
            v2CandAHfAirEnergyRatioBlockedFraction.load (std::memory_order_relaxed);
        tf.v2_cand_b_hf_air_energy_ratio_blocked_fraction =
            v2CandBHfAirEnergyRatioBlockedFraction.load (std::memory_order_relaxed);
        tf.v2_hf_upward_slew_limited_fraction =
            v2HfUpwardSlewLimitedFraction.load (std::memory_order_relaxed);
        tf.v2_event_aware_penalty_fraction =
            v2EventAwarePenaltyFraction.load (std::memory_order_relaxed);

        telemetryLogger.pushFrame (tf);
    }
    else if (telemetryFramePending)
    {
        telemetryFramePending = false;  // reset even when not logging
    }
}

#ifndef RENDERER_BUILD
juce::AudioProcessorEditor* AmpReturnNoiseFixAudioProcessor::createEditor()
{
    return new AmpReturnNoiseFixAudioProcessorEditor (*this);
}
#endif

// ===== APVTS =====
juce::AudioProcessorValueTreeState::ParameterLayout
AmpReturnNoiseFixAudioProcessor::createLayout()
{
    using APF = juce::AudioParameterFloat;
    using Rng = juce::NormalisableRange<float>;

    std::vector<std::unique_ptr<juce::RangedAudioParameter>> ps;
    std::unordered_set<juce::String> ids;
    auto add = [&](std::unique_ptr<juce::RangedAudioParameter> p)
    {
        const bool ok = ids.insert (p->getParameterID()).second;
        jassert (ok && "Duplicate Parameter ID!");
        ps.push_back (std::move(p));
    };

    add (std::make_unique<APF>("hpfHz",      "HPF Hz",           Rng (20.f, 400.f, 1.f),    70.f));
    add (std::make_unique<APF>("gateThresh", "Gate Thresh (dB)", Rng (-80.f, 0.f, 0.1f),  -45.f));

    // ProfileEnergyGate params
    add (std::make_unique<APF>("pegReduceDb", "PEG Reduce (dB)", Rng (-24.f, 0.f, 0.1f),   -6.f));
    add (std::make_unique<APF>("pegQuantile", "Profile Quantile",Rng (0.3f, 0.9f, 0.001f),  0.6f));

    // Mode-parameter controls (used by HumSafe / HissSafe / TailSafe / Balanced)
    add (std::make_unique<APF>("releaseMs",      "Release (ms)",        Rng (50.f, 900.f, 1.f),   150.f));
    add (std::make_unique<APF>("thresholdDb",    "Threshold (dB)",      Rng (-70.f, -20.f, 0.1f), -42.f));
    add (std::make_unique<APF>("highBandGainDb", "High-Band Gain (dB)", Rng (-20.f, 0.f, 0.1f),    -3.f));
    add (std::make_unique<APF>("wetMix",         "Wet Mix",             Rng (0.f, 1.f, 0.01f),     0.7f));

    // Routing mode — persisted via APVTS so DAWs restore it on project reload.
    juce::StringArray routingChoices { "Auto", "Stereo", "Mono L>LR", "Mono R>LR", "Sum>Mono" };
    add (std::make_unique<juce::AudioParameterChoice> ("routingMode", "Input Routing",
                                                       routingChoices, 0 /* Auto */));

    return { ps.begin(), ps.end() };
}

// ===== 상태 저장 (프로파일 포함) =====
void AmpReturnNoiseFixAudioProcessor::getStateInformation (juce::MemoryBlock& dest)
{
    // Persist currentMode as a ValueTree property so the DAW restores it on reload.
    apvts.state.setProperty ("processingModeIdx", currentMode.load(), nullptr);

    // 1) APVTS 상태
    juce::MemoryOutputStream out (dest, false);
    apvts.state.writeToStream (out);

    // 2) 프로파일 + 메타데이터를 JSON으로 append
    juce::var j = juce::JSON::parse ("{}");
    auto* o = new juce::DynamicObject();
    o->setProperty ("sr", getSampleRate());
    o->setProperty ("fft", kFftSize);
    o->setProperty ("has", (bool) hasNoiseProfile.load());
    if (hasNoiseProfile.load())
    {
        juce::Array<juce::var> arr;
        arr.ensureStorageAllocated (kFftSize/2);
        for (int i=0;i<kFftSize/2;++i) arr.add (noiseProfile[i]);
        o->setProperty ("profile", arr);
    }
    j = o;

    juce::MemoryOutputStream out2 (dest, false);
    juce::JSON::writeToStream (out2, j);
}

void AmpReturnNoiseFixAudioProcessor::setStateInformation (const void* data, int size)
{
    // 1) APVTS 로드 시도
    if (auto vt = juce::ValueTree::readFromData (data, size); vt.isValid())
    {
        apvts.replaceState (vt);
        // Restore currentMode from the persisted property.
        auto modeVar = apvts.state.getProperty ("processingModeIdx");
        if (!modeVar.isVoid())
            currentMode.store (juce::jlimit (0, 5, static_cast<int> (modeVar)));
    }

    // 2) JSON 파싱 시도 (노이즈 프로파일)
    juce::MemoryInputStream mis (data, (size_t) size, false);
    juce::String all (mis.readEntireStreamAsString());
    auto j = juce::JSON::parse (all);

    if (auto* o = j.getDynamicObject())
    {
        // "has" 플래그: 없으면 false 취급
        auto hasVar = o->getProperty ("has");
        const bool ok = hasVar.isVoid() ? false : (bool) hasVar;

        if (ok)
        {
            // "fft" : 없으면 kFftSize 사용
            auto fftVar = o->getProperty ("fft");
            const int fft = fftVar.isVoid() ? kFftSize : (int) fftVar;
            (void) fft; // 지금은 호환성용; 필요하면 체크에 활용해도 됨

            const auto arr = o->getProperty ("profile");
            if (arr.isArray())
            {
                auto* a = arr.getArray();
                const int bins = juce::jmin (kFftSize / 2, (int) a->size());

                noiseProfile.assign (kFftSize / 2, 0.0f);
                for (int i = 0; i < bins; ++i)
                    noiseProfile[i] = (float) a->getReference (i);

                hasNoiseProfile.store (true);
            }
        }
    }
}


// ===== Filechooser API (Standalone에서 사용) =====
void AmpReturnNoiseFixAudioProcessor::saveNoiseProfile (juce::File f)
{
    juce::var j;
    auto* o = new juce::DynamicObject();
    o->setProperty ("sr", getSampleRate());
    o->setProperty ("fft", kFftSize);
    o->setProperty ("has", (bool) hasNoiseProfile.load());
    if (hasNoiseProfile.load())
    {
        juce::Array<juce::var> arr;
        for (int i=0;i<kFftSize/2;++i) arr.add (noiseProfile[i]);
        o->setProperty ("profile", arr);
    }
    j = o;
    f.replaceWithText (juce::JSON::toString (j));
}

void AmpReturnNoiseFixAudioProcessor::loadNoiseProfile (juce::File f)
{
    auto j = juce::JSON::parse (f.loadFileAsString());
    if (auto* o = j.getDynamicObject())
    {
        // "has" 플래그: 없으면 false 취급
        auto hasVar = o->getProperty ("has");
        const bool ok = hasVar.isVoid() ? false : (bool) hasVar;

        if (! ok)
        {
            hasNoiseProfile.store (false);
            return;
        }

        const auto arr = o->getProperty ("profile");
        if (arr.isArray())
        {
            auto* a   = arr.getArray();
            const int bins = juce::jmin (kFftSize / 2, (int) a->size());

            noiseProfile.assign (kFftSize / 2, 0.0f);
            for (int i = 0; i < bins; ++i)
                noiseProfile[i] = (float) a->getReference (i);

            hasNoiseProfile.store (true);
        }
    }
}


void AmpReturnNoiseFixAudioProcessor::requestSaveProfileToFile()
{
    // 비동기 FileChooser: Standalone/플러그인 공통 사용 가능
    auto chooser = std::make_shared<juce::FileChooser> ("Save Noise Profile",
                                                        juce::File(), "*.json");

    auto flags = juce::FileBrowserComponent::saveMode
               | juce::FileBrowserComponent::canSelectFiles;

    chooser->launchAsync (flags, [this, chooser] (const juce::FileChooser& fc)
    {
        auto f = fc.getResult();
        if (f != juce::File())
            saveNoiseProfile (f);
    });
}

void AmpReturnNoiseFixAudioProcessor::requestLoadProfileFromFile()
{
    auto chooser = std::make_shared<juce::FileChooser> ("Load Noise Profile",
                                                        juce::File(), "*.json");

    auto flags = juce::FileBrowserComponent::openMode
               | juce::FileBrowserComponent::canSelectFiles;

    chooser->launchAsync (flags, [this, chooser] (const juce::FileChooser& fc)
    {
        auto f = fc.getResult();
        if (f.existsAsFile())
            loadNoiseProfile (f);
    });
}


void AmpReturnNoiseFixAudioProcessor::releaseResources()
{
    // haltLogging() is safe from any thread: sets atomic flag, no file IO.
    // The Timer on the message thread will drain remaining frames and close the file.
    telemetryLogger.haltLogging();
}

// ===== Evaluation Telemetry =====

bool AmpReturnNoiseFixAudioProcessor::startEvaluationLog (const juce::File& targetFile,
                                                          const juce::String& caseId,
                                                          const juce::String& sourceFile,
                                                          bool syncPulseExpected)
{
    TelemetryMetadata meta;
    meta.pluginName          = getName();
#ifdef JucePlugin_VersionString
    meta.pluginVersion       = JucePlugin_VersionString;
#else
    meta.pluginVersion       = "0.0.0-dev";
#endif
    meta.sampleRate          = getSampleRate();
    meta.blockSize           = getBlockSize();
    meta.latencySamples      = getLatencySamples();
    meta.modeAtStart         = [&]() -> juce::String {
        switch (static_cast<ProcessingMode> (currentMode.load()))
        {
            case ProcessingMode::Bypass:      return "Bypass";
            case ProcessingMode::PegBaseline: return "PEGBaseline";
            case ProcessingMode::HumSafe:     return "HumSafe";
            case ProcessingMode::HissSafe:    return "HissSafe";
            case ProcessingMode::TailSafe:    return "TailSafe";
            case ProcessingMode::Balanced:    return "Balanced";
            default:                          return "Unknown";
        }
    }();
    meta.caseId              = caseId;
    meta.sourceFile          = sourceFile;
    meta.syncPulseExpected   = syncPulseExpected;

    return telemetryLogger.startLog (targetFile, meta);
}

void AmpReturnNoiseFixAudioProcessor::stopEvaluationLog()
{
    telemetryLogger.stopLog();
}

void AmpReturnNoiseFixAudioProcessor::resetNoiseProfile()
{
    hasNoiseProfile.store (false);
    std::fill (noiseProfile.begin(), noiseProfile.end(), 0.0f);
}

void AmpReturnNoiseFixAudioProcessor::handleAsyncUpdate()
{
    const int latency = pendingLatencySamples.load (std::memory_order_relaxed);
    setLatencySamples (latency);
    updateHostDisplay (juce::AudioProcessorListener::ChangeDetails().withLatencyChanged (true));
}

void AmpReturnNoiseFixAudioProcessor::applyRouting (juce::AudioBuffer<float>& buffer)
{
    if (buffer.getNumChannels() < 2)
    {
        // Mono bus — treat as L; report as MonoL_LR so UI shows the active state.
        resolvedRoutingState.store (static_cast<int> (RoutingMode::MonoL_LR));
        return;
    }

    // AudioParameterChoice stores its value as the choice index (float).
    // getRawParameterValue is the safe, atomic path for audio-thread reads.
    const auto* rawRouting = apvts.getRawParameterValue ("routingMode");
    const int modeIdx = rawRouting ? juce::jlimit (0, 4, (int) std::round (rawRouting->load()))
                                   : 0;
    const auto mode   = static_cast<RoutingMode> (modeIdx);
    const int  n      = buffer.getNumSamples();

    auto* L = buffer.getWritePointer (0);
    auto* R = buffer.getWritePointer (1);

    if (mode == RoutingMode::Auto)
    {
        // Per-channel RMS for this block — computed on the stack, no heap allocation.
        float sumL = 0.0f, sumR = 0.0f;
        for (int i = 0; i < n; ++i) { sumL += L[i] * L[i]; sumR += R[i] * R[i]; }
        const float rmsL = std::sqrt (sumL / (float) n);
        const float rmsR = std::sqrt (sumR / (float) n);

        // "Effectively silent" = more than ~26 dB below the louder channel AND
        // the louder channel exceeds the absolute noise floor (-60 dBFS).
        constexpr float kSilenceRatio = 0.05f;   // ~-26 dB relative
        constexpr float kFloor        = 1.0e-3f; // ~-60 dBFS absolute

        int desired;
        if (rmsL > kFloor && rmsR < kSilenceRatio * rmsL)
            desired = static_cast<int> (RoutingMode::MonoL_LR);
        else if (rmsR > kFloor && rmsL < kSilenceRatio * rmsR)
            desired = static_cast<int> (RoutingMode::MonoR_LR);
        else
            desired = static_cast<int> (RoutingMode::Stereo);

        // Hysteresis: the desired state must be stable for >=100 ms before switching.
        // This prevents clicks when a channel briefly dips below the silence threshold.
        if (desired != autoLastDesired)
        {
            autoHoldoffCount = 0;
            autoLastDesired  = desired;
        }
        else
        {
            autoHoldoffCount += n;
        }

        if (desired != autoActiveState && autoHoldoffCount >= autoHoldoffThresh)
            autoActiveState = desired;

        resolvedRoutingState.store (autoActiveState);

        const auto resolved = static_cast<RoutingMode> (autoActiveState);
        if (resolved == RoutingMode::MonoL_LR)
            juce::FloatVectorOperations::copy (R, L, n);
        else if (resolved == RoutingMode::MonoR_LR)
            juce::FloatVectorOperations::copy (L, R, n);
        // RoutingMode::Stereo — buffer unchanged
    }
    else if (mode == RoutingMode::MonoL_LR)
    {
        juce::FloatVectorOperations::copy (R, L, n);
        resolvedRoutingState.store (modeIdx);
    }
    else if (mode == RoutingMode::MonoR_LR)
    {
        juce::FloatVectorOperations::copy (L, R, n);
        resolvedRoutingState.store (modeIdx);
    }
    else if (mode == RoutingMode::SumMono)
    {
        // NOTE: Current backends process each channel independently with no inter-channel
        // dependencies. Future backends must revisit this assumption when Sum>Mono routing
        // is active — stereo independence can no longer be assumed.
        for (int i = 0; i < n; ++i)
        {
            const float m = (L[i] + R[i]) * 0.5f;
            L[i] = m; R[i] = m;
        }
        resolvedRoutingState.store (modeIdx);
    }
    else // Stereo passthrough
    {
        resolvedRoutingState.store (modeIdx);
    }
}

// ===== Factory =====
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new AmpReturnNoiseFixAudioProcessor();
}
