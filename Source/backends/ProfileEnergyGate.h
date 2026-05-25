// ProfileEnergyGate.h 또는 PluginProcessor.h 안의 기존 ProfileEnergyGate 정의를
// 전부 지우고 아래 클래스로 교체하세요.

class ProfileEnergyGate : public IProcessingBackend
{
public:
    void prepare (double sampleRate, int samplesPerBlock, int numChannels) override
    {
        sr  = sampleRate;
        ch  = numChannels;

        // host 최대 블록(드라이버 설정) – dryBuffer 용
        maxBlock = juce::jmax (1, samplesPerBlock);
        dryBuffer.setSize (juce::jmax (1, ch), maxBlock);

        // 내부 스펙트럼 블록 초기값 = host 블록
        internalBlock = maxBlock;
        rebuildFftAndBands();

        // 노이즈/게인 상태 초기화
        const int B = numBands;
        bandEnergy.assign (B, 0.0f);
        noiseBand.assign (B, 1e-6f);
        minFastBand.assign (B, 1e-6f);
        gainEnvBand.assign (B, 1.0f);

        profileInitialised = false;
    }

    // ABSC가 내부 스펙트럼 블록 크기를 바꿀 때 호출
    void setInternalBlockSize (int newBlock)
    {
        newBlock = juce::jlimit (32, 4096, newBlock);
        if (newBlock == internalBlock)
            return;

        internalBlock = newBlock;
        rebuildFftAndBands();
    }


    void release() override
    {
        fft.reset();
        fftBuf.free();
        analysisWindow.clear();
        synthesisWindow.clear();
        bandEdges.clear();
        binToBand.clear();
        bandBinCount.clear();
        bandEnergy.clear();
        noiseBand.clear();
        minFastBand.clear();
        gainEnvBand.clear();
        bandScratch.clear();
        dryBuffer.setSize (0, 0);
        profileInitialised = false;
    }

    // 메인 처리
    void process (juce::AudioBuffer<float>& buffer,
                  juce::MidiBuffer&,
                  const NoiseFrameView& nv) override
    {
        const int n  = buffer.getNumSamples();
        const int nc = buffer.getNumChannels();

        if (n <= 0 || nc <= 0)
            return;

        // 준비/사이즈 체크
        if (sr <= 0.0 || fft == nullptr)
            return;

        // block 크기가 prepare 시점보다 커지면 FFT 재구성 (기존 코드 유지)
        if (n > maxBlock)
        {
            maxBlock = n;
            dryBuffer.setSize (juce::jmax (1, ch), maxBlock, true, true, true);
        }

        // FFT/밴드 재구성은 internalBlock 기준으로만 한다.
        // host 블록(n)이 internalBlock보다 커지는 경우에는
        // 나중에 ABSC 혹은 prepareToPlay 재호출에서 internalBlock을 늘리도록 설계.

        // ★ PEG 파라미터 반영 (노이즈 게인/드라이웻)
        updateParamsFromView (nv);

        // ★ 프로파일이 있으면 초기 노이즈 플로어로 사용, 없어도 Min-Stats로 동작
        if (! profileInitialised && nv.hasProfile && nv.profile != nullptr && nv.numBins > 0)
            initNoiseFromProfile (nv);

        // dry copy
        dryBuffer.setSize (nc, n, false, false, true);
        dryBuffer.makeCopyOf (buffer);

        // 1) 채널 0 기준으로 모노 FFT → 밴드 에너지 + Min-Stats + NoiseFloor EMA
        computeBandEnergiesAndUpdateNoise (buffer);

        // 2) 밴드별 SNR → 밴드 게인
        computeBandGains();

        // --- 디버그: 밴드별 노이즈/에너지/게인(dB) 외부로 내보내기 ---
        if (nv.dbgBandNoise && nv.dbgBandEnergy && nv.dbgBandGain
            && nv.dbgNumBands == numBands)
        {
            for (int b = 0; b < numBands; ++b)
            {
                // 내부는 에너지(전력) 기준이므로, sqrt 후 dB로 보기 좋게 변환
                const float nf  = juce::jmax (noiseBand[b],  minNoiseBin);
                const float eb  = juce::jmax (bandEnergy[b], minNoiseBin);
                const float g   = juce::jmax (gainEnvBand[b], 1.0e-6f);

                const float nfDb  = juce::Decibels::gainToDecibels (std::sqrt (nf));
                const float ebDb  = juce::Decibels::gainToDecibels (std::sqrt (eb));
                const float gDb   = juce::Decibels::gainToDecibels (g);

                nv.dbgBandNoise [b] = nfDb;
                nv.dbgBandEnergy[b] = ebDb;
                nv.dbgBandGain  [b] = gDb;
            }
        }

        // 3) 각 채널에 동일 밴드 게인을 적용
        for (int c = 0; c < nc; ++c)
            processChannel (buffer, c);

        // 4) 전역 dry/wet mix
        const float wet = wetMix;
        const float dry = 1.0f - wetMix;

        for (int c = 0; c < nc; ++c)
        {
            float*       xOut  = buffer.getWritePointer (c);
            const float* xDry  = dryBuffer.getReadPointer (c);
            for (int i = 0; i < n; ++i)
                xOut[i] = wet * xOut[i] + dry * xDry[i];
        }
    }

private:
    // ==== 내부 상태 ====
    double sr   = 0.0;
    int    ch   = 0;
    int    maxBlock = 0;
    int    internalBlock = 0; // PEG 내부 스펙트럼 블록(ABSC가 조절)

    int fftOrder = 0;
    int fftSize  = 0;

    std::unique_ptr<juce::dsp::FFT> fft;
    juce::HeapBlock<juce::dsp::Complex<float>> fftBuf;

    std::vector<float> analysisWindow;
    std::vector<float> synthesisWindow;

    static constexpr int numBands = 8; // 8밴드 멀티밴드 게이트

    std::vector<int>   bandEdges;    // size = numBands+1 (bin index)
    std::vector<int>   binToBand;    // size = fftSize/2
    std::vector<int>   bandBinCount; // size = numBands

    std::vector<float> bandEnergy;   // Eb
    std::vector<float> noiseBand;    // Nb
    std::vector<float> minFastBand;  // Min-Stats 빠른 최소
    std::vector<float> gainEnvBand;  // 밴드별 AR 스무딩 게인

    std::vector<float> bandScratch;  // 임시

    juce::AudioBuffer<float> dryBuffer;

    bool  profileInitialised = false;

    // ==== 파라미터 (튜닝 가능) ====
    // Min-Stats
    float betaMin   = 0.985f;  // 상승 시 느린 반응
    float gammaNf   = 0.90f;   // 노이즈플로어 EMA
    float minNoiseBin = 1e-8f;

    // SNR → 게인 맵핑
    float rClose    = 1.5f;    // 이하면 노이즈로 간주
    float rOpen     = 6.0f;    // 이상이면 완전 오픈
    float gNoise    = 0.25f;   // 노이즈 구간 최소 게인 (~ -12 dB)

    // Attack / Release (밴드 게인 스무딩)
    float attackCoeff  = 0.20f;
    float releaseCoeff = 0.08f;

    // Dry/Wet (전역 안정장치)
    float wetMix = 0.85f;      // 0.0~1.0 (PEG 강도를 조절하고 싶으면 여기부터 조정)

    // ★ NoiseFrameView에서 넘어온 PEG 파라미터를 멤버에 반영
    void updateParamsFromView (const NoiseFrameView& nv)
    {
        // 노이즈 밴드 감쇠량 (dB, 음수)
        float reduceDb = juce::jlimit (-48.0f, 0.0f, nv.pegReduceDb);
        // dB → 선형 게인
        gNoise = juce::Decibels::decibelsToGain (reduceDb);
        gNoise = juce::jlimit (0.0f, 1.0f, gNoise);

        // Dry/Wet
        wetMix = juce::jlimit (0.0f, 1.0f, nv.pegWetMix);
    }
    // ==== 헬퍼들 ====
    void rebuildFftAndBands()
    {
        // 내부 블록 크기 보호
        internalBlock = juce::jlimit (32, 4096, internalBlock);

        // FFT order: internalBlock 이상인 가장 작은 2의 거듭제곱
        fftOrder = 0;
        while ((1 << fftOrder) < internalBlock && fftOrder < 15)
            ++fftOrder;

        fftSize = (1 << fftOrder);
        fft     = std::make_unique<juce::dsp::FFT> (fftOrder);

        // 분석/합성 윈도우 (hann)
        analysisWindow.resize (fftSize);
        synthesisWindow.resize (fftSize);
        juce::dsp::WindowingFunction<float>::fillWindowingTables (
            analysisWindow.data(), fftSize,
            juce::dsp::WindowingFunction<float>::hann, false);
        juce::dsp::WindowingFunction<float>::fillWindowingTables (
            synthesisWindow.data(), fftSize,
            juce::dsp::WindowingFunction<float>::hann, false);

        // FFT 버퍼 및 scratch
        fftBuf.calloc ((size_t) fftSize);
        bandScratch.assign (fftSize, 0.0f);

        // 멀티밴드 레이아웃 재계산
        buildBands();
    }

    void buildBands()
    {
        if (fftSize <= 0 || sr <= 0.0)
            return;

        const int    N       = fftSize;
        const int    numBins = N / 2;
        const double nyq     = sr * 0.5;

        bandEdges.resize (numBands + 1);
        binToBand.assign (numBins, -1);
        bandBinCount.assign (numBands, 0);

        // Logic Channel EQ 느낌을 반영한 밴드 경계(Hz)
        // B0:  30–80 Hz
        // B1:  80–200 Hz
        // B2:  200–500 Hz
        // B3:  500–1160 Hz
        // B4:  1.16–4.56 kHz
        // B5:  4.56–10 kHz
        // B6:  10–17 kHz
        // B7:  17 kHz–Nyquist
        const double edgesHz[numBands + 1] =
        {
            30.0,    // start of B0
            80.0,
            200.0,
            500.0,
            1160.0,
            4560.0,
            10000.0,
            17000.0,
            nyq      // 마지막은 Nyquist로 클램프
        };

        // Hz → bin index 변환
        for (int b = 0; b <= numBands; ++b)
        {
            double f = juce::jlimit (0.0, nyq, edgesHz[b]);
            // 0..nyq → 0..numBins
            int bin = (int) std::round (f / nyq * (double) numBins);
            bandEdges[b] = juce::jlimit (0, numBins, bin);
        }

        // 각 bin을 해당 밴드에 매핑
        for (int b = 0; b < numBands; ++b)
        {
            const int start = bandEdges[b];
            const int end   = bandEdges[b + 1];

            for (int k = start; k < end; ++k)
            {
                if (k >= 0 && k < numBins)
                {
                    binToBand[k] = b;
                    bandBinCount[b]++;
                }
            }
        }
    }


    void initNoiseFromProfile (const NoiseFrameView& nv)
    {
        // nv.profile: magnitude (선형) 형태라고 가정하고 밴드 평균 에너지(RMS^2)를 구함
        const float* prof = nv.profile;
        const int    nb   = nv.numBins;
        if (prof == nullptr || nb <= 0)
            return;

        const int B = numBands;
        if ((int) noiseBand.size() != B)
        {
            noiseBand.assign (B, 1e-6f);
            minFastBand.assign (B, 1e-6f);
        }

        std::vector<double> acc2 (B, 0.0);
        std::vector<int>    cnt  (B, 0);

        const int numBinsLocal = juce::jmin (nb, (int) binToBand.size());

        for (int k = 0; k < numBinsLocal; ++k)
        {
            const int b = binToBand[k];
            if (b < 0 || b >= B) continue;

            const float mag = prof[k];
            const double mag2 = (double) mag * (double) mag;
            acc2[b] += mag2;
            cnt[b]  += 1;
        }

        for (int b = 0; b < B; ++b)
        {
            if (cnt[b] > 0)
            {
                const double meanSq = acc2[b] / (double) cnt[b];
                const float  e2     = (float) juce::jmax (meanSq, 0.0);
                noiseBand[b]   = juce::jmax (e2, minNoiseBin);
                minFastBand[b] = noiseBand[b];
            }
            else
            {
                noiseBand[b]   = minNoiseBin;
                minFastBand[b] = minNoiseBin;
            }
        }

        profileInitialised = true;
    }

    // 채널 0 기준으로 밴드 에너지 및 노이즈플로어 업데이트
    void computeBandEnergiesAndUpdateNoise (juce::AudioBuffer<float>& buffer)
    {
        const int n = buffer.getNumSamples();
        if (n <= 0 || fft == nullptr) return;

        const int N       = fftSize;
        const int numBins = N / 2;
        const int B       = numBands;

        bandEnergy.assign (B, 0.0f);

        // 1) 채널 0 → FFT
        const float* x0 = buffer.getReadPointer (0);
        float* tmpTime  = bandScratch.data();

        for (int i = 0; i < N; ++i)
        {
            const float s = (i < n) ? x0[i] : 0.0f;
            tmpTime[i] = s * analysisWindow[(size_t) i];
        }

        for (int i = 0; i < N; ++i)
        {
            fftBuf[(size_t) i].real (tmpTime[i]);
            fftBuf[(size_t) i].imag (0.0f);
        }

        fft->perform (fftBuf, fftBuf, false); // forward

        // 2) 밴드 에너지 (RMS^2) 집계
        std::vector<double> acc2 (B, 0.0);
        std::vector<int>    cnt  (B, 0);

        for (int k = 0; k < numBins; ++k)
        {
            const int b = binToBand[k];
            if (b < 0 || b >= B) continue;

            const float re = fftBuf[(size_t) k].real();
            const float im = fftBuf[(size_t) k].imag();
            const double mag2 = (double) re * re + (double) im * im;

            acc2[b] += mag2;
            cnt[b]  += 1;
        }

        for (int b = 0; b < B; ++b)
        {
            if (cnt[b] > 0)
            {
                const double meanSq = acc2[b] / (double) cnt[b];
                bandEnergy[b] = (float) juce::jmax (meanSq, 0.0);
            }
            else
            {
                bandEnergy[b] = minNoiseBin;
            }
        }

        // 3) Min-Stats + NoiseFloor EMA
        for (int b = 0; b < B; ++b)
        {
            const float Eb = bandEnergy[b];
            float mFast    = minFastBand[b];

            // Min-Stats 모사:
            // - 에너지가 줄어들면 즉시 따라가고
            // - 올라갈 때는 betaMin으로 천천히
            if (Eb > mFast)
                mFast = betaMin * mFast + (1.0f - betaMin) * Eb; // 느린 상승
            else
                mFast = Eb;                                     // 빠른 하강

            minFastBand[b] = juce::jmax (mFast, minNoiseBin);

            float nf = noiseBand[b];
            nf = gammaNf * nf + (1.0f - gammaNf) * minFastBand[b];
            noiseBand[b] = juce::jmax (nf, minNoiseBin);
        }
    }

    void computeBandGains()
    {
        const int B = numBands;

        float maxGain = 0.0f;

        for (int b = 0; b < B; ++b)
        {
            const float nf = noiseBand[b];
            const float Eb = bandEnergy[b];

            // SNR = 신호에너지 / 노이즈에너지
            float r = 1.0f;
            if (nf > minNoiseBin)
                r = Eb / (nf + 1e-12f);

            float target = 1.0f;

            if (r <= rClose)
            {
                target = gNoise; // 거의 순수 노이즈
            }
            else if (r >= rOpen)
            {
                target = 1.0f;   // 깨끗한 신호
            }
            else
            {
                // Soft-knee smoothstep: t in [0,1] → 부드럽게
                float t = (r - rClose) / (rOpen - rClose);
                t = juce::jlimit (0.0f, 1.0f, t);
                const float smoothT = t * t * (3.0f - 2.0f * t);
                target = gNoise + (1.0f - gNoise) * smoothT;
            }

            const float a = (target > gainEnvBand[b]) ? attackCoeff : releaseCoeff;
            float g = target + a * (gainEnvBand[b] - target);

            g = juce::jlimit (gNoise, 1.0f, g); // 절대 0에 가까이 가지 않도록 클램프
            gainEnvBand[b] = g;

            if (g > maxGain)
                maxGain = g;
        }

        // 만약 모든 밴드가 너무 작게 잡혔다면 (예: 0.01 이하), 안전하게 전체 bypass
        if (maxGain < 0.02f)
        {
            for (int b = 0; b < B; ++b)
                gainEnvBand[b] = 1.0f;
        }
    }

    void processChannel (juce::AudioBuffer<float>& buffer, int channel)
    {
        const int n = buffer.getNumSamples();
        if (n <= 0 || fft == nullptr) return;

        const int N       = fftSize;
        const int numBins = N / 2;

        float* x = buffer.getWritePointer (channel);

        // 1) Time → FFT
        float* tmpTime = bandScratch.data();
        for (int i = 0; i < N; ++i)
        {
            const float s = (i < n) ? x[i] : 0.0f;
            tmpTime[i] = s * analysisWindow[(size_t) i];
        }

        for (int i = 0; i < N; ++i)
        {
            fftBuf[(size_t) i].real (tmpTime[i]);
            fftBuf[(size_t) i].imag (0.0f);
        }

        fft->perform (fftBuf, fftBuf, false);

        // 2) 밴드별 게인 적용 (Hermitian symmetry 유지)
        for (int k = 0; k < numBins; ++k)
        {
            const int b = binToBand[k];
            if (b < 0 || b >= numBands) continue;

            const float g = gainEnvBand[b];

            auto& c = fftBuf[(size_t) k];
            c.real (c.real() * g);
            c.imag (c.imag() * g);

            if (k > 0)
            {
                const int kMirror = N - k;
                auto& cm = fftBuf[(size_t) kMirror];
                cm.real (cm.real() * g);
                cm.imag (cm.imag() * g);
            }
        }

        // 3) IFFT
        fft->perform (fftBuf, fftBuf, true);

        const float invN = 1.0f / (float) N;

        for (int i = 0; i < n; ++i)
        {
            // 합성 윈도우 * FFT 정규화
            const float v = fftBuf[(size_t) i].real() * invN * synthesisWindow[(size_t) i];
            x[i] = v;
        }
    }

};
