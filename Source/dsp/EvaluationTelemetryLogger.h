#pragma once
#include <JuceHeader.h>
#include <array>
#include <atomic>
#include <fstream>
#include <string>

// ─────────────────────────────────────────────────────────────────────────────
// EvaluationTelemetryLogger — real-time-safe telemetry capture for evaluation.
//
// Architecture:
//   Audio thread  →  pushFrame()  →  lock-free AbstractFifo ring buffer
//   Message thread (Timer, 2 Hz)  →  drainToFile()  →  CSV
//
// Real-time safety guarantees:
//   - pushFrame() performs no heap allocation, no file IO, no blocking.
//   - pushFrame() uses AbstractFifo::prepareToWrite / finishedWrite which
//     are documented as lock-free for single-producer / single-consumer use.
//   - If the ring is full, pushFrame() silently drops the frame.
//   - loggingActive is std::atomic<bool>; relaxed load on the audio thread.
//
// Logging cadence:
//   Caller decides when to push. PluginProcessor pushes once per FFT analysis
//   frame (~43 Hz at 44100/1024 samples), not once per audio block. This gives
//   a stable, interpretable time_sec / sample_index progression.
//
// Thread ownership:
//   startLog(), stopLog()            — message thread only.
//   haltLogging()                    — any thread (sets atomic, no file IO).
//   pushFrame()                      — audio thread only.
//   timerCallback() / drainToFile()  — message thread (JUCE Timer).
// ─────────────────────────────────────────────────────────────────────────────

// ── Telemetry frame — POD, no heap, copied by value into ring buffer. ─────────
struct TelemetryFrame
{
    double  time_sec              = 0.0;
    int64_t sample_index          = 0;

    int     selected_mode         = 0;    // ProcessingMode enum value
    int     recommended_mode      = 0;    // ProcessingMode enum value
    float   recommendation_confidence = 0.0f;

    bool    do_not_overclean      = false;
    uint8_t over_clean_reasons    = 0;
    bool    hum_risk              = false;
    bool    hiss_risk             = false;
    bool    tail_risk             = false;
    bool    transient_risk        = false;
    bool    resonance_risk        = false;

    // Feature snapshot
    float   hum_ratio             = 0.0f;
    float   hiss_level            = 0.0f;
    float   hiss_level_alt        = 0.0f; // diagnostic-only upper-mid-referenced hiss estimate
    float   transient_density     = 0.0f;
    float   tail_energy_ratio     = 0.0f;
    float   resonance_band_energy = 0.0f;
    float   spectral_flatness     = 0.0f;
    float   flatness_delta        = 0.0f;
    float   zero_crossing_rate    = 0.0f;
    float   decay_slope           = 0.0f;
    float   tail_score            = 0.0f;
    float   structure_persistence = 0.0f;

    // V2 backend diagnostics
    float   v2_mean_gain          = 1.0f;
    float   v2_mean_gain_low      = 1.0f;
    float   v2_mean_gain_hf_mid   = 1.0f;
    float   v2_mean_gain_hf_air   = 1.0f;
    float   v2_floor_dominated_fraction = 0.0f;
    float   v2_mean_floor_hf_mid              = 1.0f;
    float   v2_floor_dominated_fraction_hf_mid = 0.0f;
    float   v2_mean_floor_hf_air              = 1.0f;
    float   v2_floor_dominated_fraction_hf_air = 0.0f;
    float   v2_floor_win_hf_base_fraction      = 0.0f;
    float   v2_floor_win_hf_structure_fraction = 0.0f;
    float   v2_floor_win_hf_low_zcr_fraction   = 0.0f;
    float   v2_floor_win_hf_decay_fraction     = 0.0f;
    float   v2_floor_win_hf_tonal_fraction     = 0.0f;
    float   v2_floor_win_hf_transient_fraction = 0.0f;
    float   v2_floor_win_hf_threshold_fraction = 0.0f;
    float   v2_mean_mmse_gain_hf_mid        = 1.0f;
    float   v2_mean_mmse_gain_hf_air        = 1.0f;
    float   v2_mean_signal_presence_hf_mid  = 0.0f;
    float   v2_mean_signal_presence_hf_air  = 0.0f;
    float   v2_mean_xi_hf_mid               = 0.0f;
    float   v2_mean_xi_hf_air               = 0.0f;
    float   v2_mean_gamma_hf_mid            = 1.0f;
    float   v2_mean_gamma_hf_air            = 1.0f;
    float   v2_mean_floor_gap_hf_mid        = 0.0f;
    float   v2_mean_floor_gap_hf_air        = 0.0f;
    float   v2_seed_weight        = 0.0f;
    int     v2_fft_size           = 0;
    bool    v2_onset_active       = false;
    float   actual_wet_mix        = 0.0f;
    float   v2_dry_path_rms       = 0.0f;
    float   v2_wet_path_rms       = 0.0f;
    float   v2_post_mix_rms       = 0.0f;

    // Processor-level level-match diagnostics for scalar attenuation analysis.
    float   level_match_gain      = 1.0f;
    float   level_match_ref_rms   = 0.0f;
    float   pre_levelmatch_rms    = 0.0f;
    float   post_levelmatch_rms   = 0.0f;

    float    est_latency_ms        = 0.0f;
    bool     has_noise_profile     = false;
    bool     capturing_noise       = false;

    // Frames dropped since the previous successfully-queued frame (ring-full events).
    uint32_t dropped_frames_count  = 0;

    // ── Extended session / context fields (appended; backward-compatible) ────────
    int     routing_mode           = 0;     // RoutingMode enum value
    bool    mode_change_marker     = false; // true on first frame after a mode change
    float   hf_mid_flatness        = 0.0f; // FeatureState::hfMidFlatness (4–8 kHz)
    float   hf_air_flatness        = 0.0f; // FeatureState::hfAirFlatness (8 kHz+)
    float   hf_air_to_hf_mid_energy_db = 0.0f; // FeatureState::hfAirToHfMidEnergyDb
    bool    cpu_sleep_active       = false; // silence-aware bypass is engaged
    float   hum_50_score           = 0.0f; // HumSafe: relative EMA score for 50 Hz candidate
    float   hum_60_score           = 0.0f; // HumSafe: relative EMA score for 60 Hz candidate
    float   hum_active_hz          = 0.0f; // HumSafe: 50.0 or 60.0; 0.0 when not in HumSafe
    float   v2_smoothed_hf_air_flatness      = 0.0f; // HissSafe CandA: IIR-smoothed hfAirFlatness (tau=150 ms)
    float   v2_cand_a_hf_air_active_fraction = 0.0f; // HissSafe CandA: fraction of HfAir bins where tracker gate fired
    float   v2_cand_a_hf_air_energy_ratio_blocked_fraction = 0.0f; // fraction blocked by structural ratio gate
    float   v2_cand_b_hf_air_energy_ratio_blocked_fraction = 0.0f; // CandB HfAir bins blocked by ratio gate
    float   v2_hf_upward_slew_limited_fraction = 0.0f; // Stage 10: fraction of HfMid+HfAir bins slew-limited this frame
    float   v2_event_aware_penalty_fraction = 0.0f; // Stage 11A: fraction of HfMid+HfAir bins ceiling-penalized
};

// ── Metadata written as comment header at top of CSV. ─────────────────────────
struct TelemetryMetadata
{
    juce::String pluginName       = "AmpReturnNoiseFix";
    juce::String pluginVersion    = "0.0.0-dev"; // set from JucePlugin_VersionString
    juce::String sessionId        = "";   // leave empty to auto-generate UUID in startLog
    double       sampleRate       = 44100.0;
    int          blockSize        = 512;
    int          latencySamples   = 0;
    juce::String modeAtStart      = "Bypass";
    juce::String sourceFile       = "";   // optional placeholder
    juce::String caseId           = "";   // optional placeholder
    bool         syncPulseExpected = false;
};

// ── Logger ────────────────────────────────────────────────────────────────────
class EvaluationTelemetryLogger : private juce::Timer
{
public:
    static constexpr int kRingSize    = 4096;
    static constexpr int kDrainHz     = 2;     // timer fires every 500 ms

    EvaluationTelemetryLogger() = default;

    ~EvaluationTelemetryLogger()
    {
        // If destroyed while still running, halt logging so the audio thread
        // stops pushing immediately. The timer is stopped by JUCE in Timer dtor.
        loggingActive.store (false, std::memory_order_release);
    }

    // ── Message-thread API ────────────────────────────────────────────────────

    // Open targetFile, write CSV header, start drain timer.
    // Returns false if file could not be opened.
    // If meta.sessionId is empty, a UUID is auto-generated; call getSessionId()
    // after startLog() to retrieve it.
    bool startLog (const juce::File& targetFile, const TelemetryMetadata& meta)
    {
        jassert (juce::MessageManager::getInstance()->isThisTheMessageThread());
        stopLog();  // close any previously open file

        targetFile.getParentDirectory().createDirectory();

        csvPath  = targetFile.getFullPathName();
        jsonPath = targetFile.getSiblingFile (
                       targetFile.getFileNameWithoutExtension() + "_summary.json")
                             .getFullPathName();

        // A previous failed open leaves failbit set.  Clear it before each new
        // start attempt so a recovered/fallback path can actually open.
        csvStream.clear();
        csvStream.open (csvPath.toRawUTF8(), std::ios::out | std::ios::trunc);
        if (!csvStream.is_open())
            return false;

        storedMeta = meta;
        sessionId  = meta.sessionId.isEmpty()
                         ? juce::Uuid().toDashedString()
                         : meta.sessionId;
        storedMeta.sessionId = sessionId;

        // Reset per-session stats
        framesWritten = 0;
        for (auto& c : modeCount)    c = 0;
        for (auto& c : recModeCount) c = 0;
        warningFrames   = 0;
        cpuSleepFrames  = 0;
        lastTimeSec     = 0.0;
        sumV2Gain       = 0.0;
        sessionDropped  = 0;
        droppedCount.store (0, std::memory_order_relaxed);

        writeHeader (storedMeta);
        csvStream.flush();
        loggingActive.store (true, std::memory_order_release);
        startTimerHz (kDrainHz);
        return true;
    }

    // Stop drain timer, drain remaining frames, flush CSV, write JSON summary.
    // Must be called from the message thread.
    void stopLog()
    {
        jassert (juce::MessageManager::getInstance()->isThisTheMessageThread());
        loggingActive.store (false, std::memory_order_release);
        stopTimer();
        drainToFile();   // flush any frames that arrived before the flag was cleared
        if (csvStream.is_open())
        {
            csvStream.close();
            writeJsonSummary();
        }
    }

    // Returns the session ID generated (or provided) during the current/last session.
    const juce::String& getSessionId() const noexcept { return sessionId; }

    // Safe to call from any thread — sets the active flag only, no file IO.
    // PluginProcessor calls this from releaseResources() (thread may vary by host).
    void haltLogging() noexcept
    {
        loggingActive.store (false, std::memory_order_release);
    }

    bool isLogging() const noexcept
    {
        return loggingActive.load (std::memory_order_relaxed);
    }

    // ── Audio-thread API ──────────────────────────────────────────────────────

    // Lock-free, allocation-free frame push.
    //
    // On ring-full: increments droppedCount and returns without writing.
    //   The count is NOT cleared so it accumulates until a slot opens.
    // On success: atomically moves droppedCount into frame.dropped_frames_count
    //   before writing to the ring, so the count is never lost.
    void pushFrame (TelemetryFrame frame) noexcept
    {
        if (!loggingActive.load (std::memory_order_relaxed))
            return;

        int start1, size1, start2, size2;
        fifo.prepareToWrite (1, start1, size1, start2, size2);

        if (size1 > 0 || size2 > 0)
        {
            // Consume accumulated drop count into this frame before writing.
            frame.dropped_frames_count = droppedCount.exchange (0, std::memory_order_relaxed);
            if (size1 > 0)
                ring[(size_t) start1] = frame;
            else
                ring[(size_t) start2] = frame;
            fifo.finishedWrite (1);
        }
        else
        {
            // Ring full — count the drop and leave droppedCount intact.
            droppedCount.fetch_add (1, std::memory_order_relaxed);
            fifo.finishedWrite (0);
        }
    }

private:
    // ── Timer callback (message thread) ───────────────────────────────────────
    void timerCallback() override
    {
        drainToFile();
        if (!loggingActive.load (std::memory_order_relaxed))
        {
            // Flag was cleared by haltLogging() on another thread; clean up here.
            stopTimer();
            if (csvStream.is_open())
            {
                csvStream.close();
                writeJsonSummary();
            }
        }
    }

    void drainToFile()
    {
        if (!csvStream.is_open())
            return;

        const int ready = fifo.getNumReady();
        if (ready <= 0)
            return;

        int start1, size1, start2, size2;
        fifo.prepareToRead (ready, start1, size1, start2, size2);

        for (int i = 0; i < size1; ++i)
            writeRow (ring[(size_t)(start1 + i)]);
        for (int i = 0; i < size2; ++i)
            writeRow (ring[(size_t)(start2 + i)]);

        fifo.finishedRead (size1 + size2);

        if (size1 + size2 > 0)
            csvStream.flush();
    }

    // ── CSV writing ───────────────────────────────────────────────────────────

    void writeHeader (const TelemetryMetadata& meta)
    {
        auto& s = csvStream;
        s << "# plugin_name: "                     << meta.pluginName.toRawUTF8()          << "\n";
        s << "# plugin_version: "                  << meta.pluginVersion.toRawUTF8()       << "\n";
        s << "# session_id: "                      << sessionId.toRawUTF8()                << "\n";
        s << "# sample_rate: "                     << meta.sampleRate                      << "\n";
        s << "# block_size: "                      << meta.blockSize                       << "\n";
        s << "# plugin_reported_latency_samples: " << meta.latencySamples                  << "\n";
        s << "# mode_at_start: "                   << meta.modeAtStart.toRawUTF8()         << "\n";
        s << "# source_file: "                     << meta.sourceFile.toRawUTF8()          << "\n";
        s << "# case_id: "                         << meta.caseId.toRawUTF8()              << "\n";
        s << "# sync_pulse_expected: "             << (meta.syncPulseExpected ? "1" : "0") << "\n";
        s << "# est_latency_ms: "
          << (meta.latencySamples > 0 ? 1000.0 * meta.latencySamples / meta.sampleRate : 0.0)
          << "\n";
        s << "# logging_cadence: one frame per FFT analysis window (~43 Hz at 44100/1024)\n";
        s << columnHeader() << "\n";
    }

    static const char* modeName (int m) noexcept
    {
        switch (m)
        {
            case 0:  return "Bypass";
            case 1:  return "PEGBaseline";
            case 2:  return "HumSafe";
            case 3:  return "HissSafe";
            case 4:  return "TailSafe";
            case 5:  return "Balanced";
            default: return "Unknown";
        }
    }

    static const char* routingName (int m) noexcept
    {
        switch (m)
        {
            case 0:  return "Auto";
            case 1:  return "Stereo";
            case 2:  return "MonoL_LR";
            case 3:  return "MonoR_LR";
            case 4:  return "SumMono";
            default: return "Unknown";
        }
    }

    static const char* b (bool v) noexcept { return v ? "1" : "0"; }

    static const char* columnHeader() noexcept
    {
        return
            "time_sec,sample_index,"
            "selected_mode,recommended_mode,recommendation_confidence,"
            "do_not_overclean,over_clean_reasons,"
            "hum_risk,hiss_risk,tail_risk,transient_risk,resonance_risk,"
            "hum_ratio,hiss_level,hiss_level_alt,transient_density,tail_energy_ratio,"
            "resonance_band_energy,spectral_flatness,flatness_delta,"
            "zero_crossing_rate,decay_slope,tail_score,structure_persistence,"
            "v2_mean_gain,v2_mean_gain_low,v2_mean_gain_hf_mid,v2_mean_gain_hf_air,"
            "v2_floor_dominated_fraction,"
            "v2_mean_floor_hf_mid,v2_floor_dominated_fraction_hf_mid,"
            "v2_mean_floor_hf_air,v2_floor_dominated_fraction_hf_air,"
            "v2_floor_win_hf_base_fraction,v2_floor_win_hf_structure_fraction,"
            "v2_floor_win_hf_low_zcr_fraction,v2_floor_win_hf_decay_fraction,"
            "v2_floor_win_hf_tonal_fraction,v2_floor_win_hf_transient_fraction,"
            "v2_floor_win_hf_threshold_fraction,"
            "v2_mean_mmse_gain_hf_mid,v2_mean_mmse_gain_hf_air,"
            "v2_mean_signal_presence_hf_mid,v2_mean_signal_presence_hf_air,"
            "v2_mean_xi_hf_mid,v2_mean_xi_hf_air,"
            "v2_mean_gamma_hf_mid,v2_mean_gamma_hf_air,"
            "v2_mean_floor_gap_hf_mid,v2_mean_floor_gap_hf_air,"
            "v2_seed_weight,v2_fft_size,v2_onset_active,"
            "actual_wet_mix,v2_dry_path_rms,v2_wet_path_rms,v2_post_mix_rms,"
            "level_match_gain,level_match_ref_rms,pre_levelmatch_rms,post_levelmatch_rms,"
            "est_latency_ms,has_noise_profile,capturing_noise,"
            "dropped_frames_count,"
            // Extended columns (appended; backward-compatible)
            "session_id,routing_mode,mode_change_marker,"
            "hf_mid_flatness,hf_air_flatness,hf_air_to_hf_mid_energy_db,cpu_sleep_active,"
            "hum_50_score,hum_60_score,hum_active_hz,"
            "v2_smoothed_hf_air_flatness,v2_cand_a_hf_air_active_fraction,"
            "v2_cand_a_hf_air_energy_ratio_blocked_fraction,"
            "v2_cand_b_hf_air_energy_ratio_blocked_fraction,"
            "v2_hf_upward_slew_limited_fraction,"
            "v2_event_aware_penalty_fraction,"
            "warning_state";
    }

    void writeRow (const TelemetryFrame& f)
    {
        // warning_state: bitmask summarising all active risk/warning flags.
        // bit 0 = do_not_overclean, bits 1-5 = hum/hiss/tail/transient/resonance risk.
        const int ws = (f.do_not_overclean  ? (1 << 0) : 0)
                     | (f.hum_risk          ? (1 << 1) : 0)
                     | (f.hiss_risk         ? (1 << 2) : 0)
                     | (f.tail_risk         ? (1 << 3) : 0)
                     | (f.transient_risk    ? (1 << 4) : 0)
                     | (f.resonance_risk    ? (1 << 5) : 0);

        char buf[2000];
        std::snprintf (buf, sizeof(buf),
            "%.6f,%lld,"
            "%s,%s,%.4f,"
            "%s,%u,"
            "%s,%s,%s,%s,%s,"
            "%.4f,%.4f,%.4f,%.4f,%.4f,"
            "%.4f,%.4f,%.4f,%.4f,"
            "%.4f,%.4f,%.4f,"
            "%.4f,%.4f,%.4f,%.4f,"
            "%.4f,%.4f,%.4f,%.4f,%.4f,"
            "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,"
            "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,"
            "%.4f,%d,%s,"
            "%.4f,%.6f,%.6f,%.6f,"
            "%.4f,%.6f,%.6f,%.6f,"
            "%.3f,%s,%s,"
            "%u,"
            // Extended columns
            "%s,%s,%s,"
            "%.4f,%.4f,%.4f,%s,"
            "%.4f,%.4f,%.1f,"
            "%.4f,%.4f,%.4f,%.4f,"
            "%.4f,%.4f,"
            "%d\n",
            f.time_sec,
            (long long) f.sample_index,
            modeName (f.selected_mode),
            modeName (f.recommended_mode),
            (double) f.recommendation_confidence,
            b (f.do_not_overclean),
            (unsigned) f.over_clean_reasons,
            b (f.hum_risk),
            b (f.hiss_risk),
            b (f.tail_risk),
            b (f.transient_risk),
            b (f.resonance_risk),
            (double) f.hum_ratio,
            (double) f.hiss_level,
            (double) f.hiss_level_alt,
            (double) f.transient_density,
            (double) f.tail_energy_ratio,
            (double) f.resonance_band_energy,
            (double) f.spectral_flatness,
            (double) f.flatness_delta,
            (double) f.zero_crossing_rate,
            (double) f.decay_slope,
            (double) f.tail_score,
            (double) f.structure_persistence,
            (double) f.v2_mean_gain,
            (double) f.v2_mean_gain_low,
            (double) f.v2_mean_gain_hf_mid,
            (double) f.v2_mean_gain_hf_air,
            (double) f.v2_floor_dominated_fraction,
            (double) f.v2_mean_floor_hf_mid,
            (double) f.v2_floor_dominated_fraction_hf_mid,
            (double) f.v2_mean_floor_hf_air,
            (double) f.v2_floor_dominated_fraction_hf_air,
            (double) f.v2_floor_win_hf_base_fraction,
            (double) f.v2_floor_win_hf_structure_fraction,
            (double) f.v2_floor_win_hf_low_zcr_fraction,
            (double) f.v2_floor_win_hf_decay_fraction,
            (double) f.v2_floor_win_hf_tonal_fraction,
            (double) f.v2_floor_win_hf_transient_fraction,
            (double) f.v2_floor_win_hf_threshold_fraction,
            (double) f.v2_mean_mmse_gain_hf_mid,
            (double) f.v2_mean_mmse_gain_hf_air,
            (double) f.v2_mean_signal_presence_hf_mid,
            (double) f.v2_mean_signal_presence_hf_air,
            (double) f.v2_mean_xi_hf_mid,
            (double) f.v2_mean_xi_hf_air,
            (double) f.v2_mean_gamma_hf_mid,
            (double) f.v2_mean_gamma_hf_air,
            (double) f.v2_mean_floor_gap_hf_mid,
            (double) f.v2_mean_floor_gap_hf_air,
            (double) f.v2_seed_weight,
            f.v2_fft_size,
            b (f.v2_onset_active),
            (double) f.actual_wet_mix,
            (double) f.v2_dry_path_rms,
            (double) f.v2_wet_path_rms,
            (double) f.v2_post_mix_rms,
            (double) f.level_match_gain,
            (double) f.level_match_ref_rms,
            (double) f.pre_levelmatch_rms,
            (double) f.post_levelmatch_rms,
            (double) f.est_latency_ms,
            b (f.has_noise_profile),
            b (f.capturing_noise),
            (unsigned) f.dropped_frames_count,
            // Extended values
            sessionId.toRawUTF8(),
            routingName (f.routing_mode),
            b (f.mode_change_marker),
            (double) f.hf_mid_flatness,
            (double) f.hf_air_flatness,
            (double) f.hf_air_to_hf_mid_energy_db,
            b (f.cpu_sleep_active),
            (double) f.hum_50_score,
            (double) f.hum_60_score,
            (double) f.hum_active_hz,
            (double) f.v2_smoothed_hf_air_flatness,
            (double) f.v2_cand_a_hf_air_active_fraction,
            (double) f.v2_cand_a_hf_air_energy_ratio_blocked_fraction,
            (double) f.v2_cand_b_hf_air_energy_ratio_blocked_fraction,
            (double) f.v2_hf_upward_slew_limited_fraction,
            (double) f.v2_event_aware_penalty_fraction,
            ws
        );
        csvStream << buf;
        ++framesWritten;

        // Update per-session stats for JSON summary
        modeCount   [juce::jlimit (0, 7, f.selected_mode)]++;
        recModeCount[juce::jlimit (0, 7, f.recommended_mode)]++;
        if (ws != 0)          ++warningFrames;
        if (f.cpu_sleep_active) ++cpuSleepFrames;
        lastTimeSec  = f.time_sec;
        sumV2Gain   += (double) f.v2_mean_gain;
        sessionDropped += f.dropped_frames_count;
    }

    // ── JSON summary (message thread, called once after final CSV drain) ──────

    // Escape the five characters that would produce invalid JSON inside a quoted string.
    // Backslash must be replaced first to avoid double-escaping subsequent substitutions.
    static juce::String jsonEscapeString (const juce::String& s)
    {
        return s.replace ("\\", "\\\\")
                 .replace ("\"", "\\\"")
                 .replace ("\n", "\\n")
                 .replace ("\r", "\\r")
                 .replace ("\t", "\\t");
    }

    void writeJsonSummary()
    {
        if (jsonPath.isEmpty() || framesWritten == 0)
            return;

        std::ofstream j (jsonPath.toRawUTF8(), std::ios::out | std::ios::trunc);
        if (!j.is_open())
            return;

        const double meanGain  = framesWritten > 0
                                   ? sumV2Gain / (double) framesWritten : 0.0;
        const double warnRate  = framesWritten > 0
                                   ? (double) warningFrames  / (double) framesWritten : 0.0;
        const double sleepRate = framesWritten > 0
                                   ? (double) cpuSleepFrames / (double) framesWritten : 0.0;

        j << "{\n";
        j << "  \"session_id\": \""       << jsonEscapeString (sessionId).toRawUTF8()                     << "\",\n";
        j << "  \"plugin_version\": \""   << jsonEscapeString (storedMeta.pluginVersion).toRawUTF8()      << "\",\n";
        j << "  \"case_id\": \""          << jsonEscapeString (storedMeta.caseId).toRawUTF8()             << "\",\n";
        j << "  \"source_file\": \""      << jsonEscapeString (storedMeta.sourceFile).toRawUTF8()         << "\",\n";
        j << "  \"sample_rate\": "        << storedMeta.sampleRate                                        << ",\n";
        j << "  \"block_size\": "         << storedMeta.blockSize                                         << ",\n";
        j << "  \"mode_at_start\": \""    << jsonEscapeString (storedMeta.modeAtStart).toRawUTF8()        << "\",\n";
        j << "  \"frames_written\": "     << (long long) framesWritten                 << ",\n";
        j << "  \"duration_sec\": "       << lastTimeSec                               << ",\n";
        j << "  \"total_dropped_frames\": " << (unsigned long long) sessionDropped     << ",\n";

        j << "  \"mode_histogram\": {\n";
        for (int i = 0; i < 6; ++i)
        {
            j << "    \"" << modeName (i) << "\": " << (long long) modeCount[i];
            j << (i < 5 ? "," : "") << "\n";
        }
        j << "  },\n";

        j << "  \"recommended_histogram\": {\n";
        for (int i = 0; i < 6; ++i)
        {
            j << "    \"" << modeName (i) << "\": " << (long long) recModeCount[i];
            j << (i < 5 ? "," : "") << "\n";
        }
        j << "  },\n";

        char stats[256];
        std::snprintf (stats, sizeof(stats),
            "  \"warning_rate\": %.4f,\n"
            "  \"mean_v2_gain\": %.4f,\n"
            "  \"cpu_sleep_rate\": %.4f\n",
            warnRate, meanGain, sleepRate);
        j << stats;
        j << "}\n";
    }

    // ── Members ───────────────────────────────────────────────────────────────

    std::atomic<bool>                 loggingActive { false };
    std::atomic<uint32_t>             droppedCount  { 0 };
    juce::AbstractFifo                fifo          { kRingSize };
    std::array<TelemetryFrame, kRingSize> ring;

    std::ofstream  csvStream;
    juce::String   csvPath;
    juce::String   jsonPath;
    int64_t        framesWritten = 0;

    // Session identity and stored metadata for JSON summary
    juce::String       sessionId;
    TelemetryMetadata  storedMeta;

    // Per-session stats accumulated in writeRow() for JSON summary
    int64_t  modeCount[8]    = {};
    int64_t  recModeCount[8] = {};
    int64_t  warningFrames   = 0;
    int64_t  cpuSleepFrames  = 0;
    double   lastTimeSec     = 0.0;
    double   sumV2Gain       = 0.0;
    uint32_t sessionDropped  = 0;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (EvaluationTelemetryLogger)
};
