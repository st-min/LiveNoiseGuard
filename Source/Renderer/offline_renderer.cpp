/**
 * offline_renderer.cpp  —  Headless command-line render tool.
 *
 * Reads a WAV, processes it through the real AmpReturnNoiseFixAudioProcessor
 * DSP path, writes the processed WAV and a lightweight telemetry CSV.
 *
 * Usage:
 *   AmpReturnNoiseFix_Renderer \
 *       --input  <in.wav> \
 *       --output <out.wav> \
 *       [--telemetry   <telem.csv>] \
 *       [--mode        bypass|peg|humsafe|hisssafe|tailsafe|balanced] \
 *       [--wet-mix     0..1] \
 *       [--threshold-db  -70..-20] \
 *       [--release-ms  50..900] \
 *       [--high-band-gain-db  -20..0] \
 *       [--block-size  int  (default 512)] \
 *       [--sample-rate double (default: from input file)]
 *
 * Build:
 *   cmake --build build --config Release --target AmpReturnNoiseFix_Renderer
 */

#include <JuceHeader.h>
#include "PluginProcessor.h"

#include <fstream>
#include <iostream>
#include <map>
#include <string>

// ──────────────────────────────────────────────────────────────────────────────
// createEditor stub — renderer never shows a UI.
// ──────────────────────────────────────────────────────────────────────────────
juce::AudioProcessorEditor* AmpReturnNoiseFixAudioProcessor::createEditor()
{
    return nullptr;
}

// ──────────────────────────────────────────────────────────────────────────────
// Minimal CLI parser:  --key value  pairs, ignores flags without a value.
// ──────────────────────────────────────────────────────────────────────────────
static std::map<std::string, std::string> parseArgs (int argc, char* argv[])
{
    std::map<std::string, std::string> result;
    for (int i = 1; i < argc - 1; ++i)
    {
        std::string key (argv[i]);
        if (key.size() >= 2 && key[0] == '-' && key[1] == '-')
        {
            std::string val (argv[i + 1]);
            // Distinguish --flag from negative numbers like -38.0
            bool isFlag = val.size() >= 2 && val[0] == '-' && val[1] == '-';
            if (!val.empty() && !isFlag)
            {
                result[key] = val;
                ++i;
            }
        }
    }
    return result;
}

static std::string argGet (const std::map<std::string, std::string>& m,
                           const std::string& key,
                           const std::string& def = "")
{
    auto it = m.find (key);
    return it != m.end() ? it->second : def;
}

// ──────────────────────────────────────────────────────────────────────────────
// Mode name → integer index (matches ProcessingMode enum order).
// ──────────────────────────────────────────────────────────────────────────────
static int modeFromString (const std::string& s)
{
    if (s == "bypass")                      return 0;
    if (s == "peg" || s == "pegbaseline")   return 1;
    if (s == "humsafe")                     return 2;
    if (s == "hisssafe")                    return 3;
    if (s == "tailsafe")                    return 4;
    if (s == "balanced")                    return 5;
    return -1;
}

// ──────────────────────────────────────────────────────────────────────────────
// main
// ──────────────────────────────────────────────────────────────────────────────
int main (int argc, char* argv[])
{
    juce::ScopedJuceInitialiser_GUI juceInit;

    auto args = parseArgs (argc, argv);

    if (args.count ("--input") == 0 || args.count ("--output") == 0)
    {
        std::cerr <<
            "AmpReturnNoiseFix offline renderer\n\n"
            "Required:\n"
            "  --input   <in.wav>\n"
            "  --output  <out.wav>\n\n"
            "Optional:\n"
            "  --telemetry        <telem.csv>\n"
            "  --mode             bypass|peg|humsafe|hisssafe|tailsafe|balanced  (default: hisssafe)\n"
            "  --wet-mix          0..1\n"
            "  --threshold-db     -70..-20\n"
            "  --release-ms       50..900\n"
            "  --high-band-gain-db  -20..0\n"
            "  --block-size       int  (default 512)\n"
            "  --sample-rate      double (default from input file)\n";
        return 1;
    }

    const std::string inputPath     = argGet (args, "--input");
    const std::string outputPath    = argGet (args, "--output");
    const std::string telemetryPath = argGet (args, "--telemetry");
    const std::string modeStr       = argGet (args, "--mode", "hisssafe");
    const std::string wetMixStr     = argGet (args, "--wet-mix");
    const std::string threshStr     = argGet (args, "--threshold-db");
    const std::string releaseStr    = argGet (args, "--release-ms");
    const std::string hbgStr        = argGet (args, "--high-band-gain-db");

    int blockSize = 512;
    if (args.count ("--block-size"))
        blockSize = std::stoi (args.at ("--block-size"));
    blockSize = juce::jlimit (64, 4096, blockSize);

    const int modeIdx = modeFromString (modeStr);
    if (modeIdx < 0)
    {
        std::cerr << "Unknown mode: " << modeStr << "\n";
        return 1;
    }

    // ── Read input WAV ────────────────────────────────────────────────────────
    juce::AudioFormatManager formatManager;
    formatManager.registerBasicFormats();

    auto inputFile = juce::File (juce::String (inputPath));
    std::unique_ptr<juce::AudioFormatReader> reader (
        formatManager.createReaderFor (inputFile));
    if (!reader)
    {
        std::cerr << "Cannot read: " << inputPath << "\n";
        return 1;
    }

    const int    numSrcChannels = static_cast<int> (reader->numChannels);
    const int    numSrcSamples  = static_cast<int> (reader->lengthInSamples);
    double sampleRate = reader->sampleRate;
    if (args.count ("--sample-rate"))
        sampleRate = std::stod (args.at ("--sample-rate"));

    juce::AudioBuffer<float> srcBuf (numSrcChannels, numSrcSamples);
    reader->read (&srcBuf, 0, numSrcSamples, 0, true, numSrcChannels > 1);
    reader.reset();

    // Processor requires stereo I/O; up-mix mono input if needed.
    juce::AudioBuffer<float> stereoIn (2, numSrcSamples);
    stereoIn.clear();
    stereoIn.copyFrom (0, 0, srcBuf, 0,                        0, numSrcSamples);
    stereoIn.copyFrom (1, 0, srcBuf, numSrcChannels > 1 ? 1 : 0, 0, numSrcSamples);

    // ── Create and prepare processor ──────────────────────────────────────────
    AmpReturnNoiseFixAudioProcessor processor;
    processor.prepareToPlay (sampleRate, blockSize);

    // Set mode before first processBlock; updateBackendIfNeeded() reads currentMode.
    processor.currentMode.store (modeIdx);

    // Write APVTS parameters directly via the raw atomic pointer (denormalized value).
    // Only set parameters that were explicitly provided on the command line.
    auto setParam = [&] (const char* id, float value)
    {
        if (auto* p = processor.apvts.getRawParameterValue (id))
            p->store (value, std::memory_order_relaxed);
    };

    if (!wetMixStr.empty())   setParam ("wetMix",         std::stof (wetMixStr));
    if (!threshStr.empty())   setParam ("thresholdDb",    std::stof (threshStr));
    if (!releaseStr.empty())  setParam ("releaseMs",      std::stof (releaseStr));
    if (!hbgStr.empty())      setParam ("highBandGainDb", std::stof (hbgStr));

    // ── Pad input and allocate output ─────────────────────────────────────────
    // The processor reports kGlobalLatencySamples of latency. To produce a
    // complete, latency-compensated render, feed (source + latency) samples total
    // and discard the first latency samples of output (ramp-up / zero-stuffed region).
    const int latency      = AmpReturnNoiseFixAudioProcessor::kGlobalLatencySamples;
    const int totalSamples = numSrcSamples + latency;

    juce::AudioBuffer<float> paddedIn (2, totalSamples);
    paddedIn.clear();
    paddedIn.copyFrom (0, 0, stereoIn, 0, 0, numSrcSamples);
    paddedIn.copyFrom (1, 0, stereoIn, 1, 0, numSrcSamples);

    juce::AudioBuffer<float> processedOut (2, totalSamples);
    processedOut.clear();

    // ── Open telemetry CSV ────────────────────────────────────────────────────
    // Columns match the subset read by ingest_sweep_results.py (TELEMETRY_COLUMNS).
    // Rows starting with "# " are treated as comments and skipped by pandas.
    // level_match_gain, level_match_ref_rms, pre/post_levelmatch_rms are read
    // from diagLevelMatchGain / diagLevelMatchRefRms / diagPre|PostLevelMatchRms
    // public atomics, updated each processBlock.
    std::ofstream telemOut;
    if (!telemetryPath.empty())
    {
        juce::File (juce::String (telemetryPath)).getParentDirectory().createDirectory();
        telemOut.open (telemetryPath.c_str(), std::ios::out | std::ios::trunc);
        if (telemOut.is_open())
        {
            // Echo CLI args so ingest_sweep_results.py can recover intended params
            // without joining back to the candidate CSV.
            telemOut << "# renderer: AmpReturnNoiseFix_Renderer (offline)\n"
                     << "# mode: "          << modeStr    << "\n"
                     << "# sample_rate: "   << sampleRate << "\n"
                     << "# block_size: "    << blockSize  << "\n"
                     << "# plugin_reported_latency_samples: " << latency << "\n"
                     << "# est_latency_ms: " << (latency * 1000.0 / sampleRate) << "\n"
                     << "# actual_wet_mix_arg: "
                     << (wetMixStr.empty() ? "hold" : wetMixStr)  << "\n"
                     << "# actual_threshold_db_arg: "
                     << (threshStr.empty() ? "hold" : threshStr)  << "\n"
                     << "# actual_release_ms_arg: "
                     << (releaseStr.empty() ? "hold" : releaseStr) << "\n"
                     << "# actual_high_band_gain_db_arg: "
                     << (hbgStr.empty() ? "hold" : hbgStr) << "\n"
                     << "time_sec,"
                        "actual_wet_mix,"
                        "recommended_mode,recommendation_confidence,do_not_overclean,"
                        "over_clean_reasons,rec_hum_risk,rec_hiss_risk,rec_tail_risk,"
                        "rec_transient_risk,rec_resonance_risk,"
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
                        "level_match_gain,"
                        "hum_ratio,hiss_level,hiss_level_alt,transient_density,tail_energy_ratio,"
                        "resonance_band_energy,spectral_flatness,flatness_delta,"
                        "zero_crossing_rate,decay_slope,tail_score,structure_persistence,"
                        "hf_mid_flatness,hf_air_flatness,hf_air_to_hf_mid_energy_db,"
                        "v2_dry_path_rms,v2_wet_path_rms,v2_post_mix_rms,"
                        "level_match_ref_rms,pre_levelmatch_rms,post_levelmatch_rms,"
                        "v2_smoothed_hf_air_flatness,v2_cand_a_hf_air_active_fraction,"
                        "v2_cand_a_hf_air_energy_ratio_blocked_fraction,"
                        "v2_cand_b_hf_air_energy_ratio_blocked_fraction,"
                        "v2_hf_upward_slew_limited_fraction,"
                        "v2_event_aware_penalty_fraction\n";
        }
        else
        {
            std::cerr << "Warning: cannot open telemetry file: " << telemetryPath << "\n";
        }
    }

    // ── Process in blocks ─────────────────────────────────────────────────────
    juce::MidiBuffer midi;

    for (int offset = 0; offset < totalSamples; offset += blockSize)
    {
        const int blockLen = juce::jmin (blockSize, totalSamples - offset);

        juce::AudioBuffer<float> block (2, blockLen);
        block.copyFrom (0, 0, paddedIn, 0, offset, blockLen);
        block.copyFrom (1, 0, paddedIn, 1, offset, blockLen);

        processor.processBlock (block, midi);

        processedOut.copyFrom (0, offset, block, 0, 0, blockLen);
        processedOut.copyFrom (1, offset, block, 1, 0, blockLen);

        // Sample diagnostics from public atomics after each block.
        // v2_dry_path_rms > 0 is used by ingest_sweep_results.py to filter silence.
        if (telemOut.is_open())
        {
            const double timeSec = (double) offset / sampleRate;
            const auto&  feat    = processor.getFeatures();
            const auto&  rec     = processor.getRecommendation();

            char row[1600];
            std::snprintf (row, sizeof (row),
                "%.6f,"
                "%.4f,"
                "%d,%.4f,%d,%u,%d,%d,%d,%d,%d,"
                "%.4f,%.4f,%.4f,%.4f,"
                "%.4f,"
                "%.4f,%.4f,"
                "%.4f,%.4f,"
                "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,"
                "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,"
                "%.4f,"
                "%.4f,%.4f,%.4f,%.4f,%.4f,"
                "%.4f,%.4f,%.4f,"
                "%.4f,%.4f,%.4f,%.4f,"
                "%.4f,%.4f,%.4f,"
                "%.6f,%.6f,%.6f,"
                "%.6f,%.6f,%.6f,"
                "%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                timeSec,
                (double) processor.v2ActualWetMix.load (std::memory_order_relaxed),
                rec.valid ? static_cast<int> (rec.recommendedMode) : 0,
                rec.valid ? (double) rec.confidence : 0.0,
                rec.valid && rec.doNotOverClean ? 1 : 0,
                rec.valid ? (unsigned) static_cast<uint8_t> (rec.overCleanReasons) : 0u,
                rec.valid && rec.humRisk ? 1 : 0,
                rec.valid && rec.hissRisk ? 1 : 0,
                rec.valid && rec.tailRisk ? 1 : 0,
                rec.valid && rec.transientRisk ? 1 : 0,
                rec.valid && rec.resonanceRisk ? 1 : 0,
                (double) processor.v2MeanGain.load (std::memory_order_relaxed),
                (double) processor.v2MeanGainLow.load (std::memory_order_relaxed),
                (double) processor.v2MeanGainHfMid.load (std::memory_order_relaxed),
                (double) processor.v2MeanGainHfAir.load (std::memory_order_relaxed),
                (double) processor.v2FloorDominatedFraction.load (std::memory_order_relaxed),
                (double) processor.v2MeanFloorHfMid.load (std::memory_order_relaxed),
                (double) processor.v2FloorDominatedFractionHfMid.load (std::memory_order_relaxed),
                (double) processor.v2MeanFloorHfAir.load (std::memory_order_relaxed),
                (double) processor.v2FloorDominatedFractionHfAir.load (std::memory_order_relaxed),
                (double) processor.v2FloorWinHfBaseFraction.load (std::memory_order_relaxed),
                (double) processor.v2FloorWinHfStructureFraction.load (std::memory_order_relaxed),
                (double) processor.v2FloorWinHfLowZcrFraction.load (std::memory_order_relaxed),
                (double) processor.v2FloorWinHfDecayFraction.load (std::memory_order_relaxed),
                (double) processor.v2FloorWinHfTonalFraction.load (std::memory_order_relaxed),
                (double) processor.v2FloorWinHfTransientFraction.load (std::memory_order_relaxed),
                (double) processor.v2FloorWinHfThresholdFraction.load (std::memory_order_relaxed),
                (double) processor.v2MeanMmseGainHfMid.load       (std::memory_order_relaxed),
                (double) processor.v2MeanMmseGainHfAir.load       (std::memory_order_relaxed),
                (double) processor.v2MeanSignalPresenceHfMid.load (std::memory_order_relaxed),
                (double) processor.v2MeanSignalPresenceHfAir.load (std::memory_order_relaxed),
                (double) processor.v2MeanXiHfMid.load             (std::memory_order_relaxed),
                (double) processor.v2MeanXiHfAir.load             (std::memory_order_relaxed),
                (double) processor.v2MeanGammaHfMid.load          (std::memory_order_relaxed),
                (double) processor.v2MeanGammaHfAir.load          (std::memory_order_relaxed),
                (double) processor.v2MeanFloorGapHfMid.load       (std::memory_order_relaxed),
                (double) processor.v2MeanFloorGapHfAir.load       (std::memory_order_relaxed),
                (double) processor.diagLevelMatchGain.load (std::memory_order_relaxed),
                feat.valid ? (double) feat.humRatio : 0.0,
                feat.valid ? (double) feat.hissLevel     : 0.0,
                feat.valid ? (double) feat.hissLevelAlt  : 0.0,
                feat.valid ? (double) feat.transientDensity : 0.0,
                feat.valid ? (double) feat.tailEnergyRatio : 0.0,
                feat.valid ? (double) feat.resonanceBandEnergy : 0.0,
                feat.valid ? (double) feat.spectralFlatness : 0.0,
                feat.valid ? (double) feat.flatnessDelta : 0.0,
                feat.valid ? (double) feat.zeroCrossingRate : 0.0,
                feat.valid ? (double) feat.decaySlope : 0.0,
                feat.valid ? (double) feat.tailScore : 0.0,
                feat.valid ? (double) feat.structurePersistence : 0.0,
                feat.valid ? (double) feat.hfMidFlatness : 0.0,
                feat.valid ? (double) feat.hfAirFlatness : 0.0,
                feat.valid ? (double) feat.hfAirToHfMidEnergyDb : 0.0,
                (double) processor.v2DryPathRms.load (std::memory_order_relaxed),
                (double) processor.v2WetPathRms.load (std::memory_order_relaxed),
                (double) processor.v2PostMixRms.load (std::memory_order_relaxed),
                (double) processor.diagLevelMatchRefRms.load  (std::memory_order_relaxed),
                (double) processor.diagPreLevelMatchRms.load  (std::memory_order_relaxed),
                (double) processor.diagPostLevelMatchRms.load (std::memory_order_relaxed),
                (double) processor.v2SmoothedHfAirFlatness.load    (std::memory_order_relaxed),
                (double) processor.v2CandAHfAirActiveFraction.load (std::memory_order_relaxed),
                (double) processor.v2CandAHfAirEnergyRatioBlockedFraction.load (std::memory_order_relaxed),
                (double) processor.v2CandBHfAirEnergyRatioBlockedFraction.load (std::memory_order_relaxed),
                (double) processor.v2HfUpwardSlewLimitedFraction.load (std::memory_order_relaxed),
                (double) processor.v2EventAwarePenaltyFraction.load (std::memory_order_relaxed));
            telemOut << row;
        }
    }

    if (telemOut.is_open())
        telemOut.close();

    processor.releaseResources();

    // ── Write output WAV ──────────────────────────────────────────────────────
    // Discard the first `latency` samples (latency ramp-up); write the rest.
    // This gives numSrcSamples of latency-compensated output.
    const int writeStart   = juce::jmin (latency, totalSamples);
    const int writeSamples = juce::jmax (0, totalSamples - writeStart);

    auto outputFile = juce::File (juce::String (outputPath));
    outputFile.getParentDirectory().createDirectory();

    juce::WavAudioFormat wavFmt;
    std::unique_ptr<juce::AudioFormatWriter> writer (
        wavFmt.createWriterFor (
            new juce::FileOutputStream (outputFile),
            sampleRate,
            2u,
            24,
            {},
            0));
    if (!writer)
    {
        std::cerr << "Cannot create output: " << outputPath << "\n";
        return 1;
    }

    if (writeSamples > 0)
        writer->writeFromAudioSampleBuffer (processedOut, writeStart, writeSamples);
    writer.reset();

    std::cout << "Rendered: " << outputPath
              << "  (" << writeSamples << " samples, "
              << sampleRate << " Hz, mode=" << modeStr << ")\n";
    return 0;
}
