#pragma once

/// Processing mode identifiers — shared between PluginProcessor and DSP classes
/// (ModeRecommender, RecommendationState) so neither pulls the full processor header.
/// PluginProcessor re-exports this enum via a class-scope `using` declaration for
/// backward compatibility with code that references AmpReturnNoiseFixAudioProcessor::ProcessingMode.
enum class ProcessingMode
{
    Bypass      = 0,
    PegBaseline = 1,  // ProfileEnergyGate multiband noise gate
    HumSafe     = 2,
    HissSafe    = 3,
    TailSafe    = 4,
    Balanced    = 5
};
