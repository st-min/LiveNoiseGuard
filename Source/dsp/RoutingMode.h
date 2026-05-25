#pragma once

/// Input routing modes — how channels are normalized before processing.
/// Applied after analysis (pushFftAndCompute) and before backend dispatch.
enum class RoutingMode
{
    Auto     = 0, ///< Auto-detect: duplicates the active mono channel when the other is silent
    Stereo   = 1, ///< Pass L and R unchanged
    MonoL_LR = 2, ///< Duplicate channel 0 (L) to both outputs
    MonoR_LR = 3, ///< Duplicate channel 1 (R) to both outputs
    SumMono  = 4  ///< Sum L+R * 0.5, apply to both outputs
};
