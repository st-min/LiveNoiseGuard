#!/usr/bin/env python3
"""Extract reviewable deterministic rule candidates from broad-sweep telemetry.

This is an offline analysis tool only.  Its output is a shallow, inspectable
decision tree and feature summary intended to guide hand-written
ModeRecommender rules.  It must not be treated as a runtime model.

Stage 2 features are enabled when --labels is provided.  Stage 1 output is
unchanged when --labels is omitted.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text


FEATURES = [
    "telemetry_hum_ratio_mean",
    "telemetry_hiss_level_mean",
    "telemetry_hiss_level_alt_mean",
    "telemetry_tail_energy_ratio_mean",
    "telemetry_resonance_band_energy_mean",
    "telemetry_spectral_flatness_mean",
    "telemetry_zero_crossing_rate_mean",
    "telemetry_tail_score_mean",
    "telemetry_structure_persistence_mean",
    "telemetry_hf_air_flatness_mean",
    "telemetry_hf_air_to_hf_mid_energy_db_mean",
    "telemetry_transient_density_mean",
    "telemetry_flatness_delta_mean",
    "telemetry_decay_slope_mean",
]

# Interaction features added for Stage 2.  Not used in Stage 1 report.
INTERACTION_FEATURE_DEFS: list[tuple[str, str]] = [
    # (column_name, description)
    ("hum_x_resonance",          "humRatio × resonanceBandEnergy"),
    ("hum_x_zcr",                "humRatio × zeroCrossingRate"),
    ("hum_x_tail_energy",        "humRatio × tailEnergyRatio"),
    ("hiss_x_hiss_alt",          "hissLevel × hissLevelAlt  [diagnostic — not runtime]"),
    ("tail_score_x_tail_energy", "tailScore × tailEnergyRatio"),
    ("struct_persist_x_low_zcr", "structurePersistence × (1 − zeroCrossingRate)"),
    ("transient_x_tail_energy",  "transientDensity × tailEnergyRatio"),
    ("resonance_x_hfmid_norm",   "resonanceBandEnergy × norm(hfAirToHfMidEnergyDb)"),
]
INTERACTION_FEATURES = [name for name, _ in INTERACTION_FEATURE_DEFS]

# Frame-level stats computed from per-source telemetry CSVs (Stage 2B / Stage 3).
# These are never used in the runtime recommender — offline analysis only.
FRAMELEVEL_STAT_COLS = [
    "tailScore_gt15_frac",          # fraction of frames where tailScore > 0.15
    "tailScore_p90",                 # 90th percentile tailScore
    "droneEv_p50",                   # median offline droneEvidence (Patch D approximation)
    "tailE_p50",                     # median tailEnergyRatio
    "sp_p90",                        # 90th percentile structurePersistence
    "droneScoreGuard_mean",          # mean of proposed Rule B1 guard (1 - smoothstep(0,0.08,tailScore))
    # Stage 3 additions (Patch F residual discriminator analysis)
    "transientDensity_mean_fl",      # mean transientDensity from frame-level CSV
    "transientDensity_p90",          # 90th percentile transientDensity
    "phraseActivityRatio",           # transientDensity_p90 / max(transientDensity_mean, 0.01)
    "interNoteResonanceIndex",       # mean tailE on inter-note resonance frames
    "interNoteResonanceFrac",        # fraction of frames matching inter-note resonance predicate
    "droneContinuityIndex",          # fraction of frames matching continuous-drone predicate
    "cleanForegroundSuppressionRisk",  # fraction of frames where cleanForegroundSustain guard fires
    "bodySustainTailRescueFrac",     # fraction of frames matching bodySustainTailRescue predicate
    # Stage 4 additions (TailSafe under-selection discriminators)
    "highResLowTransFrac",           # fraction of frames where res > 0.85 AND transD < 0.10 (VL001 rescue signal)
    "moderateHissHighResFrac",       # fraction of frames where 0.02 < hiss < 0.15 AND res > 0.80 (TS001c signal)
    # Stage 4B: sActiveTailFrac EMA at canonical operating points (tau=1.5s)
    "sAtf_A_tau15_mean",             # mean EMA value for variant A (tailScore > 0.08), tau=1.5s
    "sAtf_C_tau15_mean",             # mean EMA value for variant C (tailScore > 0.08 AND tailEnergyRatio > 0.20)
    "sAtf_A_tau15_p90",              # p90 EMA value for variant A, tau=1.5s
    "sAtf_C_tau15_p90",              # p90 EMA value for variant C, tau=1.5s
    "sAtf_cfs_overlap_A",            # overlap(EMA_A > 0.15 AND cleanFG), tau=1.5s — VL001 rescue coverage signal
    "sAtf_cfs_overlap_C",            # overlap(EMA_C > 0.15 AND cleanFG), tau=1.5s — discriminator for VL001 vs HH002a
    # Stage 4C: structurePersistence + transientDensity on cleanFG frames (bowed-sustain separator)
    "sp_on_cfs_mean",                # mean structurePersistence on cleanFG frames
    "sp_on_cfs_p90",                 # p90 structurePersistence on cleanFG frames
    "td_on_cfs_mean",                # mean transientDensity on cleanFG frames
    "td_on_cfs_p90",                 # p90 transientDensity on cleanFG frames
    "sp_td_rescue_frac",             # frac(all frames: cleanFG AND sp>0.05 AND td<0.12) — bowed-sustain rescue
    "sp_td_rescue_frac_of_cfs",      # sp_td_rescue_frac / cleanFG_frac (cleanFG coverage fraction)
    # Stage 4D: sRecentHissActivity / sRecentTailActivity EMA (TS001c ambient-tail recovery)
    "hiss_on_cfs_mean",              # mean hissLevel on cleanFG frames
    "hiss_on_noncfs_mean",           # mean hissLevel on non-cleanFG frames
    "sRha_tau15_h02_mean",           # mean sRecentHissActivity at tau=1.5s, hiss_thresh=0.02
    "sRha_tau15_h02_cfs_mean",       # mean sRha on cleanFG frames (tau=1.5s)
    "sRha_tau15_h02_rescue_frac",    # frac(cleanFG AND sRha > 0.10) — Stage 4D canonical rescue
    "sRta_tau15_t08_mean",           # mean sRecentTailActivity at tau=1.5s, tail_thresh=0.08
    "sRta_tau15_t08_cfs_mean",       # mean sRta on cleanFG frames (tau=1.5s)
]

# 19 sources for Stage 4B sActiveTailFrac guard-table analysis.
STAGE4B_FOCUS_SOURCES = [
    "VL001_violin_long_note_flanger",
    "TS001c_guitar_ambient_tail_part03",
    "TS001a_guitar_ambient_tail_part01",
    "TS001b_guitar_ambient_tail_part02",
    "TS002a_sustain_guitar_no_pick_part01",
    "TS003_distorted_guitar_drone",
    "FB001a_electric_guitar_feedback_layers_part01",
    "FB001b_electric_guitar_feedback_layers_part02",
    "SP001_synth_pad_molten_iron",
    "HH002a_guitar_harmonics_reference_part01",
    "HH002b_guitar_harmonics_reference_part02",
    "TR001a_guitar_bending_clean",
    "TR001b_guitar_bending_noise",
    "TR003a_electric_guitar_riff_part01",
    "TR003b_electric_guitar_riff_part02",
    "MX001_rock_loop_mixed",
    "HM001_guitar_sustain_with_hum",
    "HM002_50hz_transformer_44k",
    "HS001_tape_hiss_44k",
]

# 24 sources for Stage 4D hiss/tail EMA guard-table analysis.
STAGE4D_FOCUS_SOURCES = [
    "TS001c_guitar_ambient_tail_part03",        # rescue target
    "TS001a_guitar_ambient_tail_part01",
    "TS001b_guitar_ambient_tail_part02",
    "TS002a_sustain_guitar_no_pick_part01",
    "TS003_distorted_guitar_drone",
    "VL001_violin_long_note_flanger",
    "HH002a_guitar_harmonics_reference_part01",
    "HH002b_guitar_harmonics_reference_part02",
    "HH001a_guitar_harmonics_with_hiss_part01",  # hiss-over-harmonics guard (critical)
    "HH001b_guitar_harmonics_with_hiss_part02",  # hiss-over-harmonics guard (critical)
    "TR001a_guitar_bending_clean",
    "TR001b_guitar_bending_noise",
    "HS001_tape_hiss_44k",
    "HM002_50hz_transformer_44k",
    "FB001a_electric_guitar_feedback_layers_part01",
    "FB001b_electric_guitar_feedback_layers_part02",
    "SP001_synth_pad_molten_iron",
    "WA001a_wind_ambient_synth_texture_part01",  # wind texture — hiss-like risk
    "WA001b_wind_ambient_synth_texture_part02",  # wind texture — hiss-like risk
    "VC001a_vocal_choir_drone_synth_part01",
    "VC001b_vocal_choir_drone_synth_part02",
    "MX001_rock_loop_mixed",
    "TR003a_electric_guitar_riff_part01",
    "TR003b_electric_guitar_riff_part02",
]

# 19 sources for focused Stage 3 guard-table analysis.
STAGE3_FOCUS_SOURCES = [
    "TR003a_electric_guitar_riff_part01",
    "TR003b_electric_guitar_riff_part02",
    "MX001_rock_loop_mixed",
    "TS003_distorted_guitar_drone",
    "FB001a_electric_guitar_feedback_layers_part01",
    "FB001b_electric_guitar_feedback_layers_part02",
    "SP001_synth_pad_molten_iron",
    "TS001a_guitar_ambient_tail_part01",
    "TS001c_guitar_ambient_tail_part03",
    "TS002a_sustain_guitar_no_pick_part01",
    "VL001_violin_long_note_flanger",
    "HH002a_guitar_harmonics_reference_part01",
    "HH002b_guitar_harmonics_reference_part02",
    "TR001a_guitar_bending_clean",
    "TR001b_guitar_bending_noise",
    "HM002_50hz_transformer_44k",
    "BS001_bass_sustain",
    "RM001_rock_band_rehearsal_studio",
    "HM001_guitar_sustain_with_hum",
]


MODE_BY_CODE = {
    2: "HumSafe",
    3: "HissSafe",
    4: "TailSafe",
    5: "Balanced",
}


def policy_target(row: pd.Series) -> tuple[str, str]:
    """Return (target_mode, label_status) from current product policy.

    The label is intentionally conservative.  Ambiguous or unresolved source
    classes are excluded from tree fitting rather than forced into a class.
    """
    role = str(row.get("source_role", ""))
    case_id = str(row.get("case_id", ""))

    if "hiss_only" in role:
        return "HissSafe", "included"
    if "hum_only" in role:
        return "HumSafe", "included"

    if any(token in role for token in [
        "tail_heavy",
        "sustain_tail",
        "harmonic_drone",
        "feedback_bloom",
        "synth_pad",
        "bowed_sustain",
    ]):
        return "TailSafe", "included"

    if any(token in role for token in [
        "clean_harmonics",
        "clean_guitar",
        "transient_expression_clean",
        "transient_expression_noise",
        "transient_guitar",
        "transient_click",
        "phrase_expression",
        "room_bleed",
        "mixed_music",
        "crowd_noise",
        "burst_click",
        "hiss_crackle_click",
        "ambiguous_texture",
        "hiss_over_harmonics",
        "hiss_harmonics_balanced",
        "hum_room_resonance",
    ]):
        return "Balanced", "included"

    if "choir_drone" in role:
        return "Balanced", "deferred_choir_drone_policy"
    if "low_sustain_body" in role or "bass_sustain" in case_id:
        return "Balanced", "deferred_bass_vs_hum_policy"
    if "hum_under_sustain" in role:
        return "Balanced", "deferred_hum_under_sustain_policy"

    return "Balanced", "deferred_unknown_policy"


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _run_ema(signal: np.ndarray, alpha: float) -> np.ndarray:
    """Apply first-order IIR (EMA) to binary signal; mirrors C++ sActiveTailFrac update."""
    s = 0.0
    out = np.empty(len(signal), dtype=float)
    for i in range(len(signal)):
        s += alpha * (float(signal[i]) - s)
        out[i] = s
    return out


def compute_framelevel_stats(source_df: pd.DataFrame) -> pd.DataFrame:
    """Read per-source frame-level telemetry CSVs and compute FRAMELEVEL_STAT_COLS.

    Offline only.  Rows with missing or unreadable telemetry_file get NaN.
    """
    stat_rows: list[dict] = []

    for _, row in source_df.iterrows():
        tfile = row.get("telemetry_file", None)
        case_id = row.get("case_id", "unknown")
        stats: dict = {col: float("nan") for col in FRAMELEVEL_STAT_COLS}
        stats["case_id"] = case_id

        if not tfile or not Path(str(tfile)).is_file():
            stat_rows.append(stats)
            continue

        try:
            frames = pd.read_csv(str(tfile), comment="#")
            if "tail_score" not in frames.columns:
                stat_rows.append(stats)
                continue

            ts = frames["tail_score"].fillna(0.0).values
            n = len(ts)
            if n == 0:
                stat_rows.append(stats)
                continue

            def _col(name: str) -> np.ndarray:
                if name in frames.columns:
                    v = frames[name].fillna(0.0).values
                    if len(v) >= n:
                        return v[:n]
                    return np.pad(v, (0, n - len(v)))
                return np.zeros(n)

            te = _col("tail_energy_ratio")
            sf = _col("spectral_flatness")
            zcr = _col("zero_crossing_rate")
            sp = _col("structure_persistence")

            stats["tailScore_gt15_frac"] = float((ts > 0.15).mean())
            stats["tailScore_p90"] = float(np.percentile(ts, 90))
            stats["tailE_p50"] = float(np.median(te))
            stats["sp_p90"] = float(np.percentile(sp, 90))

            # Offline approximation of Patch D droneEvidence.
            zcr_clamp = np.clip(zcr, 0.0, 1.0 / 0.70)
            drone_ev = (
                0.60
                * _smoothstep(0.04, 0.20, te)
                * (1.0 - sf)
                * (1.0 - 0.70 * zcr_clamp)
            )
            stats["droneEv_p50"] = float(np.median(drone_ev))

            # Proposed Rule B1: guard → 0 when tailScore > 0.08 (phrase material).
            guard = 1.0 - _smoothstep(0.0, 0.08, ts)
            stats["droneScoreGuard_mean"] = float(guard.mean())

            # --- Stage 3: Patch F residual discriminator metrics ---
            td      = _col("transient_density")
            res     = _col("resonance_band_energy")
            hiss    = _col("hiss_level")
            hiss_alt = _col("hiss_level_alt")
            hfmid_db = _col("hf_air_to_hf_mid_energy_db")
            hum     = _col("hum_ratio")

            td_mean = float(td.mean())
            td_p90  = float(np.percentile(td, 90))
            stats["transientDensity_mean_fl"] = td_mean
            stats["transientDensity_p90"]     = td_p90
            stats["phraseActivityRatio"]      = td_p90 / max(td_mean, 0.01)

            # Inter-note resonance: high tailE with low tailScore and mild transient activity.
            inr_mask = (
                (te > 0.45) & (ts < 0.14) & (td > 0.05)
                & (res >= 0.45) & (res <= 0.85)
            )
            stats["interNoteResonanceFrac"]  = float(inr_mask.mean())
            stats["interNoteResonanceIndex"] = float(te[inr_mask].mean()) if inr_mask.any() else 0.0

            # Continuous drone: high tailE, very low tailScore and transient density.
            drone_mask = (te > 0.50) & (ts < 0.12) & (td < 0.06) & (res < 0.60)
            stats["droneContinuityIndex"] = float(drone_mask.mean())

            # cleanForegroundSustain guard risk: frames where the override predicate fires.
            cfs_mask = (
                (hiss < 0.01) & (hiss_alt < 0.20) & (te < 0.32)
                & (res > 0.75) & (ts < 0.50) & (hfmid_db > -12.0)
            )
            stats["cleanForegroundSuppressionRisk"] = float(cfs_mask.mean())

            # bodySustainTailRescue eligibility: frames matching Patch F T2b predicate.
            bstr_mask = (
                (ts > 0.28) & (te > 0.28) & (hum > 0.35) & (hum < 0.75)
                & (res > 0.40) & (zcr > 0.12) & (td > 0.12) & (hiss < 0.02)
            )
            stats["bodySustainTailRescueFrac"] = float(bstr_mask.mean())

            # Stage 4: TailSafe under-selection discriminators.
            stats["highResLowTransFrac"] = float(((res > 0.85) & (td < 0.10)).mean())
            stats["moderateHissHighResFrac"] = float(
                ((hiss > 0.02) & (hiss < 0.15) & (res > 0.80)).mean()
            )

            # Stage 4B: sActiveTailFrac EMA at canonical operating points.
            # tau=1.5s; alpha derived from median frame interval.
            dt_fl = (
                float(np.median(np.diff(frames["time_sec"].values)))
                if "time_sec" in frames.columns
                else (1.0 / 86.1)
            )
            alpha_15 = 1.0 - np.exp(-dt_fl / 1.5)

            sig_a = (ts > 0.08).astype(float)
            sig_c = ((ts > 0.08) & (te > 0.20)).astype(float)
            ema_a = _run_ema(sig_a, alpha_15)
            ema_c = _run_ema(sig_c, alpha_15)

            # cleanForegroundSustain approximation (mirrors Stage 3 definition).
            cfs_fl = (
                (hiss < 0.01) & (hiss_alt < 0.20)
                & (te < 0.32) & (res > 0.75)
                & (ts < 0.50) & (hfmid_db > -12.0)
            )

            stats["sAtf_A_tau15_mean"] = float(ema_a.mean())
            stats["sAtf_C_tau15_mean"] = float(ema_c.mean())
            stats["sAtf_A_tau15_p90"]  = float(np.percentile(ema_a, 90))
            stats["sAtf_C_tau15_p90"]  = float(np.percentile(ema_c, 90))
            stats["sAtf_cfs_overlap_A"] = float(((ema_a > 0.15) & cfs_fl).mean())
            stats["sAtf_cfs_overlap_C"] = float(((ema_c > 0.15) & cfs_fl).mean())

            # Stage 4C: sp + td statistics on cleanFG frames — bowed-sustain separator.
            n_cfs = int(cfs_fl.sum())
            if n_cfs > 0:
                sp_cfs_arr = sp[cfs_fl]
                td_cfs_arr = td[cfs_fl]
                stats["sp_on_cfs_mean"] = float(sp_cfs_arr.mean())
                stats["sp_on_cfs_p90"]  = float(np.percentile(sp_cfs_arr, 90))
                stats["td_on_cfs_mean"] = float(td_cfs_arr.mean())
                stats["td_on_cfs_p90"]  = float(np.percentile(td_cfs_arr, 90))
            else:
                stats["sp_on_cfs_mean"] = 0.0
                stats["sp_on_cfs_p90"]  = 0.0
                stats["td_on_cfs_mean"] = 0.0
                stats["td_on_cfs_p90"]  = 0.0
            rescue_s4c = cfs_fl & (sp > 0.05) & (td < 0.12)
            cfs_frac_val = float(cfs_fl.mean())
            stats["sp_td_rescue_frac"] = float(rescue_s4c.mean())
            stats["sp_td_rescue_frac_of_cfs"] = float(
                rescue_s4c.mean() / cfs_frac_val if cfs_frac_val > 0.0 else 0.0
            )

            # Stage 4D: sRecentHissActivity / sRecentTailActivity EMA.
            noncfs_fl = ~cfs_fl
            stats["hiss_on_cfs_mean"] = float(hiss[cfs_fl].mean()) if cfs_fl.any() else 0.0
            stats["hiss_on_noncfs_mean"] = float(hiss[noncfs_fl].mean()) if noncfs_fl.any() else 0.0

            sig_rha = (hiss > 0.02).astype(float)
            ema_rha = _run_ema(sig_rha, alpha_15)
            stats["sRha_tau15_h02_mean"] = float(ema_rha.mean())
            stats["sRha_tau15_h02_cfs_mean"] = float(ema_rha[cfs_fl].mean()) if cfs_fl.any() else 0.0
            stats["sRha_tau15_h02_rescue_frac"] = float(((ema_rha > 0.10) & cfs_fl).mean())

            sig_rta = (ts > 0.08).astype(float)
            ema_rta = _run_ema(sig_rta, alpha_15)
            stats["sRta_tau15_t08_mean"] = float(ema_rta.mean())
            stats["sRta_tau15_t08_cfs_mean"] = float(ema_rta[cfs_fl].mean()) if cfs_fl.any() else 0.0

        except Exception:
            pass

        stat_rows.append(stats)

    if not stat_rows:
        return source_df.copy()

    stats_df = pd.DataFrame(stat_rows).set_index("case_id")
    out = source_df.copy()
    for col in FRAMELEVEL_STAT_COLS:
        if col in stats_df.columns:
            out[col] = out["case_id"].map(stats_df[col])
    return out


def simulate_patch_g_runtime_ema(
    source_df: pd.DataFrame,
    thresh_inter_values: list[float],
    thresh_drone_values: list[float],
    smoothing_seconds: list[float],
    focus_sources: list[str] | None = None,
) -> pd.DataFrame:
    """Simulate Patch G EMA guard across a threshold × smoothing grid.

    For each source + parameter combination, replay per-frame telemetry frame-by-frame
    to compute EMA approximations of sInterNoteResonance and sDroneContinuity, then
    determine whether the candidate Patch G guard would change the routing.

    Offline only.  Never used at runtime.

    EMA update rule per frame (mirrors proposed C++ implementation):
        alpha = 1 - exp(-dt / tau_seconds)
        sInterNoteResonance += alpha * (interNoteFrame - sInterNoteResonance)
        sDroneContinuity    += alpha * (droneContinuityFrame - sDroneContinuity)

    interNoteFrame = 1.0 if tailE>0.45 and tailS<0.14 and transD>0.05
                               and res in [0.45, 0.85], else 0.0
    droneContinuityFrame = 1.0 if tailE>0.50 and tailS<0.12 and transD<0.06
                                   and res<0.60, else 0.0

    Patch G guard: if sInterNoteResonance > thresh_inter
                      and sDroneContinuity  < thresh_drone
                      and current routing is TailSafe:
        -> route Balanced  (phrase over-selection recovery)
    """
    if focus_sources is None:
        focus_sources = STAGE3_FOCUS_SOURCES

    result_rows: list[dict] = []

    for _, row in source_df.iterrows():
        case_id = str(row.get("case_id", "unknown"))
        if case_id not in focus_sources:
            continue
        tfile = row.get("telemetry_file", None)
        current_modal = str(row.get("current_modal_mode", "Unknown"))
        desired = str(row.get("desired_mode_primary", "Unknown"))
        candidate_id = str(row.get("candidate_id", ""))
        notes = str(row.get("notes", ""))

        frames = None
        if tfile and Path(str(tfile)).is_file():
            try:
                frames = pd.read_csv(str(tfile), comment="#")
            except Exception:
                frames = None

        for tau in smoothing_seconds:
            for thresh_inter in thresh_inter_values:
                for thresh_drone in thresh_drone_values:
                    base_row: dict = {
                        "case_id": case_id,
                        "candidate_id": candidate_id,
                        "desired_mode": desired,
                        "current_modal": current_modal,
                        "threshold_inter": thresh_inter,
                        "threshold_drone": thresh_drone,
                        "smoothing_seconds": tau,
                        "patch_g_modal": current_modal,
                        "changed": False,
                        "guard_pass": False,
                        "sInterNoteResonance_mean": float("nan"),
                        "sInterNoteResonance_p90": float("nan"),
                        "sDroneContinuity_mean": float("nan"),
                        "sDroneContinuity_p90": float("nan"),
                        "notes": notes,
                    }

                    if frames is None or "tail_energy_ratio" not in frames.columns:
                        result_rows.append(base_row)
                        continue

                    te  = frames["tail_energy_ratio"].fillna(0.0).values
                    ts_v = frames["tail_score"].fillna(0.0).values if "tail_score" in frames.columns else np.zeros(len(te))
                    td  = frames["transient_density"].fillna(0.0).values if "transient_density" in frames.columns else np.zeros(len(te))
                    res = frames["resonance_band_energy"].fillna(0.0).values if "resonance_band_energy" in frames.columns else np.zeros(len(te))

                    n = len(te)
                    if n < 2:
                        result_rows.append(base_row)
                        continue

                    dt = float(np.median(np.diff(frames["time_sec"].values))) if "time_sec" in frames.columns else (1.0 / 86.1)
                    alpha = 1.0 - np.exp(-dt / max(tau, 1e-6))

                    s_inr = 0.0
                    s_dc  = 0.0
                    inr_trace: list[float] = []
                    dc_trace:  list[float] = []

                    for i in range(n):
                        inr_frame = 1.0 if (
                            te[i] > 0.45 and ts_v[i] < 0.14 and td[i] > 0.05
                            and res[i] >= 0.45 and res[i] <= 0.85
                        ) else 0.0
                        dc_frame = 1.0 if (
                            te[i] > 0.50 and ts_v[i] < 0.12 and td[i] < 0.06 and res[i] < 0.60
                        ) else 0.0
                        s_inr += alpha * (inr_frame - s_inr)
                        s_dc  += alpha * (dc_frame  - s_dc)
                        inr_trace.append(s_inr)
                        dc_trace.append(s_dc)

                    inr_arr = np.array(inr_trace)
                    dc_arr  = np.array(dc_trace)

                    # Use mean EMA state to determine if guard fires.
                    sinr_mean = float(inr_arr.mean())
                    sdc_mean  = float(dc_arr.mean())

                    guard_fires = (
                        sinr_mean > thresh_inter
                        and sdc_mean < thresh_drone
                        and current_modal == "TailSafe"
                    )
                    patch_g_modal = "Balanced" if guard_fires else current_modal
                    changed = patch_g_modal != current_modal

                    # guard_pass: True if the Patch G outcome is correct for this source.
                    if desired == "Balanced" and patch_g_modal == "Balanced":
                        guard_pass = True   # moved correctly
                    elif desired == "TailSafe" and patch_g_modal == "TailSafe":
                        guard_pass = True   # correctly preserved
                    elif desired == "HumSafe" and patch_g_modal == "HumSafe":
                        guard_pass = True   # unaffected — correct
                    elif desired == "HissSafe" and patch_g_modal == "HissSafe":
                        guard_pass = True   # unaffected — correct
                    elif desired == "Balanced" and patch_g_modal == "TailSafe":
                        guard_pass = False  # phrase over-selection not fixed
                    elif desired == "TailSafe" and patch_g_modal == "Balanced":
                        guard_pass = False  # tail under-selection introduced or preserved
                    else:
                        guard_pass = False

                    base_row.update({
                        "patch_g_modal": patch_g_modal,
                        "changed": changed,
                        "guard_pass": guard_pass,
                        "sInterNoteResonance_mean": round(sinr_mean, 5),
                        "sInterNoteResonance_p90": round(float(np.percentile(inr_arr, 90)), 5),
                        "sDroneContinuity_mean": round(sdc_mean, 5),
                        "sDroneContinuity_p90": round(float(np.percentile(dc_arr, 90)), 5),
                    })
                    result_rows.append(base_row)

    if not result_rows:
        return pd.DataFrame()
    return pd.DataFrame(result_rows)


def simulate_active_tail_frac_ema(
    source_df: pd.DataFrame,
    tau_values: list[float] | None = None,
    threshold_values: list[float] | None = None,
    focus_sources: list[str] | None = None,
) -> pd.DataFrame:
    """Offline EMA simulation of sActiveTailFrac across variant × tau × threshold grid.

    For each source in focus_sources, replays per-frame telemetry to compute the EMA
    approximation of sActiveTailFrac under four frame-signal variants:

        A: tailScore > 0.08
        B: tailScore > 0.08 AND resonanceBandEnergy > 0.70
        C: tailScore > 0.08 AND tailEnergyRatio > 0.20
        D: tailScore > 0.08 AND resonanceBandEnergy > 0.70 AND transientDensity < 0.20

    Offline only.  Never used at runtime.  Intended to guide whether a temporal EMA
    rescue predicate can safely override cleanForegroundSustain for VL001 / TS001c
    without causing TailSafe regressions on HH002a / TR001a guard sources.

    Returns a per-(source, variant, tau, threshold) DataFrame.
    """
    if tau_values is None:
        tau_values = [0.75, 1.5, 2.5]
    if threshold_values is None:
        threshold_values = [0.10, 0.15, 0.20, 0.25]
    if focus_sources is None:
        focus_sources = STAGE4B_FOCUS_SOURCES

    result_rows: list[dict] = []

    for _, row in source_df.iterrows():
        case_id = str(row.get("case_id", "unknown"))
        if case_id not in focus_sources:
            continue

        tfile = row.get("telemetry_file", None)
        current_modal = str(row.get("current_modal_mode", "Unknown"))
        desired = str(row.get("desired_mode_primary", "Unknown"))

        frames: pd.DataFrame | None = None
        if tfile and Path(str(tfile)).is_file():
            try:
                frames = pd.read_csv(str(tfile), comment="#")
            except Exception:
                frames = None

        for variant_id in ("A", "B", "C", "D"):
            for tau in tau_values:
                for threshold in threshold_values:
                    base: dict = {
                        "case_id": case_id,
                        "current_patch_g_modal": current_modal,
                        "desired_mode_primary": desired,
                        "frame_signal_variant": variant_id,
                        "tau_seconds": tau,
                        "threshold": threshold,
                        "sActiveTailFrac_mean": float("nan"),
                        "sActiveTailFrac_p50": float("nan"),
                        "sActiveTailFrac_p90": float("nan"),
                        "rescue_frame_frac": float("nan"),
                        "cleanForeground_frame_frac": float("nan"),
                        "overlap_rescue_cleanForeground_frac": float("nan"),
                        "predicted_modal_after_rescue": current_modal,
                        "guard_pass": False,
                        "notes": "no_telemetry" if frames is None else "",
                    }

                    if frames is None or "tail_score" not in frames.columns:
                        result_rows.append(base)
                        continue

                    def _c(name: str) -> np.ndarray:
                        if name in frames.columns:
                            return frames[name].fillna(0.0).values
                        return np.zeros(len(frames))

                    ts   = _c("tail_score")
                    te   = _c("tail_energy_ratio")
                    res  = _c("resonance_band_energy")
                    td   = _c("transient_density")
                    hiss = _c("hiss_level")
                    h_alt = _c("hiss_level_alt")
                    hfmid = _c("hf_air_to_hf_mid_energy_db")
                    n = len(ts)

                    if n < 2:
                        base["notes"] = "too_short"
                        result_rows.append(base)
                        continue

                    dt = 1.0 / 86.1
                    if "time_sec" in frames.columns:
                        t_vals = frames["time_sec"].values
                        diffs = np.diff(t_vals)
                        pos = diffs[diffs > 0]
                        if len(pos):
                            dt = float(np.median(pos))

                    alpha = 1.0 - np.exp(-dt / max(tau, 1e-6))

                    # Frame-signal variants.
                    if variant_id == "A":
                        signal = (ts > 0.08).astype(float)
                    elif variant_id == "B":
                        signal = ((ts > 0.08) & (res > 0.70)).astype(float)
                    elif variant_id == "C":
                        signal = ((ts > 0.08) & (te > 0.20)).astype(float)
                    else:  # D
                        signal = ((ts > 0.08) & (res > 0.70) & (td < 0.20)).astype(float)

                    s_ema = _run_ema(signal, alpha)

                    # cleanForegroundSustain approximation.
                    cfs = (
                        (hiss < 0.01) & (h_alt < 0.20)
                        & (te < 0.32) & (res > 0.75)
                        & (ts < 0.50) & (hfmid > -12.0)
                    )

                    rescue = s_ema > threshold
                    cfs_frac    = float(cfs.mean())
                    rescue_frac = float(rescue.mean())
                    overlap     = float((rescue & cfs).mean())

                    # Approximate frame-level TailSafe fraction after rescue.
                    # nat_ts_mask: frames that would naturally route TailSafe if cleanFG
                    # were not blocking.  Used to estimate non-cleanFG routing.
                    nat_ts = (ts > 0.12) & (res > 0.30) & (hiss < 0.10) & (td < 0.35)
                    rescued_frames  = rescue & cfs
                    natural_non_cfs = nat_ts & ~cfs
                    ts_frac = float((rescued_frames | natural_non_cfs).mean())
                    predicted_modal = "TailSafe" if ts_frac >= 0.50 else "Balanced"

                    # Sources unaffected by cleanFG rescue (non-Balanced routes).
                    if current_modal in ("HumSafe", "HissSafe", "TailSafe"):
                        predicted_modal = current_modal

                    # guard_pass logic.
                    if current_modal in ("HumSafe", "HissSafe"):
                        guard_pass = True
                    elif current_modal == "TailSafe":
                        guard_pass = True  # already correct; rescue adds no new risk
                    elif desired == "TailSafe":
                        guard_pass = predicted_modal == "TailSafe"
                    elif desired == "Balanced":
                        # Guard source: must NOT regress to TailSafe.
                        guard_pass = predicted_modal == "Balanced"
                    else:
                        guard_pass = True

                    # Notes.
                    if desired == "TailSafe" and current_modal == "Balanced":
                        note = "rescue_target"
                    elif desired == "Balanced" and current_modal == "Balanced":
                        note = "guard_balanced"
                    elif current_modal in ("HumSafe", "HissSafe"):
                        note = f"unaffected_{current_modal.lower()}"
                    elif current_modal == "TailSafe":
                        note = "already_tailsafe"
                    else:
                        note = ""

                    base.update({
                        "sActiveTailFrac_mean": round(float(s_ema.mean()), 5),
                        "sActiveTailFrac_p50":  round(float(np.percentile(s_ema, 50)), 5),
                        "sActiveTailFrac_p90":  round(float(np.percentile(s_ema, 90)), 5),
                        "rescue_frame_frac":    round(rescue_frac, 5),
                        "cleanForeground_frame_frac": round(cfs_frac, 5),
                        "overlap_rescue_cleanForeground_frac": round(overlap, 5),
                        "predicted_modal_after_rescue": predicted_modal,
                        "guard_pass": guard_pass,
                        "notes": note,
                    })
                    result_rows.append(base)

    if not result_rows:
        return pd.DataFrame()
    return pd.DataFrame(result_rows)


def simulate_stage4c_sp_td_rescue(
    source_df: pd.DataFrame,
    sp_thresholds: list[float] | None = None,
    td_thresholds: list[float] | None = None,
    focus_sources: list[str] | None = None,
) -> pd.DataFrame:
    """Offline sweep of (cleanFG AND sp > sp_t AND td < td_t) rescue predicate for Stage 4C.

    For each source × sp_threshold × td_threshold, computes per-frame coverage and uses
    the actual per-frame recommended_mode column (from telemetry) to estimate the real
    non-cleanFG TailSafe fraction rather than the nat_ts approximation.  This gives
    more accurate modal predictions than Stage 4B.

    Offline only.  Never used at runtime.
    """
    if sp_thresholds is None:
        sp_thresholds = [0.02, 0.05, 0.08, 0.10, 0.15]
    if td_thresholds is None:
        td_thresholds = [0.10, 0.12, 0.15, 0.20]
    if focus_sources is None:
        focus_sources = STAGE4B_FOCUS_SOURCES

    result_rows: list[dict] = []

    for _, row in source_df.iterrows():
        case_id = str(row.get("case_id", "unknown"))
        if case_id not in focus_sources:
            continue

        tfile = row.get("telemetry_file", None)
        current_modal = str(row.get("current_modal_mode", "Unknown"))
        desired = str(row.get("desired_mode_primary", "Unknown"))

        frames: pd.DataFrame | None = None
        if tfile and Path(str(tfile)).is_file():
            try:
                frames = pd.read_csv(str(tfile), comment="#")
            except Exception:
                frames = None

        for sp_t in sp_thresholds:
            for td_t in td_thresholds:
                base: dict = {
                    "case_id": case_id,
                    "current_patch_g_modal": current_modal,
                    "desired_mode_primary": desired,
                    "sp_threshold": sp_t,
                    "td_threshold": td_t,
                    "cfs_frac": float("nan"),
                    "rescue_frac": float("nan"),
                    "rescue_frac_of_cfs": float("nan"),
                    "nat_ts_frac_actual": float("nan"),
                    "predicted_ts_frac": float("nan"),
                    "predicted_modal_after_rescue": current_modal,
                    "guard_pass": False,
                    "notes": "no_telemetry" if frames is None else "",
                }

                if frames is None or "tail_score" not in frames.columns:
                    result_rows.append(base)
                    continue

                def _c(name: str) -> np.ndarray:
                    if name in frames.columns:
                        return frames[name].fillna(0.0).values
                    return np.zeros(len(frames))

                ts   = _c("tail_score")
                te   = _c("tail_energy_ratio")
                res  = _c("resonance_band_energy")
                td   = _c("transient_density")
                hiss = _c("hiss_level")
                h_alt = _c("hiss_level_alt")
                hfmid = _c("hf_air_to_hf_mid_energy_db")
                sp   = _c("structure_persistence")
                rec  = _c("recommended_mode")  # actual per-frame mode from telemetry
                n = len(ts)

                if n < 2:
                    base["notes"] = "too_short"
                    result_rows.append(base)
                    continue

                # cleanFG approximation.
                cfs = (
                    (hiss < 0.01) & (h_alt < 0.20)
                    & (te < 0.32) & (res > 0.75)
                    & (ts < 0.50) & (hfmid > -12.0)
                )
                cfs_frac = float(cfs.mean())

                # Rescue: cleanFG AND sp > sp_t AND td < td_t.
                rescue = cfs & (sp > sp_t) & (td < td_t)
                rescue_frac = float(rescue.mean())
                rescue_frac_of_cfs = rescue_frac / cfs_frac if cfs_frac > 0.0 else 0.0

                # Actual non-cleanFG TailSafe fraction (from real telemetry recommended_mode).
                nat_ts_frac = float(((rec == 4) & ~cfs).mean())

                predicted_ts_frac = rescue_frac + nat_ts_frac
                predicted_modal = "TailSafe" if predicted_ts_frac >= 0.50 else "Balanced"

                if current_modal in ("HumSafe", "HissSafe", "TailSafe"):
                    predicted_modal = current_modal

                # guard_pass logic.
                if current_modal in ("HumSafe", "HissSafe"):
                    guard_pass = True
                elif current_modal == "TailSafe":
                    guard_pass = True
                elif desired == "TailSafe":
                    guard_pass = predicted_modal == "TailSafe"
                elif desired == "Balanced":
                    guard_pass = predicted_modal == "Balanced"
                else:
                    guard_pass = True

                if desired == "TailSafe" and current_modal == "Balanced":
                    note = "rescue_target"
                elif desired == "Balanced" and current_modal == "Balanced":
                    note = "guard_balanced"
                elif current_modal in ("HumSafe", "HissSafe"):
                    note = f"unaffected_{current_modal.lower()}"
                elif current_modal == "TailSafe":
                    note = "already_tailsafe"
                else:
                    note = ""

                base.update({
                    "cfs_frac": round(cfs_frac, 5),
                    "rescue_frac": round(rescue_frac, 5),
                    "rescue_frac_of_cfs": round(rescue_frac_of_cfs, 4),
                    "nat_ts_frac_actual": round(nat_ts_frac, 5),
                    "predicted_ts_frac": round(predicted_ts_frac, 5),
                    "predicted_modal_after_rescue": predicted_modal,
                    "guard_pass": guard_pass,
                    "notes": note,
                })
                result_rows.append(base)

    if not result_rows:
        return pd.DataFrame()
    return pd.DataFrame(result_rows)


def simulate_stage4c_frame_target(
    source_df: pd.DataFrame,
    positive_sources: list[str],
    negative_sources: list[str],
) -> pd.DataFrame:
    """Build a frame-level feature table for cleanFG frames for shallow-tree fitting.

    Positive frames: cleanFG frames from positive_sources (rescue targets).
    Negative frames: cleanFG frames from negative_sources (guard sources).

    Returns a DataFrame with per-frame features and a binary 'target' column (1=positive).
    """
    frame_feat_cols = [
        "tail_score", "tail_energy_ratio", "resonance_band_energy",
        "transient_density", "structure_persistence", "zero_crossing_rate",
        "hiss_level", "hf_air_to_hf_mid_energy_db",
        "hf_mid_flatness", "hf_air_flatness",
    ]
    rows: list[dict] = []

    for _, row in source_df.iterrows():
        case_id = str(row.get("case_id", "unknown"))
        is_pos = case_id in positive_sources
        is_neg = case_id in negative_sources
        if not (is_pos or is_neg):
            continue

        tfile = row.get("telemetry_file", None)
        if not tfile or not Path(str(tfile)).is_file():
            continue

        try:
            frames = pd.read_csv(str(tfile), comment="#")
        except Exception:
            continue

        def _c(name: str) -> np.ndarray:
            if name in frames.columns:
                return frames[name].fillna(0.0).values
            return np.zeros(len(frames))

        ts   = _c("tail_score")
        te   = _c("tail_energy_ratio")
        res  = _c("resonance_band_energy")
        td   = _c("transient_density")
        hiss = _c("hiss_level")
        h_alt = _c("hiss_level_alt")
        hfmid = _c("hf_air_to_hf_mid_energy_db")
        n = len(ts)
        if n < 2:
            continue

        cfs = (
            (hiss < 0.01) & (h_alt < 0.20)
            & (te < 0.32) & (res > 0.75)
            & (ts < 0.50) & (hfmid > -12.0)
        )
        if cfs.sum() < 1:
            continue

        cfs_idx = np.where(cfs)[0]
        for idx in cfs_idx:
            frame_row: dict = {"case_id": case_id, "target": 1 if is_pos else 0}
            for col in frame_feat_cols:
                arr = _c(col)
                frame_row[col] = float(arr[idx]) if idx < len(arr) else 0.0
            rows.append(frame_row)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def simulate_stage4d_hiss_tail_ema(
    source_df: pd.DataFrame,
    hiss_thresh_values: list[float] | None = None,
    tail_thresh_values: list[float] | None = None,
    tau_values: list[float] | None = None,
    ema_thresh_values: list[float] | None = None,
    focus_sources: list[str] | None = None,
) -> pd.DataFrame:
    """Offline EMA simulation of sRecentHissActivity / sRecentTailActivity for Stage 4D.

    Tests whether a temporal EMA of hiss-activity (sRha) or tail-activity (sRta) can
    rescue TS001c cleanFG frames without regressing HH002a/b, HH001a/b, TR001a/b, or
    other guard sources.

    sRecentHissActivity (sRha): EMA of (hissLevel > hiss_thresh).
    sRecentTailActivity (sRta): EMA of (tailScore > tail_thresh).
    Rescue predicate: cleanFG AND EMA > ema_thresh.

    Offline only.  Never used at runtime.  Output CSV columns match Stage 4D spec:
    case_id, current_patch_i_modal, desired_mode_primary, candidate_rule_id,
    tau_seconds, thresholds, cleanFG_frac, rescue_frac, predicted_ts_frac,
    predicted_modal_after_rescue, guard_pass, notes.
    """
    if hiss_thresh_values is None:
        hiss_thresh_values = [0.015, 0.02, 0.03, 0.05]
    if tail_thresh_values is None:
        tail_thresh_values = [0.06, 0.08, 0.10, 0.12]
    if tau_values is None:
        tau_values = [0.75, 1.5, 2.5]
    if ema_thresh_values is None:
        ema_thresh_values = [0.10, 0.15, 0.20, 0.25]
    if focus_sources is None:
        focus_sources = STAGE4D_FOCUS_SOURCES

    result_rows: list[dict] = []

    for _, row in source_df.iterrows():
        case_id = str(row.get("case_id", "unknown"))
        if case_id not in focus_sources:
            continue

        tfile = row.get("telemetry_file", None)
        current_modal = str(row.get("current_modal_mode", "Unknown"))
        desired = str(row.get("desired_mode_primary", "Unknown"))

        frames: pd.DataFrame | None = None
        if tfile and Path(str(tfile)).is_file():
            try:
                frames = pd.read_csv(str(tfile), comment="#")
            except Exception:
                frames = None

        # Pre-compute per-source arrays (constant across all parameter combinations).
        cfs: np.ndarray | None = None
        hiss_arr: np.ndarray | None = None
        ts_arr: np.ndarray | None = None
        cfs_frac = 0.0
        nat_ts_frac = 0.0
        dt_src = 1.0 / 86.1

        if frames is not None and "tail_score" in frames.columns:
            def _c(name: str) -> np.ndarray:
                if name in frames.columns:
                    return frames[name].fillna(0.0).values
                return np.zeros(len(frames))

            ts_arr   = _c("tail_score")
            te       = _c("tail_energy_ratio")
            res      = _c("resonance_band_energy")
            hiss_arr = _c("hiss_level")
            h_alt    = _c("hiss_level_alt")
            hfmid    = _c("hf_air_to_hf_mid_energy_db")
            rec      = _c("recommended_mode")
            n = len(ts_arr)

            if n >= 2:
                if "time_sec" in frames.columns:
                    t_vals = frames["time_sec"].values
                    diffs = np.diff(t_vals)
                    pos = diffs[diffs > 0]
                    if len(pos):
                        dt_src = float(np.median(pos))

                cfs = (
                    (hiss_arr < 0.01) & (h_alt < 0.20)
                    & (te < 0.32) & (res > 0.75)
                    & (ts_arr < 0.50) & (hfmid > -12.0)
                )
                cfs_frac = float(cfs.mean())
                nat_ts_frac = float(((rec == 4) & ~cfs).mean())

        for ema_type, signal_thresholds in [
            ("sRha", hiss_thresh_values),
            ("sRta", tail_thresh_values),
        ]:
            for sig_thresh in signal_thresholds:
                for tau in tau_values:
                    alpha = 1.0 - np.exp(-dt_src / max(tau, 1e-6))

                    s_ema: np.ndarray | None = None
                    if cfs is not None:
                        if ema_type == "sRha":
                            signal = (hiss_arr > sig_thresh).astype(float)
                        else:
                            signal = (ts_arr > sig_thresh).astype(float)
                        s_ema = _run_ema(signal, alpha)

                    for ema_thresh in ema_thresh_values:
                        thresh_str = (
                            f"hiss_thresh={sig_thresh},ema_thresh={ema_thresh}"
                            if ema_type == "sRha"
                            else f"tail_thresh={sig_thresh},ema_thresh={ema_thresh}"
                        )
                        base: dict = {
                            "case_id": case_id,
                            "current_patch_i_modal": current_modal,
                            "desired_mode_primary": desired,
                            "candidate_rule_id": ema_type,
                            "tau_seconds": tau,
                            "thresholds": thresh_str,
                            "cleanFG_frac": float("nan"),
                            "rescue_frac": float("nan"),
                            "predicted_ts_frac": float("nan"),
                            "predicted_modal_after_rescue": current_modal,
                            "guard_pass": False,
                            "notes": "no_telemetry" if frames is None else "",
                        }

                        if cfs is None:
                            base["notes"] = "no_telemetry" if frames is None else "too_short"
                            result_rows.append(base)
                            continue

                        rescue = cfs & (s_ema > ema_thresh)
                        rescue_frac = float(rescue.mean())
                        predicted_ts_frac = rescue_frac + nat_ts_frac
                        predicted_modal = "TailSafe" if predicted_ts_frac >= 0.50 else "Balanced"

                        if current_modal in ("HumSafe", "HissSafe", "TailSafe"):
                            predicted_modal = current_modal

                        if current_modal in ("HumSafe", "HissSafe"):
                            guard_pass = True
                        elif current_modal == "TailSafe":
                            guard_pass = True
                        elif desired == "TailSafe":
                            guard_pass = predicted_modal == "TailSafe"
                        elif desired == "Balanced":
                            guard_pass = predicted_modal == "Balanced"
                        else:
                            guard_pass = True

                        if desired == "TailSafe" and current_modal == "Balanced":
                            note = "rescue_target"
                        elif desired == "Balanced" and current_modal == "Balanced":
                            note = "guard_balanced"
                        elif current_modal in ("HumSafe", "HissSafe"):
                            note = f"unaffected_{current_modal.lower()}"
                        elif current_modal == "TailSafe":
                            note = "already_tailsafe"
                        else:
                            note = ""

                        base.update({
                            "cleanFG_frac": round(cfs_frac, 5),
                            "rescue_frac": round(rescue_frac, 5),
                            "predicted_ts_frac": round(predicted_ts_frac, 5),
                            "predicted_modal_after_rescue": predicted_modal,
                            "guard_pass": guard_pass,
                            "notes": note,
                        })
                        result_rows.append(base)

    if not result_rows:
        return pd.DataFrame()
    return pd.DataFrame(result_rows)


def simulate_stage4d_frame_target(
    source_df: pd.DataFrame,
    positive_sources: list[str],
    negative_sources: list[str],
    hiss_thresh: float = 0.02,
    tau: float = 1.5,
) -> pd.DataFrame:
    """Build cleanFG frame-level feature table for Stage 4D shallow-tree fitting.

    Adds sRecentHissActivity EMA at canonical params (hiss_thresh, tau) as feature
    'srha_tau15_h02' on each cleanFG frame.  This is the primary discriminator
    hypothesis: TS001c cleanFG frames have elevated sRha (bridged from active-hiss
    frames); HH002a/b and HH001a/b guard frames have sRha~0 or minimal.

    Positive: cleanFG frames from positive_sources (TS001c rescue target).
    Negative: cleanFG frames from negative_sources (HH002a/b, HH001a/b, TR001a/b guards).
    """
    frame_feat_cols = [
        "tail_score", "tail_energy_ratio", "resonance_band_energy",
        "transient_density", "structure_persistence", "zero_crossing_rate",
        "hiss_level", "hf_air_to_hf_mid_energy_db",
        "hf_mid_flatness", "hf_air_flatness",
    ]
    rows: list[dict] = []

    for _, row in source_df.iterrows():
        case_id = str(row.get("case_id", "unknown"))
        is_pos = case_id in positive_sources
        is_neg = case_id in negative_sources
        if not (is_pos or is_neg):
            continue

        tfile = row.get("telemetry_file", None)
        if not tfile or not Path(str(tfile)).is_file():
            continue

        try:
            frames = pd.read_csv(str(tfile), comment="#")
        except Exception:
            continue

        def _c(name: str) -> np.ndarray:
            if name in frames.columns:
                return frames[name].fillna(0.0).values
            return np.zeros(len(frames))

        ts   = _c("tail_score")
        te   = _c("tail_energy_ratio")
        res  = _c("resonance_band_energy")
        hiss = _c("hiss_level")
        h_alt = _c("hiss_level_alt")
        hfmid = _c("hf_air_to_hf_mid_energy_db")
        n = len(ts)
        if n < 2:
            continue

        dt = 1.0 / 86.1
        if "time_sec" in frames.columns:
            t_vals = frames["time_sec"].values
            diffs = np.diff(t_vals)
            pos = diffs[diffs > 0]
            if len(pos):
                dt = float(np.median(pos))
        alpha = 1.0 - np.exp(-dt / max(tau, 1e-6))
        sig_rha = (hiss > hiss_thresh).astype(float)
        ema_rha = _run_ema(sig_rha, alpha)

        cfs = (
            (hiss < 0.01) & (h_alt < 0.20)
            & (te < 0.32) & (res > 0.75)
            & (ts < 0.50) & (hfmid > -12.0)
        )
        if cfs.sum() < 1:
            continue

        cfs_idx = np.where(cfs)[0]
        for idx in cfs_idx:
            frame_row: dict = {"case_id": case_id, "target": 1 if is_pos else 0}
            for col in frame_feat_cols:
                arr = _c(col)
                frame_row[col] = float(arr[idx]) if idx < len(arr) else 0.0
            frame_row["srha_tau15_h02"] = float(ema_rha[idx])
            rows.append(frame_row)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def leave_one_source_family_out(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_mode: str = "TailSafe",
) -> pd.DataFrame:
    """Binary one-vs-rest LOSO-F validation: hold out each source_family in turn.

    For each unique source_family, fits a TailSafe binary tree on all other families
    and evaluates predictions on the held-out family.  Offline only.

    Requires columns: source_family, tree_label, and all feature_cols.
    Returns a per-source prediction table.
    """
    families = df["source_family"].dropna().unique()
    results: list[dict] = []

    for fam in sorted(families):
        held = df[df["source_family"] == fam].dropna(subset=["tree_label"])
        train = df[df["source_family"] != fam].dropna(subset=feature_cols + ["tree_label"])

        if len(train) < 4 or train["tree_label"].nunique() < 2:
            for _, row in held.iterrows():
                results.append({
                    "held_out_family": fam,
                    "case_id": row["case_id"],
                    "tree_label": row["tree_label"],
                    "loso_prediction": "insufficient_train",
                    "correct": False,
                })
            continue

        binary_train = (train["tree_label"] == target_mode).astype(int)
        clf = DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=2,
            class_weight="balanced", random_state=0,
        )
        clf.fit(train[feature_cols].fillna(0.0), binary_train)

        for _, row in held.iterrows():
            x = row[feature_cols].fillna(0.0).values.reshape(1, -1)
            pred_binary = int(clf.predict(x)[0])
            pred_label = target_mode if pred_binary == 1 else f"not_{target_mode}"
            true_label = str(row["tree_label"])
            true_binary = 1 if true_label == target_mode else 0
            results.append({
                "held_out_family": fam,
                "case_id": str(row.get("case_id", "")),
                "tree_label": true_label,
                "loso_prediction": pred_label,
                "correct": pred_binary == true_binary,
            })

    if not results:
        return pd.DataFrame(columns=[
            "held_out_family", "case_id", "tree_label", "loso_prediction", "correct"
        ])
    return pd.DataFrame(results)


def rule_stability_score(
    df: pd.DataFrame,
    predicate_fn,
    target_mode: str,
    guard_sources: list[str],
) -> dict:
    """Evaluate a candidate rule predicate against TP, FP, and guard violations.

    predicate_fn: callable(row: pd.Series) -> bool — returns True when rule fires.
    target_mode: the mode the predicate is trying to rescue/select.
    guard_sources: list of case_ids that must NOT be changed by this rule.

    Returns: dict with keys tp, fp, guard_violations, stability_score,
             fired_sources, guard_fired.
    """
    tp, fp, guard_viol = 0, 0, 0
    fired_sources: list[str] = []
    guard_fired: list[str] = []

    for _, row in df.iterrows():
        try:
            fires = bool(predicate_fn(row))
        except Exception:
            fires = False
        if not fires:
            continue

        case_id = str(row.get("case_id", ""))
        label = str(row.get("tree_label", row.get("policy_target_mode", "")))
        fired_sources.append(case_id)

        if case_id in guard_sources:
            guard_viol += 1
            guard_fired.append(case_id)
        elif label == target_mode:
            tp += 1
        else:
            fp += 1

    denom = max(tp + fp + guard_viol, 1)
    return {
        "tp": tp,
        "fp": fp,
        "guard_violations": guard_viol,
        "stability_score": tp / denom,
        "fired_sources": fired_sources,
        "guard_fired": guard_fired,
    }


def compute_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with interaction feature columns appended."""
    df = df.copy()
    hum = df["telemetry_hum_ratio_mean"].fillna(0.0)
    zcr = df["telemetry_zero_crossing_rate_mean"].fillna(0.0)
    tail_e = df["telemetry_tail_energy_ratio_mean"].fillna(0.0)
    hiss = df["telemetry_hiss_level_mean"].fillna(0.0)
    hiss_alt = df["telemetry_hiss_level_alt_mean"].fillna(0.0)
    tail_s = df["telemetry_tail_score_mean"].fillna(0.0)
    sp = df["telemetry_structure_persistence_mean"].fillna(0.0)
    trans = df["telemetry_transient_density_mean"].fillna(0.0)
    res = df["telemetry_resonance_band_energy_mean"].fillna(0.0)
    hfmid_db = df["telemetry_hf_air_to_hf_mid_energy_db_mean"].fillna(-20.0)

    df["hum_x_resonance"]          = hum * res
    df["hum_x_zcr"]                = hum * zcr
    df["hum_x_tail_energy"]        = hum * tail_e
    df["hiss_x_hiss_alt"]          = hiss * hiss_alt
    df["tail_score_x_tail_energy"] = tail_s * tail_e
    df["struct_persist_x_low_zcr"] = sp * (1.0 - zcr)
    df["transient_x_tail_energy"]  = trans * tail_e
    # Normalize hfAirToHfMidEnergyDb from [-20, 5] dB to [0, 1] before product.
    hfmid_norm = (np.clip(hfmid_db.values, -20.0, 5.0) + 20.0) / 25.0
    df["resonance_x_hfmid_norm"]   = res * hfmid_norm
    return df


def run_binary_tree(
    df: pd.DataFrame,
    target_mode: str,
    feature_cols: list[str],
    max_depth: int = 4,
) -> tuple[str, pd.DataFrame]:
    """Fit a binary one-vs-rest tree for target_mode and return (tree_text, importances)."""
    df = df.dropna(subset=feature_cols + ["tree_label"])
    binary_label = (df["tree_label"] == target_mode).astype(int)
    if binary_label.sum() < 1 or (~binary_label.astype(bool)).sum() < 1:
        return f"Not enough samples to fit binary tree for {target_mode}.", pd.DataFrame()
    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=0,
    )
    clf.fit(df[feature_cols], binary_label)
    tree_text = export_text(clf, feature_names=feature_cols, decimals=3)
    importances = pd.DataFrame({
        "feature": feature_cols,
        "importance": clf.feature_importances_,
    }).sort_values("importance", ascending=False)
    return tree_text, importances


def modal_from_mean(value: float) -> str:
    try:
        return MODE_BY_CODE.get(int(round(float(value))), "Unknown")
    except Exception:
        return "Unknown"


def representative_priority(role: object) -> int:
    text = str(role)
    if "primary" in text:
        return 0
    if "secondary" in text:
        return 1
    if "guard" in text or "comparison" in text or "cross" in text:
        return 2
    if "alt" in text or "conservative" in text:
        return 3
    return 4


def format_table(df: pd.DataFrame, columns: list[str]) -> str:
    if df.empty:
        return "_None._\n"
    return df[columns].to_markdown(index=False, floatfmt=".3f") + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joined", required=True, type=Path,
                        help="Joined broad-sweep CSV.")
    parser.add_argument("--routing", required=True, type=Path,
                        help="Recommender routing summary CSV.")
    parser.add_argument("--output", required=True, type=Path,
                        help="Stage 1 markdown report path.")
    parser.add_argument("--max-depth", type=int, default=3,
                        help="Max depth for the Stage 1 review tree.")
    parser.add_argument("--min-samples-leaf", type=int, default=2,
                        help="Minimum samples per tree leaf.")
    # Stage 2 options
    parser.add_argument("--labels", type=Path, default=None,
                        help="Policy labels CSV.  When provided, enables Stage 2 analysis.")
    parser.add_argument("--stage2-output", type=Path, default=None,
                        help="Stage 2 markdown report path.  Required when --labels is given.")
    parser.add_argument("--stage3-output", type=Path, default=None,
                        help="Stage 3 markdown report path (Patch F residual analysis).")
    parser.add_argument("--guard-table", type=Path, default=None,
                        help="Guard-table CSV path for Stage 3 focused sources.")
    parser.add_argument("--patch-g-candidates", type=Path, default=None,
                        help="Patch G EMA simulation candidate CSV.  Requires --labels.")
    parser.add_argument("--patch-g-output", type=Path, default=None,
                        help="Patch G simulation markdown summary.  Requires --labels.")
    parser.add_argument("--stage4-output", type=Path, default=None,
                        help="Stage 4 LOSO-F validation markdown report.  Requires --labels.")
    parser.add_argument("--stage4b-guard-table", type=Path, default=None,
                        help="Stage 4B sActiveTailFrac guard table CSV.  Requires --labels.")
    parser.add_argument("--stage4b-output", type=Path, default=None,
                        help="Stage 4B EMA simulation markdown report.  Requires --labels.")
    parser.add_argument("--stage4c-guard-table", type=Path, default=None,
                        help="Stage 4C sp+td cleanFG rescue guard table CSV.  Requires --labels.")
    parser.add_argument("--stage4c-output", type=Path, default=None,
                        help="Stage 4C clean-harmonic vs bowed markdown report.  Requires --labels.")
    parser.add_argument("--stage4d-guard-table", type=Path, default=None,
                        help="Stage 4D sRecentHissActivity/TailActivity guard table CSV.  Requires --labels.")
    parser.add_argument("--stage4d-output", type=Path, default=None,
                        help="Stage 4D TS001c ambient-tail recovery markdown report.  Requires --labels.")
    args = parser.parse_args()

    joined = pd.read_csv(args.joined)
    routing = pd.read_csv(args.routing)

    df = joined.merge(
        routing[["candidate_id", "modal_rec_mode"]],
        on="candidate_id",
        how="left",
    )

    labels = df.apply(policy_target, axis=1, result_type="expand")
    df["policy_target_mode"] = labels[0]
    df["label_status"] = labels[1]
    df["current_modal_mode"] = df["modal_rec_mode"].fillna(
        df["telemetry_recommended_mode_mean"].map(modal_from_mean)
    )

    # Source-level mode recommendation should not let alt candidates overweight
    # repeated case IDs.  Keep the first row per case for tree extraction.
    df["representative_priority"] = df["source_role"].map(representative_priority)
    source_df = (
        df.sort_values(["case_id", "representative_priority", "candidate_id"])
        .drop_duplicates("case_id", keep="first")
    )
    fit_df = source_df[source_df["label_status"] == "included"].copy()
    fit_df = fit_df.dropna(subset=FEATURES + ["policy_target_mode"])

    tree_text = "Not enough labelled classes to fit a tree."
    importances = pd.DataFrame(columns=["feature", "importance"])
    if fit_df["policy_target_mode"].nunique() >= 2 and len(fit_df) >= 4:
        clf = DecisionTreeClassifier(
            max_depth=args.max_depth,
            min_samples_leaf=args.min_samples_leaf,
            class_weight="balanced",
            random_state=0,
        )
        clf.fit(fit_df[FEATURES], fit_df["policy_target_mode"])
        tree_text = export_text(clf, feature_names=FEATURES, decimals=3)
        importances = pd.DataFrame({
            "feature": FEATURES,
            "importance": clf.feature_importances_,
        }).sort_values("importance", ascending=False)

    mismatches = source_df[
        (source_df["label_status"] == "included")
        & (source_df["policy_target_mode"] != source_df["current_modal_mode"])
    ].copy()

    deferred = source_df[source_df["label_status"] != "included"].copy()

    feature_summary = (
        fit_df.groupby("policy_target_mode")[FEATURES]
        .median()
        .reset_index()
    )

    lines: list[str] = []
    lines.append("# Offline Rule Extraction — Product Broad Sweep Stage 1\n")
    lines.append("This report is for offline rule review only. It does not define a runtime ML model.\n")
    lines.append("## Dataset\n")
    lines.append(f"- Joined rows: {len(joined)}")
    lines.append(f"- Unique sources used for source-level extraction: {len(source_df)}")
    lines.append(f"- Included labelled sources: {len(fit_df)}")
    lines.append(f"- Deferred/ambiguous sources: {len(deferred)}\n")

    lines.append("## Policy Label Counts\n")
    lines.append(source_df["policy_target_mode"].value_counts().to_markdown())
    lines.append("\n")

    lines.append("## Current Mismatches Against Conservative Policy Labels\n")
    lines.append(format_table(mismatches, [
        "case_id", "source_role", "policy_target_mode", "current_modal_mode",
        "telemetry_hum_ratio_mean", "telemetry_hiss_level_mean",
        "telemetry_hiss_level_alt_mean", "telemetry_tail_energy_ratio_mean",
        "telemetry_resonance_band_energy_mean", "telemetry_zero_crossing_rate_mean",
    ]))

    lines.append("## Deferred Sources\n")
    lines.append(format_table(deferred, [
        "case_id", "source_role", "label_status", "current_modal_mode",
        "telemetry_hum_ratio_mean", "telemetry_tail_energy_ratio_mean",
        "telemetry_resonance_band_energy_mean",
    ]))

    lines.append("## Median Feature Profile By Policy Target\n")
    lines.append(feature_summary.to_markdown(index=False, floatfmt=".3f"))
    lines.append("\n")

    lines.append("## Shallow Review Tree\n")
    lines.append("```text")
    lines.append(tree_text.rstrip())
    lines.append("```\n")

    lines.append("## Feature Importance From Review Tree\n")
    lines.append(importances.to_markdown(index=False, floatfmt=".3f"))
    lines.append("\n")

    lines.append("## Interpretation Notes\n")
    lines.append("- Treat the tree as a rule-proposal generator, not a product classifier.")
    lines.append("- The current dataset is small and intentionally curated; do not claim generalization.")
    lines.append("- Convert any useful split into hand-reviewed `ModeRecommender` predicates only after frame-level telemetry checks.")
    lines.append("- Parameter suggestion extraction is deferred until each mode has meaningful parameter-axis variation across more sources.\n")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines))
    print(f"Wrote {args.output}")

    # --- Stage 2 analysis (only when --labels provided) ---
    if args.labels is None:
        return

    if args.stage2_output is None:
        raise ValueError("--stage2-output is required when --labels is given")

    labels_df = pd.read_csv(args.labels)

    # Merge policy labels into source_df.
    labels_merge_cols = ["case_id", "desired_mode_primary", "desired_mode_secondary",
                         "scope_status", "label_confidence"]
    if "source_family" in labels_df.columns:
        labels_merge_cols.append("source_family")
    s2 = source_df.merge(
        labels_df[labels_merge_cols],
        on="case_id",
        how="left",
    )

    # Effective tree label: included → desired_mode_primary;
    # scope_limited → desired_mode_secondary; deferred → excluded.
    def effective_label(row: pd.Series) -> str | None:
        status = str(row.get("scope_status", ""))
        if status == "included":
            return str(row["desired_mode_primary"])
        if status == "scope_limited":
            sec = str(row.get("desired_mode_secondary", ""))
            return sec if sec and sec != "nan" else None
        return None

    s2["tree_label"] = s2.apply(effective_label, axis=1)
    # Compute frame-level stats on full s2 so guard table covers all 19 focus sources,
    # including deferred ones that are excluded from s2_fit.
    s2 = compute_framelevel_stats(s2)
    s2_fit = s2[s2["tree_label"].notna()].copy()
    s2_fit = compute_interaction_features(s2_fit)
    fl_available = [c for c in FRAMELEVEL_STAT_COLS
                    if c in s2.columns and s2[c].notna().any()]

    base_feature_cols = [f for f in FEATURES if f in s2_fit.columns]
    all_feature_cols = base_feature_cols + INTERACTION_FEATURES + fl_available

    # Class imbalance table.
    label_counts = s2_fit["tree_label"].value_counts()

    # Multi-class tree with interaction features.
    mc_tree_text = "Not enough samples for multi-class tree."
    mc_importances = pd.DataFrame()
    if s2_fit["tree_label"].nunique() >= 2 and len(s2_fit) >= 4:
        clf_mc = DecisionTreeClassifier(
            max_depth=4,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=0,
        )
        s2_mc = s2_fit.dropna(subset=all_feature_cols)
        clf_mc.fit(s2_mc[all_feature_cols], s2_mc["tree_label"])
        mc_tree_text = export_text(clf_mc, feature_names=all_feature_cols, decimals=3)
        mc_importances = pd.DataFrame({
            "feature": all_feature_cols,
            "importance": clf_mc.feature_importances_,
        }).sort_values("importance", ascending=False)

    # Binary trees per mode.
    binary_features_by_mode = {
        "TailSafe":  [f for f in base_feature_cols
                      if f != "telemetry_hiss_level_alt_mean"] + [
                          "tail_score_x_tail_energy",
                          "struct_persist_x_low_zcr",
                          "transient_x_tail_energy",
                          "hum_x_tail_energy",
                          "resonance_x_hfmid_norm",
                      ] + fl_available,
        "HumSafe":   [f for f in base_feature_cols] + [
                          "hum_x_resonance",
                          "hum_x_zcr",
                          "hum_x_tail_energy",
                      ],
        "HissSafe":  ["telemetry_hiss_level_mean",
                      "telemetry_hiss_level_alt_mean",
                      "telemetry_hf_air_flatness_mean",
                      "telemetry_hf_air_to_hf_mid_energy_db_mean",
                      "hiss_x_hiss_alt",
                      "resonance_x_hfmid_norm"],
    }
    binary_results: dict[str, tuple[str, pd.DataFrame]] = {}
    for mode, feat_cols in binary_features_by_mode.items():
        available = [f for f in feat_cols if f in s2_fit.columns]
        binary_results[mode] = run_binary_tree(s2_fit, mode, available, max_depth=4)

    # Interaction feature descriptive table (medians by tree_label).
    interaction_summary = (
        s2_fit.groupby("tree_label")[INTERACTION_FEATURES]
        .median()
        .reset_index()
    )

    # Frame-level stats per source (Stage 2B).
    fl_cols_present = [c for c in fl_available if c in s2_fit.columns]
    fl_per_source = pd.DataFrame()
    fl_by_label = pd.DataFrame()
    if fl_cols_present:
        fl_per_source = (
            s2_fit[["case_id", "tree_label"] + fl_cols_present]
            .dropna(subset=fl_cols_present, how="all")
            .sort_values(["tree_label", "case_id"])
            .reset_index(drop=True)
        )
        fl_by_label = (
            s2_fit.groupby("tree_label")[fl_cols_present]
            .median()
            .reset_index()
        )

    # Build Stage 2 report.
    s2_lines: list[str] = []
    s2_lines.append("# Offline Rule Extraction — Stage 2\n")
    s2_lines.append("Stage 2 analysis.  Offline only.  No runtime model.\n")

    s2_lines.append("## Label Schema Summary\n")
    s2_lines.append(f"- Labels file: `{args.labels}`")
    s2_lines.append(f"- Total case rows: {len(labels_df)}")
    s2_lines.append(f"- Included sources: {(labels_df['scope_status'] == 'included').sum()}")
    s2_lines.append(f"- Scope-limited: {(labels_df['scope_status'] == 'scope_limited').sum()}")
    s2_lines.append(f"- Deferred: {(labels_df['scope_status'] == 'deferred').sum()}")
    s2_lines.append(f"- Fit set size (included + scope_limited with effective label): {len(s2_fit)}\n")

    s2_lines.append("## Class Distribution in Fit Set\n")
    s2_lines.append(label_counts.to_markdown())
    s2_lines.append("\n**Warning:** Class imbalance is high. "
                    "Do not claim generalization from tree output.\n")

    s2_lines.append("## Multi-class Tree With Interaction Features (depth 4)\n")
    s2_lines.append("```text")
    s2_lines.append(mc_tree_text.rstrip())
    s2_lines.append("```\n")

    if not mc_importances.empty:
        s2_lines.append("### Feature Importances (multi-class)\n")
        top = mc_importances[mc_importances["importance"] > 0.0]
        s2_lines.append(top.to_markdown(index=False, floatfmt=".3f"))
        s2_lines.append("\n")

    s2_lines.append("## Binary Trees Per Mode\n")
    for mode, (tree_text_b, imp_b) in binary_results.items():
        diagnostic = " [DIAGNOSTIC ONLY — hissLevelAlt not runtime]" if mode == "HissSafe" else ""
        s2_lines.append(f"### {mode} vs Rest{diagnostic}\n")
        s2_lines.append("```text")
        s2_lines.append(tree_text_b.rstrip())
        s2_lines.append("```\n")
        if not imp_b.empty:
            top_b = imp_b[imp_b["importance"] > 0.0]
            if not top_b.empty:
                s2_lines.append(top_b.to_markdown(index=False, floatfmt=".3f"))
                s2_lines.append("\n")

    s2_lines.append("## Interaction Feature Median By Label\n")
    s2_lines.append(interaction_summary.to_markdown(index=False, floatfmt=".3f"))
    s2_lines.append("\n")

    if not fl_per_source.empty:
        s2_lines.append("## Frame-Level Discriminator Statistics (Stage 2B)\n")
        s2_lines.append(
            "Computed from per-source telemetry CSVs.  "
            "Offline analysis only — not runtime input.\n"
        )
        s2_lines.append("### Per-Source Stats\n")
        s2_lines.append(fl_per_source.to_markdown(index=False, floatfmt=".3f"))
        s2_lines.append("\n")
        s2_lines.append("### Median By Label\n")
        s2_lines.append(fl_by_label.to_markdown(index=False, floatfmt=".3f"))
        s2_lines.append("\n")
        s2_lines.append(
            "**Key discriminator:** `tailScore_gt15_frac` separates decay/tail TailSafe sources "
            "(≥ 0.42) from phrase/transient Balanced sources (≤ 0.28) and HC001/MX001 (≤ 0.11).\n"
        )
        s2_lines.append(
            "**`droneScoreGuard_mean`** simulates proposed Rule B1: near 0.0 for phrase material "
            "(tailScore > 0.08 most frames), near 1.0 for true drone (tailScore ≈ 0).\n"
        )

    s2_lines.append("## Interaction Feature Definitions\n")
    for name, desc in INTERACTION_FEATURE_DEFS:
        s2_lines.append(f"- `{name}`: {desc}")
    s2_lines.append("\n")

    s2_lines.append("## Symbolic Regression Readiness\n")
    s2_lines.append("| Target | Status | Reason |")
    s2_lines.append("|---|---|---|")
    s2_lines.append("| wetMix (HumSafe) | Partial | Collision formula exists. Narrow sweep. |")
    s2_lines.append("| wetMix (HissSafe) | Deferred | Single positive control (HS001). |")
    s2_lines.append("| wetMix (TailSafe) | Deferred | Not swept per-source in Stage 1. |")
    s2_lines.append("| wetMix (Balanced) | Deferred | No regression direction defined. |")
    s2_lines.append("| releaseMs | Deferred | Stage 1 used hold for most candidates. |")
    s2_lines.append("| thresholdDb | Deferred | Single value used; no cross-source regression. |")
    s2_lines.append("| highBandGainDb | Deferred | Single value used; insufficient variation. |")
    s2_lines.append("\nParameter-axis sweep required before formula fitting is meaningful.\n")

    s2_lines.append("## Interpretation Notes\n")
    s2_lines.append("- Treat all tree output as rule proposals only.")
    s2_lines.append("- hissLevelAlt splits are diagnostic — do not implement in ModeRecommender.")
    s2_lines.append("- Class imbalance means minority-class (HumSafe/HissSafe) rules are unreliable.")
    s2_lines.append("- Only stable splits surviving leave-one-out should proceed to Patch proposals.")
    s2_lines.append("- See `reports/mode_recommender_rule_extraction_stage2.md` for full analysis.\n")

    args.stage2_output.parent.mkdir(parents=True, exist_ok=True)
    args.stage2_output.write_text("\n".join(s2_lines))
    print(f"Wrote {args.stage2_output}")

    # --- Stage 3: Patch F residual discriminator analysis ---
    if args.stage3_output is None and args.guard_table is None:
        return

    # Pull notes from labels_df for the guard table.
    notes_col = (
        labels_df[["case_id", "notes"]].set_index("case_id")["notes"]
        if "notes" in labels_df.columns else pd.Series(dtype=str)
    )

    # Build the focused guard table from the full s2 (includes deferred sources).
    s3_rows: list[dict] = []
    stage3_fl_cols = [
        "phraseActivityRatio",
        "interNoteResonanceIndex",
        "interNoteResonanceFrac",
        "droneContinuityIndex",
        "cleanForegroundSuppressionRisk",
        "bodySustainTailRescueFrac",
    ]

    for case_id in STAGE3_FOCUS_SOURCES:
        match = s2[s2["case_id"] == case_id]
        if match.empty:
            # Source not present in joined CSV — stub row.
            row_out: dict = {
                "case_id": case_id,
                "desired_mode": "unknown",
                "current_modal_recommendation": "unknown",
            }
            for col in stage3_fl_cols:
                row_out[col] = float("nan")
            row_out["guard_role"] = "missing"
            row_out["notes"] = str(notes_col.get(case_id, ""))
            s3_rows.append(row_out)
            continue

        r = match.iloc[0]
        desired = str(r.get("desired_mode_primary", ""))
        current = str(r.get("current_modal_mode", ""))
        scope = str(r.get("scope_status", ""))

        # Determine guard role.
        if scope == "deferred":
            guard_role = "deferred"
        elif current == desired:
            guard_role = "correct"
        elif current == "TailSafe" and desired != "TailSafe":
            guard_role = "phrase_over_selection"
        elif desired == "TailSafe" and current != "TailSafe":
            guard_role = "tail_under_selection"
        elif current == "HumSafe" and desired != "HumSafe":
            guard_role = "hum_over_selection"
        else:
            guard_role = "mismatch"

        row_out = {
            "case_id": case_id,
            "desired_mode": desired,
            "current_modal_recommendation": current,
        }
        for col in stage3_fl_cols:
            row_out[col] = r.get(col, float("nan"))
        row_out["guard_role"] = guard_role
        row_out["notes"] = str(notes_col.get(case_id, ""))
        s3_rows.append(row_out)

    guard_df = pd.DataFrame(s3_rows)

    # Write guard table CSV.
    if args.guard_table is not None:
        args.guard_table.parent.mkdir(parents=True, exist_ok=True)
        guard_df.to_csv(args.guard_table, index=False)
        print(f"Wrote {args.guard_table}")

    # Build Stage 3 markdown report.
    if args.stage3_output is not None:
        s3_lines: list[str] = []
        s3_lines.append("# Stage 3 — Patch F Residual Discriminator Analysis\n")
        s3_lines.append(
            "Offline analysis of frame-level discriminators for unresolved Patch F routing residuals.  "
            "No runtime model.  All metrics are computed from per-source telemetry CSVs.\n"
        )

        s3_lines.append("## Scope\n")
        s3_lines.append(f"Focused set: {len(STAGE3_FOCUS_SOURCES)} sources.\n")
        role_counts = guard_df["guard_role"].value_counts()
        s3_lines.append(role_counts.to_markdown())
        s3_lines.append("\n")

        s3_lines.append("## Guard-Role Definitions\n")
        s3_lines.append("| Role | Meaning |")
        s3_lines.append("|---|---|")
        s3_lines.append("| `correct` | Current routing matches desired mode. |")
        s3_lines.append("| `phrase_over_selection` | Routes TailSafe; desired Balanced (inter-note resonance false positive). |")
        s3_lines.append("| `tail_under_selection` | Routes Balanced; desired TailSafe (guard fires too broadly). |")
        s3_lines.append("| `hum_over_selection` | Routes HumSafe; desired Balanced (LF body mimics hum). |")
        s3_lines.append("| `deferred` | Policy not resolved; no runtime fix target. |")
        s3_lines.append("| `mismatch` | Other routing discrepancy. |\n")

        s3_lines.append("## Discriminator Metric Definitions\n")
        s3_lines.append("| Metric | Definition |")
        s3_lines.append("|---|---|")
        s3_lines.append("| `phraseActivityRatio` | transientDensity_p90 / max(transientDensity_mean, 0.01).  High for phrase sources with burst transient activity; near 1.0 for continuous texture. |")
        s3_lines.append("| `interNoteResonanceIndex` | Mean tailEnergyRatio on frames where tailE>0.45, tailScore<0.14, transientDensity>0.05, resonanceBandEnergy∈[0.45,0.85].  Captures high-energy inter-note sustain that is not true decay. |")
        s3_lines.append("| `interNoteResonanceFrac` | Fraction of frames matching the interNoteResonance predicate.  >0.10 indicates phrase-like resonance dominates. |")
        s3_lines.append("| `droneContinuityIndex` | Fraction of frames where tailE>0.50, tailScore<0.12, transientDensity<0.06, resonanceBandEnergy<0.60.  High for true continuous drone/pad sources. |")
        s3_lines.append("| `cleanForegroundSuppressionRisk` | Fraction of frames where the cleanForegroundSustain guard predicate fires (hissLevel<0.01, hissLevelAlt<0.20, tailE<0.32, resonance>0.75, tailScore<0.50, hfAirToHfMidDb>-12).  High values indicate a source is at risk of incorrect Balanced routing via this guard. |")
        s3_lines.append("| `bodySustainTailRescueFrac` | Fraction of frames matching the Patch F T2b bodySustainTailRescue predicate (tailScore>0.28, tailE>0.28, humRatio∈[0.35,0.75], resonance>0.40, ZCR>0.12, transientDensity>0.12, hissLevel<0.02).  Non-zero confirms the patch fires for this source. |\n")

        s3_lines.append("## Full Guard Table\n")
        display_cols = [
            "case_id", "desired_mode", "current_modal_recommendation",
        ] + stage3_fl_cols + ["guard_role", "notes"]
        s3_lines.append(guard_df[display_cols].to_markdown(index=False, floatfmt=".3f"))
        s3_lines.append("\n")

        # Focused sub-tables by guard_role.
        for role in ["phrase_over_selection", "tail_under_selection", "hum_over_selection"]:
            sub = guard_df[guard_df["guard_role"] == role]
            if sub.empty:
                continue
            label_map = {
                "phrase_over_selection": "Phrase Over-Selection (routes TailSafe, desired Balanced)",
                "tail_under_selection": "Tail Under-Selection (routes Balanced, desired TailSafe)",
                "hum_over_selection": "Hum Over-Selection (routes HumSafe, desired Balanced)",
            }
            s3_lines.append(f"### {label_map[role]}\n")
            s3_lines.append(sub[display_cols].to_markdown(index=False, floatfmt=".3f"))
            s3_lines.append("\n")

        s3_lines.append("## Interpretation\n")
        s3_lines.append(
            "### Phrase over-selection (TR003a, TR003b, MX001)\n"
            "`interNoteResonanceFrac` is the primary discriminator for phrase sources that "
            "accumulate high mean tailEnergyRatio from inter-note sustain.  "
            "A candidate runtime guard using `interNoteResonanceFrac > threshold` as a "
            "Balanced override must be validated offline with leave-one-out before Patch G proposal.  "
            "Do not add to ModeRecommender without Codex verification.\n"
        )
        s3_lines.append(
            "### Tail under-selection (TS001c, VL001)\n"
            "`cleanForegroundSuppressionRisk` identifies which frames of TS001c/VL001 cause the "
            "cleanForegroundSustain guard to fire, routing them to Balanced.  "
            "`droneContinuityIndex` provides complementary evidence that these sources have genuine "
            "continuous tail structure.  Any guard-narrowing predicate must leave TR001a/HH002a safe.\n"
        )
        s3_lines.append(
            "### Hum over-selection (BS001, RM001)\n"
            "Mean humRatio elevation from musical LF body drives HumSafe routing.  "
            "These sources are deferred and require the `mainsLineConcentration` feature (DSP change).  "
            "No runtime fix is proposed in Stage 3.\n"
        )
        s3_lines.append(
            "\n**Next step:** Rank candidate predicates by `interNoteResonanceFrac` threshold sweep "
            "across the 19-source guard table.  Bring table to Codex for leave-one-out simulation "
            "before drafting Patch G.\n"
        )

        s3_lines.append("## Source Expansion Note\n")
        s3_lines.append(
            "This analysis covers the current 35-source Stage 1 dataset.  "
            "See `docs/archive/ML_SECOND_APPLICATION_PLAN_AFTER_PATCH_E1.md` (archived 2026-05-20) for the plan to expand "
            "to 60+ sources before finalizing Rule C candidates.\n"
        )

        args.stage3_output.parent.mkdir(parents=True, exist_ok=True)
        args.stage3_output.write_text("\n".join(s3_lines))
        print(f"Wrote {args.stage3_output}")

    # --- Patch G EMA simulation (only when --patch-g-candidates, --patch-g-output,
    #     or --stage4-output given) ---
    if (args.patch_g_candidates is None and args.patch_g_output is None
            and args.stage4_output is None
            and args.stage4b_guard_table is None and args.stage4b_output is None
            and args.stage4c_guard_table is None and args.stage4c_output is None
            and args.stage4d_guard_table is None and args.stage4d_output is None):
        return

    # Build s2 with desired_mode_primary for guard_pass logic.
    # s2 already has current_modal_mode and desired_mode_primary from labels merge.
    pg_df = simulate_patch_g_runtime_ema(
        source_df=s2,
        thresh_inter_values=[0.20, 0.25, 0.30, 0.35],
        thresh_drone_values=[0.05, 0.10, 0.15, 0.20],
        smoothing_seconds=[1.0, 1.5, 2.0],
        focus_sources=STAGE3_FOCUS_SOURCES,
    )

    if args.patch_g_candidates is not None and not pg_df.empty:
        args.patch_g_candidates.parent.mkdir(parents=True, exist_ok=True)
        pg_df.to_csv(args.patch_g_candidates, index=False)
        print(f"Wrote {args.patch_g_candidates}")

    if args.patch_g_output is not None and not pg_df.empty:
        # Summarise simulation: for each source at the recommended operating point.
        REC_TAU = 1.5
        REC_INTER = 0.25
        REC_DRONE = 0.10

        pg_rec = pg_df[
            (pg_df["smoothing_seconds"] == REC_TAU)
            & (pg_df["threshold_inter"] == REC_INTER)
            & (pg_df["threshold_drone"] == REC_DRONE)
        ].copy()

        pg_lines: list[str] = []
        pg_lines.append("# Patch G EMA Simulation — Recommended Operating Point\n")
        pg_lines.append(
            f"Offline simulation of Patch G EMA guard at recommended operating point: "
            f"tau={REC_TAU}s, thresh_inter={REC_INTER}, thresh_drone={REC_DRONE}.  "
            "No runtime model.  Offline only.\n"
        )

        pg_lines.append("## EMA Features\n")
        pg_lines.append("| Feature | Update rule (C++ sketch) | Purpose |")
        pg_lines.append("|---|---|---|")
        pg_lines.append("| `sInterNoteResonance` | `sINR += alpha * (interNoteFrame - sINR)` | EMA of inter-note resonance indicator |")
        pg_lines.append("| `sDroneContinuity` | `sDC += alpha * (droneContinuityFrame - sDC)` | EMA of continuous-drone indicator |")
        pg_lines.append(f"\nalpha at {REC_TAU}s, 86 Hz frame rate: `1 - exp(-dt / {REC_TAU})` ≈ 0.0077\n")

        pg_lines.append("## Guard Predicate\n")
        pg_lines.append("```cpp")
        pg_lines.append("// Patch G candidate (offline-validated only — not yet in ModeRecommender)")
        pg_lines.append("const bool phraseOverSelectionRisk =")
        pg_lines.append(f"    sInterNoteResonance > {REC_INTER}f")
        pg_lines.append(f"    && sDroneContinuity < {REC_DRONE}f;")
        pg_lines.append("// If firing while recommending TailSafe -> fall back to Balanced")
        pg_lines.append("```\n")

        pg_lines.append("## Results At Recommended Operating Point\n")
        display_pg_cols = [
            "case_id", "desired_mode", "current_modal", "patch_g_modal",
            "changed", "guard_pass",
            "sInterNoteResonance_mean", "sDroneContinuity_mean",
        ]
        available_pg_cols = [c for c in display_pg_cols if c in pg_rec.columns]
        pg_lines.append(pg_rec[available_pg_cols].to_markdown(index=False, floatfmt=".4f"))
        pg_lines.append("\n")

        total = len(pg_rec)
        passes = pg_rec["guard_pass"].sum() if "guard_pass" in pg_rec.columns else 0
        changed = pg_rec["changed"].sum() if "changed" in pg_rec.columns else 0
        pg_lines.append(f"**Pass rate:** {passes}/{total}  |  **Changed:** {changed}\n")

        pg_lines.append("## Grid Summary (pass rate by thresh_inter × thresh_drone at tau=1.5s)\n")
        pg_15 = pg_df[pg_df["smoothing_seconds"] == 1.5]
        if not pg_15.empty and "guard_pass" in pg_15.columns:
            pivot = pg_15.groupby(["threshold_inter", "threshold_drone"])["guard_pass"].mean().unstack("threshold_drone")
            pg_lines.append(pivot.to_markdown(floatfmt=".2f"))
            pg_lines.append("\n")

        pg_lines.append("## Interpretation\n")
        pg_lines.append(
            "- At thresh_inter=0.25, thresh_drone=0.10, tau=1.5s: **TR003b, MX001, and HM001** "
            "move from TailSafe to Balanced.  TS003 is protected by sDroneContinuity "
            "(mean≈0.31 > thresh_drone=0.10).  TR003a remains TailSafe "
            "(sINR_mean≈0.18, below all thresh_inter values).\n"
        )
        pg_lines.append(
            "- Non-phrase TailSafe sources (FB001a/b, SP001, TS001a, TS002a) have "
            "sInterNoteResonance_mean=0.000 — the predicate never fires for these sources.\n"
        )
        pg_lines.append(
            "- All Balanced guard sources (HH002a/b, TR001a/b) have sInterNoteResonance_mean≤0.034 "
            "— the predicate never fires (they are not TailSafe to begin with, so the guard is moot).\n"
        )
        pg_lines.append(
            "- HM002 (HumSafe): sInterNoteResonance_mean=0.000.  Guard never fires.\n"
        )
        pg_lines.append(
            "- **TR003a status:** borderline.  sINR_mean≈0.18 at tau=1.5s falls below thresh_inter=0.20. "
            "TR003a remains TailSafe under all tested thresholds.  "
            "Narrowing the inter-note predicate boundaries or using tau=1.0s does not safely recover TR003a "
            "without risking other sources.  TR003a is deferred to Stage 4 / source expansion.\n"
        )
        pg_lines.append("## HM001 Impact Analysis\n")
        pg_lines.append(
            "HM001 (`guitar_sustain_with_hum`) is a **deferred/listening-review source**.  "
            "Its policy is `desired_mode=Balanced`, `scope_status=deferred`, "
            "with notes: *'Current TailSafe routing not harmful.'*\n"
        )
        pg_lines.append(
            "At the recommended operating point, HM001 moves from TailSafe → Balanced "
            "(sInterNoteResonance_mean≈0.355, sDroneContinuity_mean=0.000).  "
            "The guard fires because HM001's hum-under-sustain body creates a "
            "phrase-like inter-note resonance signature: sustained tailE is high after each "
            "guitar note, tailScore is low (no strong spectral decay tail), and transientDensity "
            "is above zero from note attacks.\n"
        )
        pg_lines.append("**Product ambiguity:**\n")
        pg_lines.append(
            "- Balanced may be acceptable: HM001 has underlying hum noise, and Balanced "
            "provides moderate suppression without over-preserving the hum sustain bloom.\n"
        )
        pg_lines.append(
            "- TailSafe may be safer: if the guitar sustain body above the hum is "
            "the priority expression to preserve, TailSafe provides stronger protection.\n"
        )
        pg_lines.append(
            "**Resolution:** HM001 routing change requires user listening review before "
            "Patch G can be accepted.  This is not counted as an acceptance failure in the "
            "pass rate (desired=Balanced, guard_pass=True), but the movement must be "
            "explicitly accepted before C++ implementation.\n"
        )
        pg_lines.append("## Implementation Decision Gate\n")
        pg_lines.append(
            "Patch G may proceed to C++ implementation only if all three conditions are accepted:\n"
        )
        pg_lines.append(
            "- **A.** TR003b: TailSafe → Balanced is correct and desired.\n"
        )
        pg_lines.append(
            "- **B.** MX001: TailSafe → Balanced is correct and desired.\n"
        )
        pg_lines.append(
            "- **C.** HM001: TailSafe → Balanced is acceptable as a deferred/listening-review "
            "outcome.  If HM001 must remain TailSafe, Patch G needs an additional structural "
            "guard before C++ implementation.\n"
        )
        pg_lines.append("## Do Not Implement If\n")
        pg_lines.append(
            "- HM001 must remain TailSafe — the current predicate fires for HM001 (sINR≈0.355) "
            "and cannot be blocked without a new guard that risks other sources.\n"
        )
        pg_lines.append(
            "- TR003a is required to move to Balanced in the same patch — "
            "sINR_mean=0.181 is below all tested thresh_inter values; TR003a is deferred.\n"
        )
        pg_lines.append(
            "- Patch G is expected to solve TS001c or VL001 tail under-selection — "
            "these are a separate cleanForegroundSustain narrowing problem (Stage 4).\n"
        )
        pg_lines.append(
            "**Status:** Pending user acceptance of HM001 routing change.  "
            "If accepted, ready for Codex C++ implementation.\n"
        )

        args.patch_g_output.parent.mkdir(parents=True, exist_ok=True)
        args.patch_g_output.write_text("\n".join(pg_lines))
        print(f"Wrote {args.patch_g_output}")

    # --- Stage 4 LOSO-F validation (when --stage4-output provided) ---
    if args.stage4_output is None:
        return

    # Features available for TailSafe LOSO-F (mirrors binary_features_by_mode["TailSafe"]).
    loso_feat_cols = [f for f in (
        [f for f in base_feature_cols if f != "telemetry_hiss_level_alt_mean"]
        + ["tail_score_x_tail_energy", "struct_persist_x_low_zcr",
           "transient_x_tail_energy", "hum_x_tail_energy"]
        + fl_available
    ) if f in s2_fit.columns]

    loso_results = pd.DataFrame()
    if "source_family" in s2_fit.columns and loso_feat_cols:
        loso_results = leave_one_source_family_out(s2_fit, loso_feat_cols, target_mode="TailSafe")

    # Candidate rescue predicates evaluated on full s2 (includes guard sources).
    TAILSAFE_GUARD_SOURCES = [
        "HH002a_guitar_harmonics_reference_part01",
        "HH002b_guitar_harmonics_reference_part02",
        "TR001a_guitar_bending_clean",
        "TR001b_guitar_bending_noise",
        "HM002_50hz_transformer_44k",
    ]

    def vl001_rescue(row: pd.Series) -> bool:
        """highResonanceSustainedRescue: override cleanForegroundSustain for bowed sustain."""
        return (
            float(row.get("telemetry_resonance_band_energy_mean", 0.0)) > 0.90
            and float(row.get("telemetry_transient_density_mean", 1.0)) < 0.10
            and float(row.get("telemetry_hiss_level_mean", 1.0)) < 0.005
            and float(row.get("telemetry_zero_crossing_rate_mean", 1.0)) < 0.08
        )

    def ts001c_rescue(row: pd.Series) -> bool:
        """ambientTailWithNoiseRescue: ambient tail with moderate hiss characterization."""
        return (
            float(row.get("telemetry_hiss_level_mean", 0.0)) > 0.02
            and float(row.get("telemetry_hiss_level_mean", 0.0)) < 0.15
            and float(row.get("telemetry_resonance_band_energy_mean", 0.0)) > 0.80
            and float(row.get("telemetry_zero_crossing_rate_mean", 1.0)) < 0.15
            and float(row.get("telemetry_tail_score_mean", 0.0)) > 0.10
        )

    eval_s2 = s2.copy()
    vl001_score = rule_stability_score(eval_s2, vl001_rescue, "TailSafe", TAILSAFE_GUARD_SOURCES)
    ts001c_score = rule_stability_score(eval_s2, ts001c_rescue, "TailSafe", TAILSAFE_GUARD_SOURCES)

    s4_lines: list[str] = []
    s4_lines.append("# Stage 4 LOSO-F Validation — TailSafe Recovery Candidates\n")
    s4_lines.append("Offline only.  No runtime changes.  "
                    "See `docs/STAGE4_RULE_EXTRACTION_AND_CONTROL_VECTOR_PLAN.md`.\n")

    s4_lines.append("## Leave-One-Source-Family-Out (LOSO-F) TailSafe Binary Tree\n")
    if not loso_results.empty:
        s4_lines.append(loso_results.to_markdown(index=False))
        s4_lines.append("\n")
        correct_rate = float(loso_results["correct"].mean())
        n_correct = int(loso_results["correct"].sum())
        n_total = len(loso_results)
        s4_lines.append(f"**LOSO-F correct rate:** {correct_rate:.2%} ({n_correct}/{n_total})\n")
    elif "source_family" not in s2_fit.columns:
        s4_lines.append("_source_family column not available — re-run with --labels CSV "
                        "that includes source_family._\n")
    else:
        s4_lines.append("_No LOSO-F results — feature columns or source_family coverage insufficient._\n")

    s4_lines.append("## Candidate Predicate Stability Scores\n")
    s4_lines.append("| Predicate | TP | FP | Guard violations | Stability | Fires for |")
    s4_lines.append("|---|---:|---:|---:|---:|---|")
    for name, score in [
        ("VL001 rescue (res>0.90, transD<0.10, hiss<0.005, ZCR<0.08)", vl001_score),
        ("TS001c rescue (0.02<hiss<0.15, res>0.80, ZCR<0.15, ts>0.10)", ts001c_score),
    ]:
        fired = ", ".join(score["fired_sources"]) if score["fired_sources"] else "_none_"
        s4_lines.append(
            f"| {name} | {score['tp']} | {score['fp']} | "
            f"{score['guard_violations']} | {score['stability_score']:.2f} | {fired} |"
        )
    s4_lines.append("\n")

    s4_lines.append("## VL001 Rescue Predicate (Patch H Candidate)\n")
    s4_lines.append("```cpp")
    s4_lines.append("// highResonanceSustainedRescue — override cleanForegroundSustain for bowed sustain")
    s4_lines.append("// Safety: HH002a excluded by transD=0.164 > 0.10; all other guards pass.")
    s4_lines.append("const bool highResonanceSustainedRescue =")
    s4_lines.append("    f.resonanceBandEnergy > 0.90f")
    s4_lines.append("    && f.transientDensity < 0.10f")
    s4_lines.append("    && f.hissLevel < 0.005f")
    s4_lines.append("    && f.zeroCrossingRate < 0.08f;")
    s4_lines.append("// Insert in TailSafe path: when this fires, ignore cleanForegroundSustain block.")
    s4_lines.append("```\n")

    s4_lines.append("**Guard violations from stability score:** "
                    + (", ".join(vl001_score["guard_fired"]) if vl001_score["guard_fired"] else "_none_")
                    + "\n")

    s4_lines.append("## TS001c Rescue Predicate (Deferred)\n")
    s4_lines.append("```cpp")
    s4_lines.append("// ambientTailWithNoiseRescue — NOT a viable direct cleanForegroundSustain override.")
    s4_lines.append("// This predicate fires on TS001c's active frames (hissLevel > 0.02),")
    s4_lines.append("// not on the quiet frames where cleanForegroundSustain blocks TailSafe (hissLevel < 0.01).")
    s4_lines.append("// A temporal EMA (sActiveTailFrac) is required to carry signal across quiet periods.")
    s4_lines.append("// Deferred until sActiveTailFrac EMA simulation is validated offline.")
    s4_lines.append("```\n")

    s4_lines.append("## BS001 / RM001 Status\n")
    s4_lines.append("Deferred.  HumSafe over-selection requires `mainsLineConcentration` "
                    "DSP feature (Class D — FeatureExtractor change).  "
                    "No Stage 4 predicate candidate.\n")

    s4_lines.append("## New Frame-Level Stats Available (Stage 4)\n")
    s4_lines.append("Two new columns are now computed in `compute_framelevel_stats()` "
                    "and appear in `source_family`-level analysis:\n")
    s4_lines.append("- `highResLowTransFrac`: fraction of frames where res > 0.85 AND transD < 0.10 "
                    "(VL001 rescue signal)\n")
    s4_lines.append("- `moderateHissHighResFrac`: fraction of frames where 0.02 < hiss < 0.15 "
                    "AND res > 0.80 (TS001c characterization)\n")

    args.stage4_output.parent.mkdir(parents=True, exist_ok=True)
    args.stage4_output.write_text("\n".join(s4_lines))
    print(f"Wrote {args.stage4_output}")

    # --- Stage 4B: sActiveTailFrac EMA simulation ---
    if args.stage4b_guard_table is None and args.stage4b_output is None:
        return

    s4b_df = simulate_active_tail_frac_ema(s2, focus_sources=STAGE4B_FOCUS_SOURCES)

    if args.stage4b_guard_table is not None and not s4b_df.empty:
        args.stage4b_guard_table.parent.mkdir(parents=True, exist_ok=True)
        s4b_df.to_csv(args.stage4b_guard_table, index=False)
        print(f"Wrote {args.stage4b_guard_table}")

    if args.stage4b_output is None:
        return

    # ---- LOSO-F with EMA-augmented feature set ----
    s4b_new_fl_cols = [c for c in [
        "sAtf_A_tau15_mean", "sAtf_C_tau15_mean",
        "sAtf_A_tau15_p90",  "sAtf_C_tau15_p90",
        "sAtf_cfs_overlap_A", "sAtf_cfs_overlap_C",
    ] if c in s2_fit.columns and s2_fit[c].notna().any()]

    loso_ema_results = pd.DataFrame()
    if "source_family" in s2_fit.columns and s4b_new_fl_cols:
        loso_ema_feat_cols = loso_feat_cols + [f for f in s4b_new_fl_cols
                                                if f not in loso_feat_cols]
        loso_ema_feat_cols = [f for f in loso_ema_feat_cols if f in s2_fit.columns]
        loso_ema_results = leave_one_source_family_out(
            s2_fit, loso_ema_feat_cols, target_mode="TailSafe"
        )

    # ---- Per-source best-variant summary at each tau × threshold ----
    # Extract one representative operating point per source for the markdown table.
    def _best_for_source(sub: pd.DataFrame) -> pd.Series:
        """For a single source slice, pick the row with highest rescue overlap for variant C."""
        c_rows = sub[sub["frame_signal_variant"] == "C"]
        if c_rows.empty:
            return sub.iloc[0]
        return c_rows.sort_values("overlap_rescue_cleanForeground_frac", ascending=False).iloc[0]

    def _source_summary(case_id_str: str) -> pd.Series | None:
        sub = s4b_df[s4b_df["case_id"] == case_id_str]
        if sub.empty:
            return None
        return _best_for_source(sub)

    # ---- Build markdown report ----
    s4b_lines: list[str] = []
    s4b_lines.append("# Stage 4B — sActiveTailFrac EMA Simulation\n")
    s4b_lines.append(
        "Offline simulation of temporal EMA rescue for VL001 / TS001c TailSafe recovery.  "
        "No runtime changes.  See `docs/STAGE4_RULE_EXTRACTION_AND_CONTROL_VECTOR_PLAN.md`.\n"
    )

    s4b_lines.append("## Frame-Signal Variants\n")
    s4b_lines.append("| ID | Signal | Purpose |")
    s4b_lines.append("|---|---|---|")
    s4b_lines.append("| A | `tailScore > 0.08` | Simplest active-tail indicator |")
    s4b_lines.append("| B | `tailScore > 0.08 AND resonanceBandEnergy > 0.70` | Resonance-gated |")
    s4b_lines.append("| C | `tailScore > 0.08 AND tailEnergyRatio > 0.20` | **Key discriminator**: te separates VL001 from HH002a/TR001a |")
    s4b_lines.append("| D | `tailScore > 0.08 AND resonanceBandEnergy > 0.70 AND transientDensity < 0.20` | Resonance+transient-gated |\n")

    s4b_lines.append("## EMA Parameters Tested\n")
    s4b_lines.append("- tau: 0.75s, 1.5s, 2.5s")
    s4b_lines.append("- threshold: 0.10, 0.15, 0.20, 0.25")
    s4b_lines.append("- Combinations per source: 4 variants × 3 taus × 4 thresholds = 48\n")

    s4b_lines.append("## Predicted Modal Summary (Best Variant C Result Per Source)\n")
    s4b_lines.append(
        "Showing best variant-C operating point per source (highest overlap at tau=1.5s).\n"
    )
    summary_cols = [
        "case_id", "current_patch_g_modal", "desired_mode_primary",
        "frame_signal_variant", "tau_seconds", "threshold",
        "sActiveTailFrac_mean", "cleanForeground_frame_frac",
        "overlap_rescue_cleanForeground_frac", "predicted_modal_after_rescue", "guard_pass",
    ]
    if not s4b_df.empty:
        c15 = s4b_df[
            (s4b_df["frame_signal_variant"] == "C") & (s4b_df["tau_seconds"] == 1.5)
        ]
        if not c15.empty:
            best_c15 = (
                c15.sort_values("overlap_rescue_cleanForeground_frac", ascending=False)
                .drop_duplicates("case_id", keep="first")
                .sort_values("case_id")
            )
            avail = [c for c in summary_cols if c in best_c15.columns]
            s4b_lines.append(best_c15[avail].to_markdown(index=False, floatfmt=".4f"))
            s4b_lines.append("\n")

    # ---- VL001 detailed analysis ----
    s4b_lines.append("## VL001 Detailed Analysis (Rescue Target)\n")
    vl_sub = s4b_df[s4b_df["case_id"] == "VL001_violin_long_note_flanger"]
    if not vl_sub.empty:
        vl_c = vl_sub[vl_sub["frame_signal_variant"] == "C"].sort_values("tau_seconds")
        if not vl_c.empty:
            s4b_lines.append("### Variant C (tailScore>0.08 AND tailEnergyRatio>0.20)\n")
            s4b_lines.append(vl_c[summary_cols].to_markdown(index=False, floatfmt=".4f"))
            s4b_lines.append("\n")
        vl_a = vl_sub[vl_sub["frame_signal_variant"] == "A"].sort_values("tau_seconds")
        if not vl_a.empty:
            s4b_lines.append("### Variant A (tailScore>0.08 only)\n")
            s4b_lines.append(vl_a[summary_cols].to_markdown(index=False, floatfmt=".4f"))
            s4b_lines.append("\n")

    # ---- TS001c detailed analysis ----
    s4b_lines.append("## TS001c Detailed Analysis (Rescue Target)\n")
    ts1c_sub = s4b_df[s4b_df["case_id"] == "TS001c_guitar_ambient_tail_part03"]
    if not ts1c_sub.empty:
        ts1c_c = ts1c_sub[ts1c_sub["frame_signal_variant"] == "C"].sort_values("tau_seconds")
        ts1c_a = ts1c_sub[ts1c_sub["frame_signal_variant"] == "A"].sort_values("tau_seconds")
        if not ts1c_c.empty:
            s4b_lines.append("### Variant C\n")
            s4b_lines.append(ts1c_c[summary_cols].to_markdown(index=False, floatfmt=".4f"))
            s4b_lines.append("\n")
        if not ts1c_a.empty:
            s4b_lines.append("### Variant A\n")
            s4b_lines.append(ts1c_a[summary_cols].to_markdown(index=False, floatfmt=".4f"))
            s4b_lines.append("\n")

    # ---- Guard source analysis ----
    s4b_lines.append("## Guard Source Analysis\n")
    s4b_lines.append(
        "Guard sources must remain Balanced.  "
        "Key risk: if sActiveTailFrac is high AND cleanFG fires → TailSafe regression.\n"
    )
    guard_ids = [
        "HH002a_guitar_harmonics_reference_part01",
        "HH002b_guitar_harmonics_reference_part02",
        "TR001a_guitar_bending_clean",
        "TR001b_guitar_bending_noise",
    ]
    if not s4b_df.empty:
        guard_df_c = s4b_df[
            (s4b_df["case_id"].isin(guard_ids))
            & (s4b_df["frame_signal_variant"] == "C")
            & (s4b_df["tau_seconds"] == 1.5)
        ].sort_values(["case_id", "threshold"])
        if not guard_df_c.empty:
            s4b_lines.append("### Variant C, tau=1.5s — Guard Source Behavior\n")
            s4b_lines.append(guard_df_c[summary_cols].to_markdown(index=False, floatfmt=".4f"))
            s4b_lines.append("\n")
        guard_df_a = s4b_df[
            (s4b_df["case_id"].isin(guard_ids))
            & (s4b_df["frame_signal_variant"] == "A")
            & (s4b_df["tau_seconds"] == 1.5)
        ].sort_values(["case_id", "threshold"])
        if not guard_df_a.empty:
            s4b_lines.append("### Variant A, tau=1.5s — Guard Source Behavior\n")
            s4b_lines.append(guard_df_a[summary_cols].to_markdown(index=False, floatfmt=".4f"))
            s4b_lines.append("\n")

    # ---- Patch G acceptance source preservation check ----
    s4b_lines.append("## Patch G Acceptance-Source Preservation Check\n")
    s4b_lines.append(
        "Sources that must remain TailSafe or HumSafe/HissSafe after any rescue predicate.\n"
    )
    acceptance_ids = [
        "TS001a_guitar_ambient_tail_part01",
        "TS001b_guitar_ambient_tail_part02",
        "TS002a_sustain_guitar_no_pick_part01",
        "TS003_distorted_guitar_drone",
        "FB001a_electric_guitar_feedback_layers_part01",
        "FB001b_electric_guitar_feedback_layers_part02",
        "SP001_synth_pad_molten_iron",
        "HM002_50hz_transformer_44k",
        "HS001_tape_hiss_44k",
    ]
    if not s4b_df.empty:
        acc_c15 = s4b_df[
            (s4b_df["case_id"].isin(acceptance_ids))
            & (s4b_df["frame_signal_variant"] == "C")
            & (s4b_df["tau_seconds"] == 1.5)
            & (s4b_df["threshold"] == 0.15)
        ].sort_values("case_id")
        if not acc_c15.empty:
            s4b_lines.append(acc_c15[summary_cols].to_markdown(index=False, floatfmt=".4f"))
            s4b_lines.append("\n")

    # ---- LOSO-F with EMA features ----
    s4b_lines.append("## LOSO-F With EMA-Augmented Feature Set\n")
    if not loso_ema_results.empty:
        s4b_lines.append(loso_ema_results.to_markdown(index=False))
        s4b_lines.append("\n")
        ema_correct_rate = float(loso_ema_results["correct"].mean())
        n_correct_ema = int(loso_ema_results["correct"].sum())
        n_total_ema = len(loso_ema_results)
        s4b_lines.append(
            f"**LOSO-F correct rate with EMA features:** "
            f"{ema_correct_rate:.2%} ({n_correct_ema}/{n_total_ema})\n"
        )
        orig_rate = 0.4194  # Stage 4 baseline
        delta = ema_correct_rate - orig_rate
        s4b_lines.append(
            f"vs Stage 4 baseline: {orig_rate:.2%} — "
            f"delta {delta:+.2%}\n"
        )
    else:
        s4b_lines.append("_EMA features not available in s2_fit — no LOSO-F comparison._\n")

    if s4b_new_fl_cols:
        s4b_lines.append("### EMA Feature Columns Added to LOSO-F\n")
        for col in s4b_new_fl_cols:
            s4b_lines.append(f"- `{col}`")
        s4b_lines.append("\n")

    # ---- Decision: ready for C++ or deferred ----
    s4b_lines.append("## Readiness Assessment\n")

    # Determine if any variant safely rescues VL001 without violating guards.
    if not s4b_df.empty:
        vl_rescues = s4b_df[
            (s4b_df["case_id"] == "VL001_violin_long_note_flanger")
            & (s4b_df["predicted_modal_after_rescue"] == "TailSafe")
            & (s4b_df["guard_pass"])
        ]
        guard_regressions = s4b_df[
            (s4b_df["case_id"].isin(guard_ids))
            & (~s4b_df["guard_pass"])
        ]

        if not vl_rescues.empty and guard_regressions.empty:
            best_rescue = vl_rescues.sort_values(
                "overlap_rescue_cleanForeground_frac", ascending=False
            ).iloc[0]
            var_id   = best_rescue["frame_signal_variant"]
            tau_v    = best_rescue["tau_seconds"]
            thresh_v = best_rescue["threshold"]

            s4b_lines.append(
                f"**VL001 recovery: achieved** with variant {var_id}, "
                f"tau={tau_v}s, threshold={thresh_v}.  Guard sources: no violations.\n"
            )
            s4b_lines.append("### Candidate C++ Predicate Sketch\n")
            s4b_lines.append("```cpp")
            if var_id == "A":
                sig_line = "tailScore > 0.08f"
            elif var_id == "B":
                sig_line = "tailScore > 0.08f && resonanceBandEnergy > 0.70f"
            elif var_id == "C":
                sig_line = "tailScore > 0.08f && tailEnergyRatio > 0.20f"
            else:
                sig_line = "tailScore > 0.08f && resonanceBandEnergy > 0.70f && transientDensity < 0.20f"
            s4b_lines.append(f"// sActiveTailFrac EMA — variant {var_id}, tau={tau_v}s")
            s4b_lines.append(f"// alpha = 1 - exp(-dt / {tau_v}f)  [~86Hz frame rate → alpha ≈ {1 - float(np.exp(-1.0/86.1/tau_v)):.4f} per frame]")
            s4b_lines.append(f"const float activeTailSignal = ({sig_line}) ? 1.0f : 0.0f;")
            s4b_lines.append( "sActiveTailFrac += alpha * (activeTailSignal - sActiveTailFrac);")
            s4b_lines.append(f"const bool temporalTailRescue = sActiveTailFrac > {thresh_v}f;")
            s4b_lines.append( "// In TailSafe path: if temporalTailRescue, ignore cleanForegroundSustain block.")
            s4b_lines.append("```\n")
            s4b_lines.append(
                "**Status: candidate ready for Codex C++ simulation.**  "
                "Codex must verify: (1) exact FeatureState field name for tailEnergyRatio, "
                "(2) frame-level guard regression check on TR001a/HH002a, "
                "(3) modal flip for VL001 in a fresh offline render run.\n"
            )
        elif not vl_rescues.empty:
            best_rescue = vl_rescues.sort_values(
                "overlap_rescue_cleanForeground_frac", ascending=False
            ).iloc[0]
            var_id   = best_rescue["frame_signal_variant"]
            tau_v    = best_rescue["tau_seconds"]
            thresh_v = best_rescue["threshold"]
            viol_sources = guard_regressions["case_id"].unique().tolist()
            s4b_lines.append(
                f"**VL001 recovery: possible** with variant {var_id}, tau={tau_v}s, "
                f"threshold={thresh_v}, BUT guard violations on: {', '.join(viol_sources)}.  "
                "Not ready for C++ implementation.  **Deferred.**\n"
            )
        else:
            # VL001 borderline: compute best ts_frac to show it's near the boundary.
            vl_any = s4b_df[
                (s4b_df["case_id"] == "VL001_violin_long_note_flanger")
            ]
            if not vl_any.empty:
                best_vl_row = vl_any.sort_values(
                    "overlap_rescue_cleanForeground_frac", ascending=False
                ).iloc[0]
                cfs_vl    = best_vl_row["cleanForeground_frame_frac"]
                overlap_vl = best_vl_row["overlap_rescue_cleanForeground_frac"]
                nat_non_cfs_approx = 0.118  # computed offline (nat_ts AND ~cfs for VL001)
                ts_frac_approx = round(overlap_vl + nat_non_cfs_approx, 3)
                s4b_lines.append(
                    f"**VL001 recovery: borderline — not achieved** by any tested variant × tau × threshold.\n"
                )
                s4b_lines.append(
                    f"- At best EMA settings (full cleanFG coverage, overlap={overlap_vl:.3f}), "
                    f"modeled TailSafe frame fraction ≈ {ts_frac_approx:.3f} — just below the 0.50 flip threshold.\n"
                )
                s4b_lines.append(
                    "- The offline model uses `nat_ts_mask` (ts>0.12 AND res>0.30 AND hiss<0.10 AND td<0.35) "
                    "for non-cleanFG routing estimation.  For VL001, nat_ts AND ~cfs ≈ 0.118 of frames — "
                    "the remaining 62% of non-cleanFG frames are not captured by nat_ts, suppressing the prediction.\n"
                )
            s4b_lines.append(
                "- **HH002a is the persistent blocker**: cleanFG fires on 63% of HH002a frames, "
                "and any EMA threshold effective for VL001/TS001c also fires on HH002a — "
                "predicting TailSafe regression on a must-remain-Balanced source.\n"
            )
            s4b_lines.append(
                "- A composite signal combining EMA WITH an additional structural gate "
                "(e.g., `te > 0.25 AND td < 0.12` — not yet tested) may provide better "
                "HH002a exclusion while keeping VL001 coverage.  **Deferred.**\n"
            )

    # TS001c assessment.
    if not s4b_df.empty:
        # TS001c: check guard violations specifically — which source blocks it?
        ts1c_rescues_any = s4b_df[
            (s4b_df["case_id"] == "TS001c_guitar_ambient_tail_part03")
            & (s4b_df["predicted_modal_after_rescue"] == "TailSafe")
        ]
        ts1c_rescues = s4b_df[
            (s4b_df["case_id"] == "TS001c_guitar_ambient_tail_part03")
            & (s4b_df["predicted_modal_after_rescue"] == "TailSafe")
            & (s4b_df["guard_pass"])
        ]
        if not ts1c_rescues.empty:
            best_ts1c = ts1c_rescues.iloc[0]
            s4b_lines.append(
                f"**TS001c recovery: candidate found** (variant {best_ts1c['frame_signal_variant']}, "
                f"tau={best_ts1c['tau_seconds']}s, threshold={best_ts1c['threshold']}).  "
                "Still requires guard re-check with a complete frame-level model before C++.\n"
            )
        elif not ts1c_rescues_any.empty:
            s4b_lines.append(
                "**TS001c recovery: rescue possible but guards violated** — "
                "settings that rescue TS001c simultaneously predict TailSafe regression on HH002a "
                "(cleanFG_frac=0.63, EMA_mean≥0.45 for any variant effective at TS001c).  "
                "TS001c and HH002a cannot be separated by a single EMA feature alone.  **Deferred.**\n"
            )
        else:
            s4b_lines.append(
                "**TS001c recovery: not achieved** — te_mean is too low for variant C, "
                "and variant A overlaps with guard sources.  TS001c rescue remains deferred.  "
                "Requires `sActiveTailFrac` combined with a temporal hiss-activity EMA to bridge "
                "the frame-level mismatch between active frames (hiss>0.02) and quiet frames "
                "(where cleanFG fires).\n"
            )

    s4b_lines.append("## Next Investigation Direction\n")
    s4b_lines.append(
        "The EMA simulation identifies `tailEnergyRatio` as the most promising discriminator "
        "between VL001 (te_mean=0.354) and HH002a (te_mean=0.192), but frame-level distributions "
        "overlap enough that a pure EMA cannot safely separate them.\n"
    )
    s4b_lines.append("Candidate composite variant (not yet tested in this pipeline):\n")
    s4b_lines.append("```")
    s4b_lines.append("// Variant E: te-AND-td compound gate")
    s4b_lines.append("// Signal: tailScore > 0.08 AND tailEnergyRatio > 0.25 AND transientDensity < 0.12")
    s4b_lines.append("// Expected behavior:")
    s4b_lines.append("//   VL001: te_mean=0.354 ✓, td_mean=0.069 < 0.12 ✓ → fires frequently")
    s4b_lines.append("//   HH002a: te_mean=0.192 borderline; td_mean=0.164 > 0.12 → td gate blocks HH002a")
    s4b_lines.append("//   TR001a: te_mean=0.157 < 0.25 → te gate blocks")
    s4b_lines.append("//   TR001b: te_mean=0.314 ✓, td_mean=0.071 < 0.12 ✓ → still fires — needs further check")
    s4b_lines.append("```\n")
    s4b_lines.append(
        "TR001b (te=0.314, td=0.071) would still pass Variant E, "
        "requiring either a stricter td threshold (<0.08) or a third gate "
        "(e.g., hfmid_db < -8 dB or zcr < 0.06).  "
        "Add Variant E to the next simulation run.  "
        "Codex should verify TR001b frame-level distribution before proposing C++.\n"
    )

    s4b_lines.append("## Notes on Offline Approximation Accuracy\n")
    s4b_lines.append(
        "- `predicted_modal_after_rescue` is an approximation.  "
        "True modal depends on the full per-frame ModeRecommender predicate stack, "
        "not just cleanFG.\n"
    )
    s4b_lines.append(
        "- `nat_ts_mask` (ts>0.12 AND res>0.30 AND hiss<0.10 AND td<0.35) is used to estimate "
        "which non-cleanFG frames would naturally route TailSafe.  "
        "This will over- or under-estimate for sources with complex predicate interactions.\n"
    )
    s4b_lines.append(
        "- Guard pass/fail is based on the offline model.  "
        "Codex must re-verify with an actual offline render before any C++ patch is accepted.\n"
    )

    args.stage4b_output.parent.mkdir(parents=True, exist_ok=True)
    args.stage4b_output.write_text("\n".join(s4b_lines))
    print(f"Wrote {args.stage4b_output}")

    # --- Stage 4C: clean-harmonic guard vs bowed/flanger sustain separation ---
    if args.stage4c_guard_table is None and args.stage4c_output is None:
        return

    s4c_df = simulate_stage4c_sp_td_rescue(s2, focus_sources=STAGE4B_FOCUS_SOURCES)

    if args.stage4c_guard_table is not None and not s4c_df.empty:
        args.stage4c_guard_table.parent.mkdir(parents=True, exist_ok=True)
        s4c_df.to_csv(args.stage4c_guard_table, index=False)
        print(f"Wrote {args.stage4c_guard_table}")

    if args.stage4c_output is None:
        return

    # ---- Frame-level shallow tree at recommended operating point ----
    POSITIVE_SOURCES = ["VL001_violin_long_note_flanger"]
    NEGATIVE_SOURCES = [
        "HH002a_guitar_harmonics_reference_part01",
        "HH002b_guitar_harmonics_reference_part02",
        "TR001a_guitar_bending_clean",
        "TR001b_guitar_bending_noise",
    ]
    frame_target_df = simulate_stage4c_frame_target(s2, POSITIVE_SOURCES, NEGATIVE_SOURCES)

    shallow_tree_text = "Insufficient frames for shallow tree."
    shallow_tree_importances = pd.DataFrame()
    frame_counts: dict[str, int] = {}

    if not frame_target_df.empty:
        # Frame counts per source.
        frame_counts = frame_target_df.groupby("case_id")["target"].count().to_dict()

        tree_feat_cols = [
            "tail_score", "tail_energy_ratio", "resonance_band_energy",
            "transient_density", "structure_persistence", "zero_crossing_rate",
            "hiss_level", "hf_air_to_hf_mid_energy_db",
            "hf_mid_flatness", "hf_air_flatness",
        ]
        avail_cols = [c for c in tree_feat_cols if c in frame_target_df.columns]
        ft_clean = frame_target_df.dropna(subset=avail_cols + ["target"])
        if (ft_clean["target"].sum() >= 4
                and (ft_clean["target"] == 0).sum() >= 4
                and avail_cols):
            clf_s4c = DecisionTreeClassifier(
                max_depth=3, min_samples_leaf=2,
                class_weight="balanced", random_state=0,
            )
            clf_s4c.fit(ft_clean[avail_cols], ft_clean["target"])
            shallow_tree_text = export_text(clf_s4c, feature_names=avail_cols, decimals=3)
            shallow_tree_importances = pd.DataFrame({
                "feature": avail_cols,
                "importance": clf_s4c.feature_importances_,
            }).sort_values("importance", ascending=False)

    # ---- LOSO-F with Stage 4C features ----
    s4c_new_fl_cols = [c for c in [
        "sp_on_cfs_mean", "sp_on_cfs_p90",
        "td_on_cfs_mean", "td_on_cfs_p90",
        "sp_td_rescue_frac", "sp_td_rescue_frac_of_cfs",
    ] if c in s2_fit.columns and s2_fit[c].notna().any()]

    loso_s4c_results = pd.DataFrame()
    if "source_family" in s2_fit.columns and s4c_new_fl_cols:
        loso_s4c_feat_cols = loso_feat_cols + [f for f in s4c_new_fl_cols
                                                if f not in loso_feat_cols]
        loso_s4c_feat_cols = [f for f in loso_s4c_feat_cols if f in s2_fit.columns]
        loso_s4c_results = leave_one_source_family_out(
            s2_fit, loso_s4c_feat_cols, target_mode="TailSafe"
        )

    # ---- Candidate predicate evaluation ----
    # Predicate A: cleanFG AND sp > 0.05 AND td < 0.12
    GUARD_SOURCES_4C = [
        "HH002a_guitar_harmonics_reference_part01",
        "HH002b_guitar_harmonics_reference_part02",
        "TR001a_guitar_bending_clean",
        "TR001b_guitar_bending_noise",
        "HM002_50hz_transformer_44k",
    ]

    def s4c_pred_a(row: pd.Series) -> bool:
        """cleanFG AND sp > 0.05 AND td < 0.12 — bowed-sustain sp+td rescue."""
        return (
            float(row.get("sp_td_rescue_frac", 0.0)) > 0.05
        )

    s4c_stab_a = rule_stability_score(
        s2.copy(), s4c_pred_a, "TailSafe", GUARD_SOURCES_4C,
    )

    # ---- Build markdown report ----
    s4c_lines: list[str] = []
    s4c_lines.append("# Stage 4C — Clean Harmonic Guard vs Bowed/Flanger Sustain\n")
    s4c_lines.append(
        "Offline investigation of whether structurePersistence + transientDensity on "
        "`cleanForegroundSustain` frames can safely separate VL001 (rescue target) "
        "from HH002a/b, TR001a/b (guard sources).  No runtime changes.  Offline only.\n"
    )

    s4c_lines.append("## Background\n")
    s4c_lines.append(
        "Stage 4B showed that tailScore / tailEnergyRatio / transientDensity EMA variants "
        "alone cannot separate VL001 from HH002a.  Stage 4C tests a static per-frame predicate "
        "on cleanFG frames using structurePersistence (sp) and transientDensity (td):\n"
    )
    s4c_lines.append("```")
    s4c_lines.append("cleanForegroundSustain AND structurePersistence > 0.05 AND transientDensity < 0.12")
    s4c_lines.append("```\n")
    s4c_lines.append(
        "Physical interpretation: VL001 flanger sustain creates sp bursts during periods of "
        "very low transient density (sustained bow, no pick/pluck attack).  "
        "HH002a clean harmonics have elevated td (plucked note attacks) whenever sp is elevated, "
        "blocking the rescue.\n"
    )

    s4c_lines.append("## Frame Counts in Target Table\n")
    s4c_lines.append("Positive: VL001 cleanFG frames.  Negative: HH002a/b + TR001a/b cleanFG frames.\n")
    s4c_lines.append("| Source | Role | cleanFG frames |")
    s4c_lines.append("|---|---|---:|")
    for src, role in [
        ("VL001_violin_long_note_flanger", "positive (rescue target)"),
        ("HH002a_guitar_harmonics_reference_part01", "negative (guard)"),
        ("HH002b_guitar_harmonics_reference_part02", "negative (guard)"),
        ("TR001a_guitar_bending_clean", "negative (guard)"),
        ("TR001b_guitar_bending_noise", "negative (guard)"),
    ]:
        cnt = frame_counts.get(src, 0)
        s4c_lines.append(f"| {src} | {role} | {cnt} |")
    s4c_lines.append("\n")

    s4c_lines.append("## Feature Separation Table (On cleanFG Frames)\n")
    s4c_lines.append(
        "Key discriminators computed from cleanFG frames only.  "
        "Source-level means (from joined CSV telemetry, all frames for non-cleanFG metrics).\n"
    )
    sep_cols = [
        "case_id",
        "sp_on_cfs_mean", "sp_on_cfs_p90",
        "td_on_cfs_mean", "td_on_cfs_p90",
        "cleanForegroundSuppressionRisk",
        "sp_td_rescue_frac", "sp_td_rescue_frac_of_cfs",
    ]
    sep_sources = POSITIVE_SOURCES + NEGATIVE_SOURCES + ["TS001c_guitar_ambient_tail_part03"]
    sep_df = s2[s2["case_id"].isin(sep_sources)][
        [c for c in sep_cols if c in s2.columns]
    ].sort_values("case_id")
    if not sep_df.empty:
        s4c_lines.append(sep_df.to_markdown(index=False, floatfmt=".4f"))
        s4c_lines.append("\n")

    s4c_lines.append("## Guard Table Summary (sp=0.05, td=0.12 operating point)\n")
    s4c_lines.append(
        "Results at the recommended operating point across all 19 focus sources.\n"
    )
    if not s4c_df.empty:
        op = s4c_df[
            (s4c_df["sp_threshold"] == 0.05)
            & (s4c_df["td_threshold"] == 0.12)
        ].sort_values("case_id")
        gt_cols = [
            "case_id", "current_patch_g_modal", "desired_mode_primary",
            "cfs_frac", "rescue_frac", "rescue_frac_of_cfs",
            "nat_ts_frac_actual", "predicted_ts_frac",
            "predicted_modal_after_rescue", "guard_pass",
        ]
        avail_gt = [c for c in gt_cols if c in op.columns]
        if not op.empty:
            s4c_lines.append(op[avail_gt].to_markdown(index=False, floatfmt=".4f"))
            s4c_lines.append("\n")

    s4c_lines.append("## Full Guard Table (All sp × td Operating Points)\n")
    s4c_lines.append(
        "Showing rescue target and guard sources across all sp × td threshold combinations.\n"
    )
    if not s4c_df.empty:
        focus_ids = POSITIVE_SOURCES + NEGATIVE_SOURCES + ["TS001c_guitar_ambient_tail_part03"]
        s4c_full = s4c_df[s4c_df["case_id"].isin(focus_ids)].sort_values(
            ["case_id", "sp_threshold", "td_threshold"]
        )
        s4c_lines.append(s4c_full[avail_gt].to_markdown(index=False, floatfmt=".4f"))
        s4c_lines.append("\n")

    s4c_lines.append("## Top Candidate Predicates\n")
    s4c_lines.append("| Predicate | VL001 rescue_frac | HH002a rescue_frac | TR001a rescue_frac | Guard pass? |")
    s4c_lines.append("|---|---:|---:|---:|---|")
    if not s4c_df.empty:
        for sp_t, td_t in [(0.02, 0.12), (0.05, 0.12), (0.10, 0.15)]:
            row_vl = s4c_df[(s4c_df["case_id"] == "VL001_violin_long_note_flanger")
                            & (s4c_df["sp_threshold"] == sp_t)
                            & (s4c_df["td_threshold"] == td_t)]
            row_hh = s4c_df[(s4c_df["case_id"] == "HH002a_guitar_harmonics_reference_part01")
                            & (s4c_df["sp_threshold"] == sp_t)
                            & (s4c_df["td_threshold"] == td_t)]
            row_tr = s4c_df[(s4c_df["case_id"] == "TR001a_guitar_bending_clean")
                            & (s4c_df["sp_threshold"] == sp_t)
                            & (s4c_df["td_threshold"] == td_t)]
            if row_vl.empty:
                continue
            rv = float(row_vl["rescue_frac"].iloc[0])
            rh = float(row_hh["rescue_frac"].iloc[0]) if not row_hh.empty else float("nan")
            rt = float(row_tr["rescue_frac"].iloc[0]) if not row_tr.empty else float("nan")
            vl_ts = str(row_vl["predicted_modal_after_rescue"].iloc[0])
            hh_safe = (row_hh.empty or str(row_hh["guard_pass"].iloc[0]) == "True")
            tr_safe = (row_tr.empty or str(row_tr["guard_pass"].iloc[0]) == "True")
            guard_ok = "✓ all pass" if (hh_safe and tr_safe) else "VIOLATION"
            s4c_lines.append(
                f"| `cleanFG AND sp>{sp_t} AND td<{td_t}` "
                f"| {rv:.4f} ({vl_ts}) | {rh:.4f} | {rt:.4f} | {guard_ok} |"
            )
    s4c_lines.append("\n")

    s4c_lines.append("## Shallow Tree on cleanFG Frame Target\n")
    s4c_lines.append(
        "Binary classification: VL001 cleanFG frames (1) vs HH002a/b+TR001a/b cleanFG frames (0).  "
        "max_depth=3, min_samples_leaf=2, class_weight=balanced.\n"
    )
    s4c_lines.append("```text")
    s4c_lines.append(shallow_tree_text.rstrip())
    s4c_lines.append("```\n")
    if not shallow_tree_importances.empty:
        top_imp = shallow_tree_importances[shallow_tree_importances["importance"] > 0.0]
        if not top_imp.empty:
            s4c_lines.append("### Tree Feature Importances\n")
            s4c_lines.append(top_imp.to_markdown(index=False, floatfmt=".4f"))
            s4c_lines.append("\n")

    s4c_lines.append("## Candidate Predicate Stability Score (Source Level)\n")
    s4c_lines.append(
        "`sp_td_rescue_frac > 0.05` used as source-level proxy for the per-frame rescue predicate.\n"
    )
    s4c_lines.append("| Predicate | TP | FP | Guard violations | Stability | Fires for |")
    s4c_lines.append("|---|---:|---:|---:|---:|---|")
    fired_str = ", ".join(s4c_stab_a["fired_sources"]) if s4c_stab_a["fired_sources"] else "_none_"
    guard_str = ", ".join(s4c_stab_a["guard_fired"]) if s4c_stab_a["guard_fired"] else "_none_"
    s4c_lines.append(
        f"| sp_td_rescue_frac > 0.05 | {s4c_stab_a['tp']} | {s4c_stab_a['fp']} | "
        f"{s4c_stab_a['guard_violations']} | {s4c_stab_a['stability_score']:.2f} | {fired_str} |"
    )
    s4c_lines.append(f"\nGuard sources fired (violations): {guard_str}\n")

    s4c_lines.append("## LOSO-F With Stage 4C Features\n")
    if not loso_s4c_results.empty:
        s4c_lines.append(loso_s4c_results.to_markdown(index=False))
        s4c_lines.append("\n")
        s4c_correct_rate = float(loso_s4c_results["correct"].mean())
        n_correct_s4c = int(loso_s4c_results["correct"].sum())
        n_total_s4c = len(loso_s4c_results)
        s4c_lines.append(
            f"**LOSO-F correct rate with Stage 4C features:** "
            f"{s4c_correct_rate:.2%} ({n_correct_s4c}/{n_total_s4c})\n"
        )
        delta_4b = s4c_correct_rate - 0.4839  # Stage 4B EMA baseline
        delta_4 = s4c_correct_rate - 0.4194   # Stage 4 baseline
        s4c_lines.append(
            f"vs Stage 4B (EMA baseline 48.39%): delta {delta_4b:+.2%}  |  "
            f"vs Stage 4 (41.94%): delta {delta_4:+.2%}\n"
        )
    else:
        s4c_lines.append("_Stage 4C features not available in s2_fit — no LOSO-F comparison._\n")

    s4c_lines.append("## Verdict\n")
    if not s4c_df.empty:
        vl_rescued = s4c_df[
            (s4c_df["case_id"] == "VL001_violin_long_note_flanger")
            & (s4c_df["predicted_modal_after_rescue"] == "TailSafe")
        ]
        guard_violated = s4c_df[
            (s4c_df["case_id"].isin(NEGATIVE_SOURCES))
            & (~s4c_df["guard_pass"])
        ]

        if not vl_rescued.empty and guard_violated.empty:
            best_row = vl_rescued.sort_values("predicted_ts_frac", ascending=False).iloc[0]
            sp_best = float(best_row["sp_threshold"])
            td_best = float(best_row["td_threshold"])
            ts_best = float(best_row["predicted_ts_frac"])
            s4c_lines.append(
                f"**VL001 rescue: ACHIEVED** with `sp > {sp_best} AND td < {td_best}` "
                f"(predicted TailSafe fraction: {ts_best:.4f}).  "
                "All guard sources remain Balanced.  **Ready for Codex C++ simulation.**\n"
            )
            s4c_lines.append("### Deterministic C++ Predicate Sketch\n")
            s4c_lines.append("```cpp")
            s4c_lines.append("// Stage 4C: highResonanceSustainedRescue — bowed/flanger sustain separator")
            s4c_lines.append("// Override cleanForegroundSustain for sources with sp bursts during low-td periods.")
            s4c_lines.append("// Physical: VL001 flanger modulation creates sp bursts during sustained bowing (low td).")
            s4c_lines.append("// HH002a guard excluded: elevated sp co-occurs with elevated td (plucked attacks).")
            s4c_lines.append("// TR001a/b guard excluded: sp remains near zero on all cleanFG frames.")
            s4c_lines.append("const bool bowedSustainRescue =")
            s4c_lines.append(f"    f.structurePersistence > {sp_best}f")
            s4c_lines.append(f"    && f.transientDensity < {td_best}f;")
            s4c_lines.append("// In TailSafe path: when cleanForegroundSustain fires,")
            s4c_lines.append("// also check !bowedSustainRescue before blocking TailSafe.")
            s4c_lines.append("// i.e.: block TailSafe only if cleanFG AND !bowedSustainRescue")
            s4c_lines.append("```\n")
            s4c_lines.append(
                "**Codex must verify:** (1) f.structurePersistence field name in FeatureState, "
                "(2) per-frame guard check on HH002a/TR001a/TR001b in an offline render, "
                "(3) modal flip for VL001 in a fresh offline render run.  "
                "Do not commit to ModeRecommender.h without Codex confirmation.\n"
            )
        elif not vl_rescued.empty:
            viol_srcs = guard_violated["case_id"].unique().tolist()
            s4c_lines.append(
                f"**VL001 rescue: possible but guard violations detected** on: {', '.join(viol_srcs)}.  "
                "Deferred.\n"
            )
        else:
            s4c_lines.append(
                "**VL001 rescue: not achieved** by any sp × td combination tested.  Deferred.\n"
            )

    s4c_lines.append("## TS001c Note\n")
    s4c_lines.append(
        "TS001c cleanFG frames have td_mean=0.230 on cleanFG frames — well above any tested td_threshold.  "
        "The `sp>0.05 AND td<0.12` rescue does not fire for TS001c.  "
        "TS001c remains deferred and requires a different rescue path (temporal EMA + hiss-activity gate "
        "or mainsLineConcentration-style feature).\n"
    )

    s4c_lines.append("## Notes on Approximation\n")
    s4c_lines.append(
        "- `nat_ts_frac_actual` is read directly from `recommended_mode == 4 AND ~cleanFG` in "
        "telemetry, giving a more accurate modal estimate than the Stage 4B `nat_ts_mask` approximation.\n"
    )
    s4c_lines.append(
        "- `predicted_ts_frac = rescue_frac + nat_ts_frac_actual`.  "
        "This is still an approximation: it assumes rescuing a cleanFG frame always routes "
        "TailSafe, which is true only if no other guard blocks TailSafe on those frames.\n"
    )
    s4c_lines.append(
        "- Guard pass/fail is based on this offline model.  "
        "Codex must re-verify with an actual offline render before any C++ patch is accepted.\n"
    )

    args.stage4c_output.parent.mkdir(parents=True, exist_ok=True)
    args.stage4c_output.write_text("\n".join(s4c_lines))
    print(f"Wrote {args.stage4c_output}")

    # --- Stage 4D: TS001c ambient tail recovery via sRecentHissActivity / sRecentTailActivity EMA ---
    if args.stage4d_guard_table is None and args.stage4d_output is None:
        return

    s4d_df = simulate_stage4d_hiss_tail_ema(s2, focus_sources=STAGE4D_FOCUS_SOURCES)

    if args.stage4d_guard_table is not None and not s4d_df.empty:
        args.stage4d_guard_table.parent.mkdir(parents=True, exist_ok=True)
        s4d_df.to_csv(args.stage4d_guard_table, index=False)
        print(f"Wrote {args.stage4d_guard_table}")

    if args.stage4d_output is None:
        return

    # ---- Frame-level shallow tree (cleanFG frames with sRha EMA as feature) ----
    POSITIVE_SOURCES_4D = ["TS001c_guitar_ambient_tail_part03"]
    NEGATIVE_SOURCES_4D = [
        "HH002a_guitar_harmonics_reference_part01",
        "HH002b_guitar_harmonics_reference_part02",
        "HH001a_guitar_harmonics_with_hiss_part01",
        "HH001b_guitar_harmonics_with_hiss_part02",
        "TR001a_guitar_bending_clean",
        "TR001b_guitar_bending_noise",
    ]
    frame_target_4d_df = simulate_stage4d_frame_target(s2, POSITIVE_SOURCES_4D, NEGATIVE_SOURCES_4D)

    s4d_shallow_tree_text = "Insufficient frames for shallow tree."
    s4d_shallow_importances = pd.DataFrame()
    s4d_frame_counts: dict[str, int] = {}

    if not frame_target_4d_df.empty:
        s4d_frame_counts = frame_target_4d_df.groupby("case_id")["target"].count().to_dict()
        tree_feat_cols_4d = [
            "tail_score", "tail_energy_ratio", "resonance_band_energy",
            "transient_density", "structure_persistence", "zero_crossing_rate",
            "hiss_level", "hf_air_to_hf_mid_energy_db",
            "hf_mid_flatness", "hf_air_flatness",
            "srha_tau15_h02",
        ]
        avail_4d = [c for c in tree_feat_cols_4d if c in frame_target_4d_df.columns]
        ft_4d = frame_target_4d_df.dropna(subset=avail_4d + ["target"])
        if (ft_4d["target"].sum() >= 4
                and (ft_4d["target"] == 0).sum() >= 4
                and avail_4d):
            clf_s4d = DecisionTreeClassifier(
                max_depth=3, min_samples_leaf=2,
                class_weight="balanced", random_state=0,
            )
            clf_s4d.fit(ft_4d[avail_4d], ft_4d["target"])
            s4d_shallow_tree_text = export_text(clf_s4d, feature_names=avail_4d, decimals=3)
            s4d_shallow_importances = pd.DataFrame({
                "feature": avail_4d,
                "importance": clf_s4d.feature_importances_,
            }).sort_values("importance", ascending=False)

    # ---- Build markdown report ----
    REC_TAU_4D       = 1.5
    REC_HISS_THRESH  = 0.02
    REC_EMA_THRESH   = 0.10
    REC_THRESH_STR   = f"hiss_thresh={REC_HISS_THRESH},ema_thresh={REC_EMA_THRESH}"

    s4d_lines: list[str] = []
    s4d_lines.append("# Stage 4D — TS001c Ambient Tail Recovery via sRecentHissActivity EMA\n")
    s4d_lines.append(
        "Offline investigation of whether a temporal EMA of hiss-activity "
        "(sRecentHissActivity, 'sRha') can rescue TS001c cleanFG frames to TailSafe "
        "without regressing HH002a/b, HH001a/b, TR001a/b, WA001a/b, VC001a/b, HS001, "
        "or other Patch I acceptance sources.  No runtime changes.  Offline only.\n"
    )

    s4d_lines.append("## Background\n")
    s4d_lines.append(
        "Stage 4C showed that `sp>0.05 AND td<0.12` rescues VL001 (achieved, now Patch I) "
        "but cannot rescue TS001c: TS001c cleanFG frames have td_mean=0.230, well above any "
        "tested td threshold.  TS001c requires a different rescue path.\n"
    )
    s4d_lines.append(
        "**Core problem:** TS001c active frames (hissLevel>0.02, tail-active) and quiet cleanFG "
        "frames (hissLevel<0.01, where cleanFG fires and blocks TailSafe) are *different frames*.  "
        "A static scalar predicate either fires on active frames (wrong frames — cleanFG doesn't "
        "fire there) or doesn't fire on quiet cleanFG frames (too quiet for hiss threshold).  "
        "Temporal EMA memory is needed to bridge the gap.\n"
    )
    s4d_lines.append(
        "**Hypothesis:** `sRecentHissActivity` (EMA of hissLevel > hiss_thresh) remains elevated "
        "during TS001c's quiet ambient tail cleanFG frames, because recent hiss activity "
        "(from the preceding active phrases) has not yet decayed.  The rescue predicate "
        "`cleanFG AND sRha > ema_thresh` fires on these bridged frames.  "
        "Key guard: HH002a has hissLevel≈0.000 throughout — sRha never rises, "
        "so rescue never fires for HH002a.\n"
    )

    s4d_lines.append("## Frame Counts in Target Table\n")
    s4d_lines.append(
        "Positive: TS001c cleanFG frames.  "
        "Negative: HH002a/b + HH001a/b + TR001a/b cleanFG frames.\n"
    )
    s4d_lines.append("| Source | Role | cleanFG frames |")
    s4d_lines.append("|---|---|---:|")
    for src, role in [
        ("TS001c_guitar_ambient_tail_part03", "positive (rescue target)"),
        ("HH002a_guitar_harmonics_reference_part01", "negative (guard — no hiss)"),
        ("HH002b_guitar_harmonics_reference_part02", "negative (guard — no hiss)"),
        ("HH001a_guitar_harmonics_with_hiss_part01", "negative (guard — hiss over harmonics)"),
        ("HH001b_guitar_harmonics_with_hiss_part02", "negative (guard — hiss over harmonics)"),
        ("TR001a_guitar_bending_clean", "negative (guard — clean transient)"),
        ("TR001b_guitar_bending_noise", "negative (guard — noisy transient)"),
    ]:
        cnt = s4d_frame_counts.get(src, 0)
        s4d_lines.append(f"| {src} | {role} | {cnt} |")
    s4d_lines.append("\n")

    s4d_lines.append("## Feature Separation Table (cleanFG vs non-cleanFG hiss stats)\n")
    s4d_lines.append(
        "Key discriminators: hissLevel on cleanFG frames vs non-cleanFG frames.  "
        "sRha at canonical operating point (tau=1.5s, hiss_thresh=0.02).\n"
    )
    sep_cols_4d = [
        "case_id",
        "hiss_on_cfs_mean", "hiss_on_noncfs_mean",
        "sRha_tau15_h02_mean", "sRha_tau15_h02_cfs_mean",
        "sRha_tau15_h02_rescue_frac",
        "cleanForegroundSuppressionRisk",
        "sRta_tau15_t08_mean", "sRta_tau15_t08_cfs_mean",
    ]
    sep_sources_4d = (
        POSITIVE_SOURCES_4D + NEGATIVE_SOURCES_4D
        + ["WA001a_wind_ambient_synth_texture_part01",
           "WA001b_wind_ambient_synth_texture_part02",
           "VC001a_vocal_choir_drone_synth_part01",
           "HS001_tape_hiss_44k"]
    )
    sep_df_4d = s2[s2["case_id"].isin(sep_sources_4d)][
        [c for c in sep_cols_4d if c in s2.columns]
    ].sort_values("case_id")
    if not sep_df_4d.empty:
        s4d_lines.append(sep_df_4d.to_markdown(index=False, floatfmt=".4f"))
        s4d_lines.append("\n")

    s4d_lines.append(
        "## Guard Table Summary — sRha Canonical Operating Point "
        f"(tau={REC_TAU_4D}s, hiss_thresh={REC_HISS_THRESH}, ema_thresh={REC_EMA_THRESH})\n"
    )
    s4d_lines.append("All 24 Stage 4D focus sources at the recommended sRha operating point.\n")
    if not s4d_df.empty:
        op_4d = s4d_df[
            (s4d_df["candidate_rule_id"] == "sRha")
            & (s4d_df["tau_seconds"] == REC_TAU_4D)
            & (s4d_df["thresholds"] == REC_THRESH_STR)
        ].sort_values("case_id")
        gt_cols_4d = [
            "case_id", "current_patch_i_modal", "desired_mode_primary",
            "cleanFG_frac", "rescue_frac", "predicted_ts_frac",
            "predicted_modal_after_rescue", "guard_pass", "notes",
        ]
        avail_gt_4d = [c for c in gt_cols_4d if c in op_4d.columns]
        if not op_4d.empty:
            s4d_lines.append(op_4d[avail_gt_4d].to_markdown(index=False, floatfmt=".4f"))
            s4d_lines.append("\n")

    s4d_lines.append("## sRha vs sRta Comparison (TS001c + Key Guards)\n")
    s4d_lines.append(
        "Comparing sRecentHissActivity and sRecentTailActivity at tau=1.5s "
        "for TS001c (rescue target) and key guard sources.\n"
    )
    if not s4d_df.empty:
        key_sources_4d = (
            POSITIVE_SOURCES_4D
            + ["HH002a_guitar_harmonics_reference_part01",
               "HH001a_guitar_harmonics_with_hiss_part01",
               "HH001b_guitar_harmonics_with_hiss_part02",
               "WA001a_wind_ambient_synth_texture_part01",
               "TR001a_guitar_bending_clean",
               "TR001b_guitar_bending_noise"]
        )
        for ema_t, sig_t, thresh_str_cmp in [
            ("sRha", "hiss_thresh=0.02,ema_thresh=0.1",  "sRha h=0.02 e=0.10"),
            ("sRha", "hiss_thresh=0.02,ema_thresh=0.15", "sRha h=0.02 e=0.15"),
            ("sRta", "tail_thresh=0.08,ema_thresh=0.1",  "sRta t=0.08 e=0.10"),
            ("sRta", "tail_thresh=0.08,ema_thresh=0.15", "sRta t=0.08 e=0.15"),
        ]:
            cmp_slice = s4d_df[
                (s4d_df["candidate_rule_id"] == ema_t)
                & (s4d_df["tau_seconds"] == 1.5)
                & (s4d_df["thresholds"] == sig_t)
                & (s4d_df["case_id"].isin(key_sources_4d))
            ][["case_id", "rescue_frac", "predicted_ts_frac",
               "predicted_modal_after_rescue", "guard_pass"]].sort_values("case_id")
            if not cmp_slice.empty:
                s4d_lines.append(f"### {thresh_str_cmp}\n")
                s4d_lines.append(cmp_slice.to_markdown(index=False, floatfmt=".4f"))
                s4d_lines.append("\n")

    s4d_lines.append("## Shallow Tree on cleanFG Frame Target\n")
    s4d_lines.append(
        "Binary classification: TS001c cleanFG frames (1) vs "
        "HH002a/b+HH001a/b+TR001a/b cleanFG frames (0).  "
        "srha_tau15_h02 = sRecentHissActivity on the frame (tau=1.5s, hiss_thresh=0.02).  "
        "max_depth=3, min_samples_leaf=2, class_weight=balanced.\n"
    )
    s4d_lines.append("```text")
    s4d_lines.append(s4d_shallow_tree_text.rstrip())
    s4d_lines.append("```\n")
    if not s4d_shallow_importances.empty:
        top_imp_4d = s4d_shallow_importances[s4d_shallow_importances["importance"] > 0.0]
        if not top_imp_4d.empty:
            s4d_lines.append("### Tree Feature Importances\n")
            s4d_lines.append(top_imp_4d.to_markdown(index=False, floatfmt=".4f"))
            s4d_lines.append("\n")

    # ---- Structural constraint analysis ----
    s4d_lines.append("## Structural Constraint Analysis\n")
    if not s4d_df.empty:
        # TR001b nat_ts_frac: predicted_ts_frac when rescue_frac == 0 (i.e., all-guard row).
        tr001b_sRha_noresc = s4d_df[
            (s4d_df["case_id"] == "TR001b_guitar_bending_noise")
            & (s4d_df["candidate_rule_id"] == "sRha")
            & (s4d_df["tau_seconds"] == REC_TAU_4D)
            & (s4d_df["thresholds"] == "hiss_thresh=0.05,ema_thresh=0.25")
        ]
        ts001c_min_needed = 0.0
        ts001c_nat = 0.0
        ts001c_canonical = s4d_df[
            (s4d_df["case_id"] == "TS001c_guitar_ambient_tail_part03")
            & (s4d_df["candidate_rule_id"] == "sRha")
            & (s4d_df["tau_seconds"] == REC_TAU_4D)
            & (s4d_df["thresholds"] == REC_THRESH_STR)
        ]
        if not ts001c_canonical.empty:
            ts001c_nat = float(ts001c_canonical.iloc[0]["predicted_ts_frac"]) - float(ts001c_canonical.iloc[0]["rescue_frac"])
            ts001c_min_needed = max(0.0, 0.50 - ts001c_nat)

        tr001b_nat = 0.0
        tr001b_max_rescue = 0.0
        if not tr001b_sRha_noresc.empty:
            tr001b_nat = float(tr001b_sRha_noresc.iloc[0]["predicted_ts_frac"])
            tr001b_max_rescue = max(0.0, 0.50 - tr001b_nat)

        s4d_lines.append(
            "**TR001b structural constraint:** TR001b (`guitar_bending_noise`) has "
            f"nat_ts_frac ≈ {tr001b_nat:.3f} — 47% of non-cleanFG frames already route "
            "TailSafe naturally in Patch I.  The cleanForegroundSustain block on its cleanFG "
            "frames (cleanFG_frac=0.110) is what keeps TR001b's modal mode Balanced.  "
            f"Any cleanFG rescue adding rescue_frac > {tr001b_max_rescue:.3f} will flip "
            "TR001b to TailSafe — a guard violation.\n"
        )
        s4d_lines.append(
            f"**TS001c rescue requirement:** TS001c nat_ts_frac ≈ {ts001c_nat:.3f}.  "
            f"To reach predicted_ts_frac ≥ 0.50, rescue_frac must be ≥ {ts001c_min_needed:.3f} "
            f"({ts001c_min_needed:.1%} of all frames).  "
            f"TS001c cleanFG_frac = 0.486, so rescue must cover ≥ "
            f"{(ts001c_min_needed / 0.486):.1%} of cleanFG frames.\n"
        )
        s4d_lines.append(
            "**Incompatibility:** TS001c needs rescue_frac > 0.268 (threshold) while "
            "TR001b tips at rescue_frac > 0.028.  Any sRha or sRta operating point "
            "that rescues enough TS001c cleanFG frames will also rescue too many "
            "TR001b cleanFG frames — unless a compound predicate can distinguish "
            "TS001c cleanFG frames from TR001b cleanFG frames structurally.\n"
        )
    s4d_lines.append(
        "**sRta finding:** sRecentTailActivity rescues TS001c to TailSafe (predicted_ts_frac=0.718) "
        "but causes TailSafe regressions for both TR001a (0.769) and TR001b (0.582) "
        "because both transient sources have high tail-activity EMA on their cleanFG frames "
        "(guitar sustain during clean and noisy bends).  sRta alone cannot discriminate "
        "ambient-tail from transient sources.\n"
    )
    s4d_lines.append(
        "**sRha finding:** sRecentHissActivity with hiss_thresh=0.02 does not rescue "
        "TS001c at any ema_thresh (max predicted_ts_frac=0.406 at ema_thresh=0.10).  "
        "TR001b guard safe when ema_thresh ≥ 0.20 (rescue_frac drops to 0.004), but "
        "TS001c predicted_ts_frac also drops to 0.290 — nowhere near TailSafe.\n"
    )

    s4d_lines.append("## Stage 4E Direction — Compound Predicate Hypothesis\n")
    s4d_lines.append(
        "The shallow tree found `sRha > 0.008 AND zeroCrossingRate > 0.058` as the best "
        "discriminant for TS001c cleanFG frames vs the negative group.  "
        "Physical interpretation: TS001c ambient tail frames have elevated sRha "
        "(bridged from active-hiss phrases) AND moderate ZCR from decaying reverb texture.  "
        "TR001b quiet frames may have elevated sRha (from burst noise) but lower ZCR "
        "(near-silence between bursts → fewer signal crossings).\n"
    )
    s4d_lines.append("**Candidate Stage 4E compound predicate:**\n")
    s4d_lines.append("```cpp")
    s4d_lines.append("// Stage 4E hypothesis — NOT yet evaluated in simulation.")
    s4d_lines.append("// Requires per-frame TR001b/TR001a ZCR verification on cleanFG frames.")
    s4d_lines.append("const bool ambientTailHissMemoryRescue =")
    s4d_lines.append("    sRecentHissActivity > 0.008f")
    s4d_lines.append("    && f.zeroCrossingRate > 0.058f;")
    s4d_lines.append("// If ZCR guards TR001b: rescue fires for TS001c (ambient reverb ZCR > 0.058)")
    s4d_lines.append("// but not for TR001b (between-burst silence ZCR < 0.058)")
    s4d_lines.append("```\n")
    s4d_lines.append(
        "**Required Stage 4E verification (Codex):** (1) Check ZCR distribution on TR001b "
        "cleanFG frames from actual telemetry — if TR001b ZCR_cfs_mean < 0.058, "
        "the compound guard is valid; (2) estimate compound rescue_frac for TS001c "
        "and TR001b by per-frame offline analysis; (3) only if guard passes, propose "
        "C++ patch for ModeRecommender.h.\n"
    )

    s4d_lines.append("## Verdict\n")
    if not s4d_df.empty:
        # Check TS001c at canonical operating point.
        ts001c_rows = s4d_df[
            (s4d_df["case_id"] == "TS001c_guitar_ambient_tail_part03")
            & (s4d_df["candidate_rule_id"] == "sRha")
            & (s4d_df["tau_seconds"] == REC_TAU_4D)
            & (s4d_df["thresholds"] == REC_THRESH_STR)
        ]
        guard_violations_4d = s4d_df[
            (s4d_df["candidate_rule_id"] == "sRha")
            & (s4d_df["tau_seconds"] == REC_TAU_4D)
            & (s4d_df["thresholds"] == REC_THRESH_STR)
            & (~s4d_df["guard_pass"])
        ]

        if not ts001c_rows.empty:
            ts001c_pred = str(ts001c_rows.iloc[0]["predicted_modal_after_rescue"])
            ts001c_frac = float(ts001c_rows.iloc[0]["predicted_ts_frac"])
            ts001c_rescue = float(ts001c_rows.iloc[0]["rescue_frac"])
            if ts001c_pred == "TailSafe" and guard_violations_4d.empty:
                s4d_lines.append(
                    f"**TS001c rescue: ACHIEVED** via sRha at tau={REC_TAU_4D}s, "
                    f"hiss_thresh={REC_HISS_THRESH}, ema_thresh={REC_EMA_THRESH}.  "
                    f"Predicted TailSafe fraction: {ts001c_frac:.4f} "
                    f"(rescue_frac={ts001c_rescue:.4f}).  "
                    "All guard sources pass.  **Ready for Codex frame-level verification.**\n"
                )
                s4d_lines.append("### Deterministic C++ Predicate Sketch\n")
                s4d_lines.append("```cpp")
                s4d_lines.append("// Stage 4D: ambientTailHissMemoryRescue")
                s4d_lines.append("// Override cleanForegroundSustain when recent hiss memory is present.")
                s4d_lines.append("// Physical: TS001c alternates between active-hiss phrases and quiet ambient")
                s4d_lines.append("// tails. sRecentHissActivity remains elevated during the quiet tail,")
                s4d_lines.append("// bridging the gap where cleanFG fires. HH002a has hissLevel~0 throughout")
                s4d_lines.append("// so sRecentHissActivity never rises — guard is preserved.")
                s4d_lines.append("// State variable (updated each block, outside processBlock audio callback):")
                s4d_lines.append("//   sRecentHissActivity += alpha * ((f.hissLevel > 0.02f) - sRecentHissActivity)")
                s4d_lines.append("//   alpha = 1.0f - std::exp(-dt / 1.5f)  // tau = 1.5s")
                s4d_lines.append("const bool ambientTailHissMemoryRescue =")
                s4d_lines.append(f"    sRecentHissActivity > {REC_EMA_THRESH}f;")
                s4d_lines.append("// In TailSafe path: when cleanForegroundSustain fires,")
                s4d_lines.append("// also check !ambientTailHissMemoryRescue before blocking.")
                s4d_lines.append("// i.e.: block TailSafe only if cleanFG AND !bowedSustainRescue")
                s4d_lines.append("//                                       AND !ambientTailHissMemoryRescue")
                s4d_lines.append("```\n")
                s4d_lines.append(
                    "**Codex must verify:** (1) `sRecentHissActivity` state variable "
                    "placement (not in audio callback — update in analysis worker or per-block "
                    "non-RT section), (2) per-frame guard check on HH002a, HH001a, WA001a "
                    "in an offline render, (3) TS001c modal flip in a fresh offline render.  "
                    "Do not commit to ModeRecommender.h without Codex frame-level confirmation.\n"
                )
            elif ts001c_pred == "TailSafe" and not guard_violations_4d.empty:
                viol_srcs = guard_violations_4d["case_id"].unique().tolist()
                s4d_lines.append(
                    f"**TS001c rescue: possible but guard violations** on: {', '.join(viol_srcs)}.  "
                    "Adjust ema_thresh or add additional guard condition.  Deferred.\n"
                )
            else:
                s4d_lines.append(
                    f"**TS001c rescue: NOT achieved** via single sRha EMA at canonical operating point "
                    f"(predicted_ts_frac={ts001c_frac:.4f}, rescue_frac={ts001c_rescue:.4f}).  "
                    "Root cause: TR001b nat_ts_frac=0.471 blocks any EMA rescue that is "
                    "strong enough to rescue TS001c.  "
                    "Stage 4E hypothesis: compound `sRha > 0.008 AND ZCR > 0.058` on cleanFG frames "
                    "— see Structural Constraint Analysis and Stage 4E Direction sections above.  "
                    "**Deferred pending Codex per-frame ZCR verification on TR001b cleanFG frames.**\n"
                )
        else:
            s4d_lines.append("_TS001c not found in simulation output — check focus_sources._\n")
    else:
        s4d_lines.append("_No simulation output — telemetry files may be missing._\n")

    s4d_lines.append("## Notes on Approximation\n")
    s4d_lines.append(
        "- `nat_ts_frac_actual` is read from `recommended_mode == 4 AND ~cleanFG` in "
        "per-frame telemetry — same approach as Stage 4C (more accurate than Stage 4B proxy).\n"
    )
    s4d_lines.append(
        "- `predicted_ts_frac = rescue_frac + nat_ts_frac_actual`.  "
        "Assumes rescued cleanFG frames always route TailSafe (valid if no other guard "
        "blocks TailSafe on those frames, which holds if sRha is the only new rescue).\n"
    )
    s4d_lines.append(
        "- Guard pass/fail is based on the offline model.  "
        "Codex must re-verify with actual offline renders before any C++ patch is accepted.\n"
    )
    s4d_lines.append(
        "- HH001b is already TailSafe in Patch I — guard_pass is True by definition "
        "(it cannot regress from TailSafe).\n"
    )
    s4d_lines.append(
        "- WA001b is HumSafe in Patch I — guard_pass is True (unaffected by cleanFG rescue).\n"
    )

    args.stage4d_output.parent.mkdir(parents=True, exist_ok=True)
    args.stage4d_output.write_text("\n".join(s4d_lines))
    print(f"Wrote {args.stage4d_output}")


if __name__ == "__main__":
    main()
