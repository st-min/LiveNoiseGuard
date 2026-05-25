"""
Stage 12 Diagnostic: HH001a inter-harmonic HF energy modulation analysis.

Compares reference, Stage 10E (round_19), and Stage 11A (round_20) in the
3.0-5.5s problem region. Separates HF bins into tonal (harmonic-peak) and
inter-harmonic (noise-like) groups. Also examines level-match contribution.

Outputs:
  evaluation/parameter_search/reports/stage12_diagnostic_*.png
  Prints quantitative summary to stdout for pasting into report.
"""

import sys
import os
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import stft as scipy_stft
from scipy.ndimage import maximum_filter1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

ROOT = os.path.join(os.path.dirname(__file__), '..', '..', '..')

REF_WAV = os.path.join(ROOT,
    'evaluation/round_01_freesound/01_sources_curated/'
    'HH001a_guitar_harmonics_with_hiss_part01/reference.wav')
S10E_WAV = os.path.join(ROOT,
    'evaluation/round_19_hisssafe_conditional_hf_slew04/renders/'
    'HH001a_guitar_harmonics_with_hiss_part01/hisssafe_wet088_hbg_m20.wav')
S11A_WAV = os.path.join(ROOT,
    'evaluation/round_20_hisssafe_event_aware_ceiling/renders/'
    'HH001a_guitar_harmonics_with_hiss_part01/hisssafe_wet088_hbg_m20.wav')
TEL_S10E = os.path.join(ROOT,
    'evaluation/round_19_hisssafe_conditional_hf_slew04/telemetry/'
    'HH001a_guitar_harmonics_with_hiss_part01/hisssafe_wet088_hbg_m20.csv')
TEL_S11A = os.path.join(ROOT,
    'evaluation/round_20_hisssafe_event_aware_ceiling/telemetry/'
    'HH001a_guitar_harmonics_with_hiss_part01/hisssafe_wet088_hbg_m20.csv')
REPORT_DIR = os.path.join(ROOT, 'evaluation/parameter_search/reports')

PROBLEM_START = 2.8   # widen slightly past 3.0 to catch run-up
PROBLEM_END   = 5.6

# STFT parameters for analysis (2x plugin FFT for finer freq resolution)
FFT_N   = 1024
HOP     = 256

def load_wav_mono(path):
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if data.dtype in (np.int16, np.int32):
        data = data.astype(np.float32) / np.iinfo(data.dtype).max
    else:
        data = data.astype(np.float32)
    return sr, data

def load_telemetry(path):
    rows = []
    with open(path) as f:
        header = None
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if header is None:
                header = [c.strip() for c in line.split(',')]
                continue
            vals = line.split(',')
            if len(vals) == len(header):
                rows.append(vals)
    df = pd.DataFrame(rows, columns=header)
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col])
        except Exception:
            pass
    return df

def compute_stft_power(audio, sr, n_fft=FFT_N, hop=HOP):
    f, t, Zxx = scipy_stft(audio, fs=sr, nperseg=n_fft, noverlap=n_fft - hop,
                            window='hann', boundary='zeros')
    power = np.abs(Zxx) ** 2   # shape: (freqs, time)
    return f, t, power

def hf_mid_mask(freqs):
    return (freqs >= 4000) & (freqs < 8000)

def hf_air_mask(freqs):
    return freqs >= 8000

def hf_all_mask(freqs):
    return freqs >= 4000

def find_tonal_bins(ref_power, freqs, hf_mask, peak_prominence_db=6.0, smooth_hz=200):
    """
    Identify 'tonal' (harmonic-peak) bins vs inter-harmonic noise-like bins.
    Uses time-averaged reference spectrum. A bin is tonal if it stands
    peak_prominence_db above its local median (computed over smooth_hz neighborhood).
    """
    mean_power = ref_power[hf_mask].mean(axis=1)  # average over time -> (hf_bins,)
    mean_power_db = 10 * np.log10(np.maximum(mean_power, 1e-12))

    bin_hz = freqs[1] - freqs[0]
    half_width = max(1, int(round(smooth_hz / bin_hz / 2)))

    # Local median (noise floor estimate) using max_filter trick: use median of local window
    # For simplicity, compute local running minimum to approximate the noise floor
    local_floor_db = np.array([
        np.median(mean_power_db[max(0, i - half_width): i + half_width + 1])
        for i in range(len(mean_power_db))
    ])
    prominence = mean_power_db - local_floor_db
    tonal = prominence >= peak_prominence_db
    return tonal, prominence

def rms_db(power_slice):
    """Mean power in a frequency mask, in dB, over time."""
    mean_pwr = power_slice.mean(axis=0)  # (time,)
    return 10 * np.log10(np.maximum(mean_pwr, 1e-12))

def positive_delta(series):
    """One-frame positive deltas."""
    d = np.diff(series)
    return np.maximum(d, 0.0)

def main():
    print("Stage 12 Diagnostic: HH001a HF noise-bed modulation analysis")
    print("=" * 70)

    sr_ref, ref_audio = load_wav_mono(REF_WAV)
    sr_s10, s10e_audio = load_wav_mono(S10E_WAV)
    sr_s11, s11a_audio = load_wav_mono(S11A_WAV)

    assert sr_ref == sr_s10 == sr_s11, "Sample rate mismatch"
    sr = sr_ref
    print(f"Sample rate: {sr} Hz, audio lengths: ref={len(ref_audio)/sr:.2f}s "
          f"s10e={len(s10e_audio)/sr:.2f}s s11a={len(s11a_audio)/sr:.2f}s")

    # Pad all to same length
    maxlen = max(len(ref_audio), len(s10e_audio), len(s11a_audio))
    ref_audio = np.pad(ref_audio, (0, maxlen - len(ref_audio)))
    s10e_audio = np.pad(s10e_audio, (0, maxlen - len(s10e_audio)))
    s11a_audio = np.pad(s11a_audio, (0, maxlen - len(s11a_audio)))

    freqs, times, ref_pwr  = compute_stft_power(ref_audio,  sr)
    _,     _,     s10e_pwr = compute_stft_power(s10e_audio, sr)
    _,     _,     s11a_pwr = compute_stft_power(s11a_audio, sr)

    # Focus on problem region
    t_mask = (times >= PROBLEM_START) & (times <= PROBLEM_END)
    t_prob = times[t_mask]

    hf_mask  = hf_all_mask(freqs)
    mid_mask = hf_mid_mask(freqs)
    air_mask = hf_air_mask(freqs)

    print(f"\nAnalysis region: {PROBLEM_START:.1f}-{PROBLEM_END:.1f}s "
          f"({t_mask.sum()} STFT frames, {len(freqs[hf_mask])} HF bins)")
    print(f"  HfMid bins (4-8kHz): {mid_mask.sum()}, HfAir bins (8kHz+): {air_mask.sum()}")

    # === 1. Tonal vs inter-harmonic bin separation ===
    tonal_in_hf, prominence = find_tonal_bins(ref_pwr, freqs, hf_mask, peak_prominence_db=6.0)
    tonal_bin_count = tonal_in_hf.sum()
    inter_bin_count = (~tonal_in_hf).sum()
    print(f"\nBin separation (reference spectrum, 6 dB prominence):")
    print(f"  Tonal (harmonic-peak) bins: {tonal_bin_count}")
    print(f"  Inter-harmonic noise-like bins: {inter_bin_count}")
    if tonal_bin_count > 0:
        hf_freqs = freqs[hf_mask]
        tonal_hz = hf_freqs[tonal_in_hf]
        print(f"  Tonal bin centers (first 20): {tonal_hz[:20].round(0).tolist()} Hz")

    # Expand masks: full-freqs tonal/inter masks for slicing power arrays
    tonal_full = np.zeros(len(freqs), dtype=bool)
    inter_full = np.zeros(len(freqs), dtype=bool)
    tonal_full[hf_mask] = tonal_in_hf
    inter_full[hf_mask] = ~tonal_in_hf

    # === 2. Per-group energy time series in problem region ===
    ref_tonal_db  = rms_db(ref_pwr[tonal_full][:, t_mask])
    s10_tonal_db  = rms_db(s10e_pwr[tonal_full][:, t_mask])
    s11_tonal_db  = rms_db(s11a_pwr[tonal_full][:, t_mask])

    ref_inter_db  = rms_db(ref_pwr[inter_full][:, t_mask])
    s10_inter_db  = rms_db(s10e_pwr[inter_full][:, t_mask])
    s11_inter_db  = rms_db(s11a_pwr[inter_full][:, t_mask])

    ref_hf_db     = rms_db(ref_pwr[hf_mask][:, t_mask])
    s10_hf_db     = rms_db(s10e_pwr[hf_mask][:, t_mask])
    s11_hf_db     = rms_db(s11a_pwr[hf_mask][:, t_mask])

    # === 3. Inter-harmonic modulation depth ===
    def modulation_depth(series_db):
        return series_db.max() - series_db.min()

    ref_inter_mod  = modulation_depth(ref_inter_db)
    s10_inter_mod  = modulation_depth(s10_inter_db)
    s11_inter_mod  = modulation_depth(s11_inter_db)

    ref_tonal_mod  = modulation_depth(ref_tonal_db)
    s10_tonal_mod  = modulation_depth(s10_tonal_db)
    s11_tonal_mod  = modulation_depth(s11_tonal_db)

    print(f"\nInter-harmonic energy modulation depth (3.0-5.5s, peak-to-trough in dB):")
    print(f"  Reference:  {ref_inter_mod:.2f} dB (baseline noise floor breath)")
    print(f"  Stage 10E:  {s10_inter_mod:.2f} dB")
    print(f"  Stage 11A:  {s11_inter_mod:.2f} dB")
    print(f"\nTonal energy modulation depth (3.0-5.5s):")
    print(f"  Reference:  {ref_tonal_mod:.2f} dB")
    print(f"  Stage 10E:  {s10_tonal_mod:.2f} dB")
    print(f"  Stage 11A:  {s11_tonal_mod:.2f} dB")
    print(f"\nTotal HF energy modulation depth (3.0-5.5s):")
    print(f"  Reference:  {modulation_depth(ref_hf_db):.2f} dB")
    print(f"  Stage 10E:  {modulation_depth(s10_hf_db):.2f} dB")
    print(f"  Stage 11A:  {modulation_depth(s11_hf_db):.2f} dB")

    # === 4. Correlation: inter-harmonic energy vs tonal energy ===
    def pearson(a, b):
        a = a - a.mean(); b = b - b.mean()
        denom = np.std(a) * np.std(b)
        return (a * b).mean() / denom if denom > 0 else 0.0

    corr_ref  = pearson(ref_inter_db, ref_tonal_db)
    corr_s10  = pearson(s10_inter_db, s10_tonal_db)
    corr_s11  = pearson(s11_inter_db, s11_tonal_db)
    print(f"\nPearson correlation: inter-harmonic energy vs tonal energy (3.0-5.5s):")
    print(f"  Reference:  {corr_ref:.3f}  (if high: hiss follows harmonic rhythm in original)")
    print(f"  Stage 10E:  {corr_s10:.3f}")
    print(f"  Stage 11A:  {corr_s11:.3f}")

    # === 5. Load telemetry ===
    tel10 = load_telemetry(TEL_S10E)
    tel11 = load_telemetry(TEL_S11A)

    t10_mask = (tel10['time_sec'] >= PROBLEM_START) & (tel10['time_sec'] <= PROBLEM_END)
    t11_mask = (tel11['time_sec'] >= PROBLEM_START) & (tel11['time_sec'] <= PROBLEM_END)
    tel10_prob = tel10[t10_mask].copy().reset_index(drop=True)
    tel11_prob = tel11[t11_mask].copy().reset_index(drop=True)

    # === 6. Level-match analysis ===
    lmg10 = tel10_prob['level_match_gain'].values
    lmg11 = tel11_prob['level_match_gain'].values
    pre10 = tel10_prob['pre_levelmatch_rms'].values
    pre11 = tel11_prob['pre_levelmatch_rms'].values
    post10 = tel10_prob['post_levelmatch_rms'].values
    post11 = tel11_prob['post_levelmatch_rms'].values
    hf_gain10 = tel10_prob['v2_mean_gain_hf_air'].values
    hf_gain11 = tel11_prob['v2_mean_gain_hf_air'].values

    def safe_db(v):
        return 20 * np.log10(np.maximum(v, 1e-8))

    lmg10_db   = safe_db(lmg10)
    lmg11_db   = safe_db(lmg11)
    pre10_db   = safe_db(pre10)
    pre11_db   = safe_db(pre11)
    post10_db  = safe_db(post10)
    post11_db  = safe_db(post11)
    hfg10_db   = safe_db(hf_gain10)
    hfg11_db   = safe_db(hf_gain11)

    print(f"\nLevel-match gain (3.0-5.5s) [dB]:")
    print(f"  Stage 10E:  mean={lmg10_db.mean():.2f}  std={lmg10_db.std():.2f}  "
          f"min={lmg10_db.min():.2f}  max={lmg10_db.max():.2f}  "
          f"range={lmg10_db.max()-lmg10_db.min():.2f}")
    print(f"  Stage 11A:  mean={lmg11_db.mean():.2f}  std={lmg11_db.std():.2f}  "
          f"min={lmg11_db.min():.2f}  max={lmg11_db.max():.2f}  "
          f"range={lmg11_db.max()-lmg11_db.min():.2f}")

    print(f"\nPre-levelmatch RMS (3.0-5.5s) [dB]:")
    print(f"  Stage 10E:  mean={pre10_db.mean():.2f}  std={pre10_db.std():.2f}  "
          f"range={pre10_db.max()-pre10_db.min():.2f}")
    print(f"  Stage 11A:  mean={pre11_db.mean():.2f}  std={pre11_db.std():.2f}  "
          f"range={pre11_db.max()-pre11_db.min():.2f}")

    print(f"\nPost-levelmatch RMS (3.0-5.5s) [dB]:")
    print(f"  Stage 10E:  mean={post10_db.mean():.2f}  std={post10_db.std():.2f}  "
          f"range={post10_db.max()-post10_db.min():.2f}")
    print(f"  Stage 11A:  mean={post11_db.mean():.2f}  std={post11_db.std():.2f}  "
          f"range={post11_db.max()-post11_db.min():.2f}")

    print(f"\nHF Air gain (3.0-5.5s) [dB]:")
    print(f"  Stage 10E:  mean={hfg10_db.mean():.2f}  std={hfg10_db.std():.2f}  "
          f"range={hfg10_db.max()-hfg10_db.min():.2f}")
    print(f"  Stage 11A:  mean={hfg11_db.mean():.2f}  std={hfg11_db.std():.2f}  "
          f"range={hfg11_db.max()-hfg11_db.min():.2f}")

    # Correlation: LMG vs HF gain (anticorrelation expected if LM compensates HF suppression)
    corr_lmg_hfg10 = pearson(lmg10_db, hfg10_db)
    corr_lmg_hfg11 = pearson(lmg11_db, hfg11_db)
    corr_lmg_pre10 = pearson(lmg10_db, pre10_db)
    corr_lmg_pre11 = pearson(lmg11_db, pre11_db)

    print(f"\nCorrelation: level_match_gain vs HF gain (anticorrelation = LM compensates):")
    print(f"  Stage 10E:  {corr_lmg_hfg10:.3f}")
    print(f"  Stage 11A:  {corr_lmg_hfg11:.3f}")
    print(f"\nCorrelation: level_match_gain vs pre_levelmatch_rms:")
    print(f"  Stage 10E:  {corr_lmg_pre10:.3f}  (negative = LM up when output power down)")
    print(f"  Stage 11A:  {corr_lmg_pre11:.3f}")

    # === 7. Modulation that survived Stage 11A penalty ===
    # What drove post_levelmatch_rms jumps?
    # Decompose: post_lm is approximately level_match_gain * pre_lm
    # Positive jumps in post_lm come from jumps in pre_lm and/or LMG
    # Estimate contributions:
    #   d_post = d_pre + d_lmg  (in dB, approximately)
    d_pre10 = np.diff(pre10_db)
    d_pre11 = np.diff(pre11_db)
    d_lmg10 = np.diff(lmg10_db)
    d_lmg11 = np.diff(lmg11_db)
    d_post10 = np.diff(post10_db)
    d_post11 = np.diff(post11_db)

    pos10_pre  = d_pre10[d_pre10 > 0]
    pos11_pre  = d_pre11[d_pre11 > 0]
    pos10_lmg  = d_lmg10[d_lmg10 > 0]
    pos11_lmg  = d_lmg11[d_lmg11 > 0]
    pos10_post = d_post10[d_post10 > 0]
    pos11_post = d_post11[d_post11 > 0]

    print(f"\nPositive frame-to-frame jumps in problem region:")
    print(f"  pre_levelmatch_rms:")
    print(f"    S10E: count={len(pos10_pre)} mean={pos10_pre.mean():.3f} "
          f"p95={np.percentile(pos10_pre,95):.3f} max={pos10_pre.max():.3f} dB")
    print(f"    S11A: count={len(pos11_pre)} mean={pos11_pre.mean():.3f} "
          f"p95={np.percentile(pos11_pre,95):.3f} max={pos11_pre.max():.3f} dB")
    print(f"  level_match_gain:")
    print(f"    S10E: count={len(pos10_lmg)} mean={pos10_lmg.mean():.3f} "
          f"p95={np.percentile(pos10_lmg,95):.3f} max={pos10_lmg.max():.3f} dB")
    print(f"    S11A: count={len(pos11_lmg)} mean={pos11_lmg.mean():.3f} "
          f"p95={np.percentile(pos11_lmg,95):.3f} max={pos11_lmg.max():.3f} dB")
    print(f"  post_levelmatch_rms:")
    print(f"    S10E: count={len(pos10_post)} mean={pos10_post.mean():.3f} "
          f"p95={np.percentile(pos10_post,95):.3f} max={pos10_post.max():.3f} dB")
    print(f"    S11A: count={len(pos11_post)} mean={pos11_post.mean():.3f} "
          f"p95={np.percentile(pos11_post,95):.3f} max={pos11_post.max():.3f} dB")

    # Also check dry path
    dry10 = tel10_prob['v2_dry_path_rms'].values
    dry11 = tel11_prob['v2_dry_path_rms'].values
    dry10_db = safe_db(dry10)
    dry11_db = safe_db(dry11)
    print(f"\nDry path RMS (3.0-5.5s) [dB]:")
    print(f"  Stage 10E:  mean={dry10_db.mean():.2f}  std={dry10_db.std():.2f}  "
          f"range={dry10_db.max()-dry10_db.min():.2f}")
    print(f"  Stage 11A:  mean={dry11_db.mean():.2f}  std={dry11_db.std():.2f}  "
          f"range={dry11_db.max()-dry11_db.min():.2f}")

    # Correlation: dry path RMS vs tonal STFT energy (does dry follow harmonics?)
    # Need to align telemetry time with STFT time
    tel10_times = tel10_prob['time_sec'].values
    dry10_interp = np.interp(t_prob, tel10_times, dry10_db)
    corr_dry_tonal_s10 = pearson(dry10_interp, s10_tonal_db)
    corr_dry_inter_s10 = pearson(dry10_interp, s10_inter_db)
    tel11_times = tel11_prob['time_sec'].values
    dry11_interp = np.interp(t_prob, tel11_times, dry11_db)
    corr_dry_tonal_s11 = pearson(dry11_interp, s11_tonal_db)
    corr_dry_inter_s11 = pearson(dry11_interp, s11_inter_db)

    print(f"\nCorrelation: dry_path_rms vs tonal STFT energy (does dry follow harmonics?):")
    print(f"  Stage 10E:  {corr_dry_tonal_s10:.3f}")
    print(f"  Stage 11A:  {corr_dry_tonal_s11:.3f}")
    print(f"Correlation: dry_path_rms vs inter-harmonic STFT energy (dry drives noise bed?):")
    print(f"  Stage 10E:  {corr_dry_inter_s10:.3f}")
    print(f"  Stage 11A:  {corr_dry_inter_s11:.3f}")

    # === 8. Check if event_aware_penalty reduced inter-harmonic differently from tonal ===
    if 'v2_event_aware_penalty_fraction' in tel11.columns:
        pen11 = tel11_prob['v2_event_aware_penalty_fraction'].values
        corr_pen_inter = pearson(pen11, np.interp(tel11_times, t_prob, s11_inter_db))
        corr_pen_tonal = pearson(pen11, np.interp(tel11_times, t_prob, s11_tonal_db))
        pen_active_frac = (pen11 > 0.5).mean()
        print(f"\nStage 11A event_aware_penalty_fraction (3.0-5.5s):")
        print(f"  Active (>0.5) fraction: {pen_active_frac:.3f}")
        print(f"  Correlation vs inter-harmonic energy: {corr_pen_inter:.3f}")
        print(f"  Correlation vs tonal energy:          {corr_pen_tonal:.3f}")

    # === 9. Main hypothesis test ===
    print("\n" + "=" * 70)
    print("HYPOTHESIS ASSESSMENT")
    print("=" * 70)

    h1_score = s11_inter_mod / (s10_inter_mod + 1e-6)
    h2_score = (lmg11_db.std()) / (lmg10_db.std() + 1e-6)
    h3_score = abs(corr_lmg_hfg11)

    print(f"\nH1: Inter-harmonic noise modulation (does it survive Stage 11A?)")
    print(f"    Inter-harmonic energy range: S10E={s10_inter_mod:.2f} dB -> S11A={s11_inter_mod:.2f} dB")
    print(f"    S11A/S10E ratio: {h1_score:.2f}  (1.0=unchanged, <0.5=halved)")
    if s11_inter_mod > 0.7 * s10_inter_mod:
        print(f"    VERDICT: inter-harmonic modulation LARGELY UNCHANGED by Stage 11A ceiling")
        print(f"    -> HF inter-harmonic noise follows harmonic envelope, not mean HF gain")
    elif s11_inter_mod > 0.4 * s10_inter_mod:
        print(f"    VERDICT: inter-harmonic modulation PARTIALLY reduced")
    else:
        print(f"    VERDICT: inter-harmonic modulation STRONGLY reduced")

    print(f"\nH2: Level-match compensation amplifies residual modulation?")
    print(f"    LMG range:  S10E={lmg10_db.max()-lmg10_db.min():.2f} dB  "
          f"S11A={lmg11_db.max()-lmg11_db.min():.2f} dB")
    print(f"    LMG-vs-HFgain corr:  S10E={corr_lmg_hfg10:.3f}  S11A={corr_lmg_hfg11:.3f}")
    if abs(corr_lmg_hfg11) > 0.5:
        print(f"    VERDICT: level_match_gain is moderately anticorrelated with HF gain")
        print(f"    -> LM partially compensates HF suppression, preventing full output reduction")
    else:
        print(f"    VERDICT: LM correlation with HF gain is weak (LM not the primary driver)")

    print(f"\nH3: Dry-path harmonic envelope leakthrough?")
    print(f"    dry-vs-tonal corr:  S10E={corr_dry_tonal_s10:.3f}  S11A={corr_dry_tonal_s11:.3f}")
    print(f"    dry-vs-inter corr:  S10E={corr_dry_inter_s10:.3f}  S11A={corr_dry_inter_s11:.3f}")
    if abs(corr_dry_inter_s11) > 0.5:
        print(f"    VERDICT: dry path RMS correlates with inter-harmonic output -> dry carries "
              f"residual hiss envelope through wet/dry mix")
    else:
        print(f"    VERDICT: dry-path leakthrough is not the dominant inter-harmonic driver")

    # === 10. Plots ===
    print("\nGenerating plots...")
    fig, axes = plt.subplots(5, 1, figsize=(14, 18), sharex=False)

    # Plot 1: Inter-harmonic energy over time
    ax = axes[0]
    ax.plot(t_prob, ref_inter_db, 'k-', alpha=0.4, label='Reference', linewidth=0.8)
    ax.plot(t_prob, s10_inter_db, 'b-', alpha=0.7, label='Stage 10E', linewidth=1.0)
    ax.plot(t_prob, s11_inter_db, 'r-', alpha=0.7, label='Stage 11A', linewidth=1.0)
    ax.set_title('Inter-harmonic (noise-like) HF energy [4kHz+] over time', fontsize=10)
    ax.set_ylabel('Mean power (dB)')
    ax.legend(fontsize=8)
    ax.set_xlim(PROBLEM_START, PROBLEM_END)
    ax.grid(True, alpha=0.3)

    # Plot 2: Tonal energy over time
    ax = axes[1]
    ax.plot(t_prob, ref_tonal_db, 'k-', alpha=0.4, label='Reference', linewidth=0.8)
    ax.plot(t_prob, s10_tonal_db, 'b-', alpha=0.7, label='Stage 10E', linewidth=1.0)
    ax.plot(t_prob, s11_tonal_db, 'r-', alpha=0.7, label='Stage 11A', linewidth=1.0)
    ax.set_title('Tonal (harmonic-peak) HF energy over time', fontsize=10)
    ax.set_ylabel('Mean power (dB)')
    ax.legend(fontsize=8)
    ax.set_xlim(PROBLEM_START, PROBLEM_END)
    ax.grid(True, alpha=0.3)

    # Plot 3: Level-match gain over time (from telemetry)
    ax = axes[2]
    ax.plot(tel10_prob['time_sec'], lmg10_db, 'b-', alpha=0.8, label='Stage 10E LMG', linewidth=1.0)
    ax.plot(tel11_prob['time_sec'], lmg11_db, 'r-', alpha=0.8, label='Stage 11A LMG', linewidth=1.0)
    ax.set_title('Level-match gain over time', fontsize=10)
    ax.set_ylabel('level_match_gain (dB)')
    ax.legend(fontsize=8)
    ax.set_xlim(PROBLEM_START, PROBLEM_END)
    ax.grid(True, alpha=0.3)

    # Plot 4: Pre- and post-levelmatch RMS
    ax = axes[3]
    ax.plot(tel10_prob['time_sec'], pre10_db, 'b--', alpha=0.6, label='S10E pre-LM', linewidth=0.9)
    ax.plot(tel10_prob['time_sec'], post10_db, 'b-', alpha=0.8, label='S10E post-LM', linewidth=1.0)
    ax.plot(tel11_prob['time_sec'], pre11_db, 'r--', alpha=0.6, label='S11A pre-LM', linewidth=0.9)
    ax.plot(tel11_prob['time_sec'], post11_db, 'r-', alpha=0.8, label='S11A post-LM', linewidth=1.0)
    ax.set_title('Pre / post level-match RMS', fontsize=10)
    ax.set_ylabel('RMS (dB)')
    ax.legend(fontsize=8)
    ax.set_xlim(PROBLEM_START, PROBLEM_END)
    ax.grid(True, alpha=0.3)

    # Plot 5: HF Air mean gain + event aware penalty fraction
    ax = axes[4]
    ax.plot(tel10_prob['time_sec'], hfg10_db, 'b-', alpha=0.8, label='S10E HF air gain', linewidth=1.0)
    ax.plot(tel11_prob['time_sec'], hfg11_db, 'r-', alpha=0.8, label='S11A HF air gain', linewidth=1.0)
    if 'v2_event_aware_penalty_fraction' in tel11.columns:
        ax2 = ax.twinx()
        ax2.fill_between(tel11_prob['time_sec'], 0, pen11, alpha=0.2, color='orange', label='S11A penalty frac')
        ax2.set_ylabel('Penalty fraction', color='orange', fontsize=8)
        ax2.set_ylim(0, 1.5)
    ax.set_title('HF Air mean gain + Stage 11A penalty fraction', fontsize=10)
    ax.set_ylabel('Mean gain (dB)')
    ax.legend(fontsize=8, loc='upper left')
    ax.set_xlim(PROBLEM_START, PROBLEM_END)
    ax.set_xlabel('Time (s)')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(REPORT_DIR, 'stage12_diagnostic_hf_energy_timeseries.png')
    plt.savefig(plot_path, dpi=130, bbox_inches='tight')
    print(f"  Saved: {plot_path}")
    plt.close()

    # Plot 2: Spectral comparison (mean spectrum in problem region)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    hf_bins = np.where(hf_mask)[0]
    hf_freqs = freqs[hf_mask]

    ref_mean_spec  = ref_pwr[hf_mask][:, t_mask].mean(axis=1)
    s10_mean_spec  = s10e_pwr[hf_mask][:, t_mask].mean(axis=1)
    s11_mean_spec  = s11a_pwr[hf_mask][:, t_mask].mean(axis=1)

    ref_spec_db = 10 * np.log10(np.maximum(ref_mean_spec, 1e-12))
    s10_spec_db = 10 * np.log10(np.maximum(s10_mean_spec, 1e-12))
    s11_spec_db = 10 * np.log10(np.maximum(s11_mean_spec, 1e-12))

    ax = axes[0]
    ax.plot(hf_freqs / 1000, ref_spec_db, 'k-', alpha=0.5, label='Reference', linewidth=0.9)
    ax.plot(hf_freqs / 1000, s10_spec_db, 'b-', alpha=0.7, label='Stage 10E', linewidth=1.0)
    ax.plot(hf_freqs / 1000, s11_spec_db, 'r-', alpha=0.7, label='Stage 11A', linewidth=1.0)
    tonal_hz2 = hf_freqs[tonal_in_hf]
    for fq in tonal_hz2:
        ax.axvline(fq / 1000, color='green', alpha=0.15, linewidth=0.5)
    ax.set_title(f'Mean HF spectrum (3.0-5.5s)\nGreen lines = tonal bins', fontsize=10)
    ax.set_xlabel('Frequency (kHz)')
    ax.set_ylabel('Power (dB)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(hf_freqs / 1000, s10_spec_db - ref_spec_db, 'b-', alpha=0.8,
            label='S10E - Reference', linewidth=1.0)
    ax.plot(hf_freqs / 1000, s11_spec_db - ref_spec_db, 'r-', alpha=0.8,
            label='S11A - Reference', linewidth=1.0)
    ax.plot(hf_freqs / 1000, s11_spec_db - s10_spec_db, 'g-', alpha=0.8,
            label='S11A - S10E', linewidth=1.0)
    ax.axhline(0, color='k', linewidth=0.5, linestyle='--')
    ax.set_title('Spectral suppression relative to reference/S10E', fontsize=10)
    ax.set_xlabel('Frequency (kHz)')
    ax.set_ylabel('Gain difference (dB)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path2 = os.path.join(REPORT_DIR, 'stage12_diagnostic_mean_spectrum.png')
    plt.savefig(plot_path2, dpi=130, bbox_inches='tight')
    print(f"  Saved: {plot_path2}")
    plt.close()

    # === Final summary ===
    print("\n" + "=" * 70)
    print("SUMMARY FOR REPORT")
    print("=" * 70)
    print(f"""
Inter-harmonic modulation depth (3.0-5.5s, peak-to-trough dB):
  Reference: {ref_inter_mod:.2f} dB
  Stage 10E: {s10_inter_mod:.2f} dB
  Stage 11A: {s11_inter_mod:.2f} dB
  S11A/S10E ratio: {h1_score:.2f}

Tonal modulation depth:
  Reference: {ref_tonal_mod:.2f} dB
  Stage 10E: {s10_tonal_mod:.2f} dB
  Stage 11A: {s11_tonal_mod:.2f} dB

Level-match gain range (dB):
  Stage 10E: {lmg10_db.max()-lmg10_db.min():.2f} dB
  Stage 11A: {lmg11_db.max()-lmg11_db.min():.2f} dB
  LMG-vs-HFgain correlation: S10E={corr_lmg_hfg10:.3f}, S11A={corr_lmg_hfg11:.3f}

Post-levelmatch RMS range:
  Stage 10E: {post10_db.max()-post10_db.min():.2f} dB
  Stage 11A: {post11_db.max()-post11_db.min():.2f} dB

Key correlations:
  inter-harmonic vs tonal:   S10E={corr_s10:.3f}, S11A={corr_s11:.3f}
  dry vs inter-harmonic:     S10E={corr_dry_inter_s10:.3f}, S11A={corr_dry_inter_s11:.3f}
  dry vs tonal:              S10E={corr_dry_tonal_s10:.3f}, S11A={corr_dry_tonal_s11:.3f}
""")

if __name__ == '__main__':
    main()
