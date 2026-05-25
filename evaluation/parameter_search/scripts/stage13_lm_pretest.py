"""
Stage 13 pretest: Level-Match isolation experiment.

Starting from the existing round_20 (Stage 11A) render, we reconstruct what
the output would sound like with level-match disabled (unity = 1.0) or frozen
at its mean value. This requires no DSP code change or new renderer build.

Method: the render's per-block LMG ramp is recorded in telemetry. We divide
each block of the rendered audio by the same ramp to recover the pre-LM signal.

Outputs (in round_20 renders dir):
  hisssafe_wet088_hbg_m20_nolm.wav    -- LMG undone, output at natural pre-LM level
  hisssafe_wet088_hbg_m20_fixedlm.wav -- LMG frozen at mean, level-matched at constant gain

Prints metrics table + diagnostic for perceptual attribution.
"""

import sys
import os
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import stft as scipy_stft
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

ROOT = os.path.join(os.path.dirname(__file__), '..', '..', '..')

RENDERS_DIR = os.path.join(ROOT,
    'evaluation/round_20_hisssafe_event_aware_ceiling/renders/'
    'HH001a_guitar_harmonics_with_hiss_part01')
S11A_WAV  = os.path.join(RENDERS_DIR, 'hisssafe_wet088_hbg_m20.wav')
NOLM_WAV  = os.path.join(RENDERS_DIR, 'hisssafe_wet088_hbg_m20_nolm.wav')
FIXEDLM_WAV = os.path.join(RENDERS_DIR, 'hisssafe_wet088_hbg_m20_fixedlm.wav')

TEL_S11A = os.path.join(ROOT,
    'evaluation/round_20_hisssafe_event_aware_ceiling/telemetry/'
    'HH001a_guitar_harmonics_with_hiss_part01/hisssafe_wet088_hbg_m20.csv')
REF_WAV = os.path.join(ROOT,
    'evaluation/round_01_freesound/01_sources_curated/'
    'HH001a_guitar_harmonics_with_hiss_part01/reference.wav')

REPORT_DIR = os.path.join(ROOT, 'evaluation/parameter_search/reports')

BLOCK_SIZE  = 512    # renderer default; matches offline_renderer.cpp
PROBLEM_START = 2.8
PROBLEM_END   = 5.6
FFT_N = 1024
HOP   = 256

# ── helpers ──────────────────────────────────────────────────────────────────

def load_wav_mono(path):
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if data.dtype in (np.int16, np.int32):
        data = data.astype(np.float64) / np.iinfo(data.dtype).max
    else:
        data = data.astype(np.float64)
    return sr, data

def load_wav_stereo(path):
    sr, data = wavfile.read(path)
    if data.ndim == 1:
        data = np.stack([data, data], axis=1)
    if data.dtype in (np.int16, np.int32):
        data = data.astype(np.float64) / np.iinfo(data.dtype).max
    else:
        data = data.astype(np.float64)
    return sr, data

def write_wav(path, sr, data_float64):
    clipped = np.clip(data_float64, -1.0, 1.0)
    out = (clipped * 32767).astype(np.int16)
    wavfile.write(path, sr, out)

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
            v = line.split(',')
            if len(v) == len(header):
                rows.append(v)
    df = pd.DataFrame(rows, columns=header)
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col])
        except Exception:
            pass
    return df

def compute_stft_hf_energy(audio, sr, start_t, end_t, fft_n=FFT_N, hop=HOP):
    f, t, Zxx = scipy_stft(audio, fs=sr, nperseg=fft_n, noverlap=fft_n - hop,
                            window='hann', boundary='zeros')
    pwr = np.abs(Zxx) ** 2
    hf_mask = f >= 4000
    t_mask = (t >= start_t) & (t <= end_t)
    hf_energy_t = pwr[hf_mask][:, t_mask].mean(axis=0)
    hf_db = 10 * np.log10(np.maximum(hf_energy_t, 1e-12))
    return t[t_mask], hf_db

def rms_db_signal(audio):
    rms = np.sqrt(np.mean(audio ** 2))
    return 20 * np.log10(max(rms, 1e-10))

def modulation_depth(series_db):
    return series_db.max() - series_db.min()

def pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    denom = np.std(a) * np.std(b)
    return float((a * b).mean() / denom) if denom > 0 else 0.0

# ── reconstruct LMG envelope ──────────────────────────────────────────────────

def build_lmg_envelope(tel, num_samples, sr, block_size):
    """
    Reconstruct the per-sample LMG ramp that was applied during rendering.
    Each telemetry row at time_sec t_b corresponds to block starting at
    round(t_b * sr). level_match_gain[b] is the endGain of that block.
    The startGain of block b is the endGain of block b-1 (initial = 1.0).

    Returns float64 array of length num_samples.
    """
    # Build ordered list of (block_index, end_gain)
    lmg_values = tel['level_match_gain'].values.astype(np.float64)
    time_vals   = tel['time_sec'].values

    # Map each telemetry row to the block index it was logged for.
    # The renderer logs at offset = b * block_size, so block_index = round(t * sr / block_size)
    n_blocks = int(np.ceil(num_samples / block_size))
    block_end_gain = np.ones(n_blocks, dtype=np.float64)

    for row_idx, t in enumerate(time_vals):
        b = int(round(t * sr / block_size))
        if 0 <= b < n_blocks:
            block_end_gain[b] = float(lmg_values[row_idx])

    # Build per-sample LMG (ramp within each block)
    envelope = np.ones(num_samples, dtype=np.float64)
    prev_gain = 1.0  # initial levelMatchGain in prepareToPlay
    for b in range(n_blocks):
        start = b * block_size
        end   = min((b + 1) * block_size, num_samples)
        blen  = end - start
        if blen <= 0:
            break
        start_gain = prev_gain
        end_gain   = block_end_gain[b]
        # Linear ramp within block, matching buffer.applyGainRamp behavior
        ramp = np.linspace(start_gain, end_gain, blen)
        envelope[start:end] = ramp
        prev_gain = end_gain

    return envelope, block_end_gain

# ── main ──────────────────────────────────────────────────────────────────────

def main():
    print("Stage 13 Pretest: Level-Match Isolation")
    print("=" * 70)

    sr, s11a_stereo = load_wav_stereo(S11A_WAV)
    sr_ref, ref_mono = load_wav_mono(REF_WAV)
    tel = load_telemetry(TEL_S11A)

    num_samples = s11a_stereo.shape[0]
    print(f"Audio: {sr} Hz, {num_samples} samples ({num_samples/sr:.3f}s), stereo")

    # Build per-sample LMG envelope
    envelope, block_end_gain = build_lmg_envelope(tel, num_samples, sr, BLOCK_SIZE)
    print(f"LMG envelope: min={envelope.min():.4f} max={envelope.max():.4f} "
          f"mean={envelope.mean():.4f} range_dB={20*np.log10(envelope.max()/max(envelope.min(),1e-8)):.2f}")

    # --- Version 1: no LM (divide by envelope, recovering pre-LM signal) ---
    safe_env = np.maximum(envelope, 0.05)  # avoid division by near-zero
    s11a_nolm = s11a_stereo / safe_env[:, None]

    # --- Version 2: fixed LM at mean (divide envelope, multiply by mean) ---
    mean_lmg = float(np.mean(block_end_gain))
    s11a_fixedlm = s11a_stereo / safe_env[:, None] * mean_lmg

    # Loudness normalization for fair listening comparison:
    # normalize all three to same overall RMS so level doesn't skew perception
    s11a_mono    = s11a_stereo.mean(axis=1)
    nolm_mono    = s11a_nolm.mean(axis=1)
    fixedlm_mono = s11a_fixedlm.mean(axis=1)

    rms_s11a    = np.sqrt(np.mean(s11a_mono    ** 2))
    rms_nolm    = np.sqrt(np.mean(nolm_mono    ** 2))
    rms_fixedlm = np.sqrt(np.mean(fixedlm_mono ** 2))

    # Apply global gain to nolm/fixedlm to match s11a overall RMS
    nolm_norm    = s11a_nolm    * (rms_s11a / max(rms_nolm,    1e-10))
    fixedlm_norm = s11a_fixedlm * (rms_s11a / max(rms_fixedlm, 1e-10))

    print(f"Global RMS normalization applied:")
    print(f"  s11a:    {rms_db_signal(s11a_mono):.2f} dB (reference)")
    print(f"  no_lm:   {rms_db_signal(nolm_mono):.2f} dB -> after norm: "
          f"{rms_db_signal((nolm_norm.mean(axis=1))):.2f} dB")
    print(f"  fixedlm: {rms_db_signal(fixedlm_mono):.2f} dB -> after norm: "
          f"{rms_db_signal((fixedlm_norm.mean(axis=1))):.2f} dB")

    # Write WAVs
    write_wav(NOLM_WAV,    sr, nolm_norm.mean(axis=1))
    write_wav(FIXEDLM_WAV, sr, fixedlm_norm.mean(axis=1))
    print(f"\nWrote: {NOLM_WAV}")
    print(f"Wrote: {FIXEDLM_WAV}")

    # === STFT HF energy comparison ===
    print("\n--- HF energy modulation analysis (3.0-5.5s) ---")

    t_s11a, hf_s11a = compute_stft_hf_energy(s11a_mono,           sr, PROBLEM_START, PROBLEM_END)
    _, hf_nolm       = compute_stft_hf_energy(nolm_norm.mean(axis=1),    sr, PROBLEM_START, PROBLEM_END)
    _, hf_fixedlm    = compute_stft_hf_energy(fixedlm_norm.mean(axis=1), sr, PROBLEM_START, PROBLEM_END)
    _, hf_ref        = compute_stft_hf_energy(np.pad(ref_mono, (0, max(0, len(s11a_mono)-len(ref_mono)))),
                                              sr_ref, PROBLEM_START, PROBLEM_END)

    mod_s11a    = modulation_depth(hf_s11a)
    mod_nolm    = modulation_depth(hf_nolm)
    mod_fixedlm = modulation_depth(hf_fixedlm)
    mod_ref     = modulation_depth(hf_ref)

    print(f"\nHF energy range (peak-to-trough dB) in 3.0-5.5s:")
    print(f"  Reference:         {mod_ref:.2f} dB (natural, no processing)")
    print(f"  Stage 11A (round_20): {mod_s11a:.2f} dB  (level-match applied)")
    print(f"  No LM (norm):      {mod_nolm:.2f} dB  (LM undone, level-normalized)")
    print(f"  Fixed LM (norm):   {mod_fixedlm:.2f} dB  (LM frozen at mean, level-normalized)")

    # === Telemetry-based LMG / RMS analysis ===
    print("\n--- Telemetry RMS analysis (3.0-5.5s) ---")
    t_mask = (tel['time_sec'] >= PROBLEM_START) & (tel['time_sec'] <= PROBLEM_END)
    tel_p = tel[t_mask].copy()

    def safe_db(v): return 20 * np.log10(np.maximum(v, 1e-8))

    pre_lm    = safe_db(tel_p['pre_levelmatch_rms'].values)
    post_lm   = safe_db(tel_p['post_levelmatch_rms'].values)
    lmg       = safe_db(tel_p['level_match_gain'].values)
    dry       = safe_db(tel_p['v2_dry_path_rms'].values)
    hfgain    = safe_db(tel_p['v2_mean_gain_hf_air'].values)

    print(f"  pre_levelmatch_rms range:  {pre_lm.max()-pre_lm.min():.2f} dB")
    print(f"  post_levelmatch_rms range: {post_lm.max()-post_lm.min():.2f} dB")
    print(f"  level_match_gain range:    {lmg.max()-lmg.min():.2f} dB "
          f"(mean: {lmg.mean():.2f} dB)")
    print(f"  dry_path_rms range:        {dry.max()-dry.min():.2f} dB")
    print(f"  HF air gain range:         {hfgain.max()-hfgain.min():.2f} dB")

    # Did LMG reduce modulation (post < pre) or amplify it?
    print(f"\n  LMG effect on RMS range: pre={pre_lm.max()-pre_lm.min():.2f} dB "
          f"-> post={post_lm.max()-post_lm.min():.2f} dB "
          f"(delta = {(post_lm.max()-post_lm.min()) - (pre_lm.max()-pre_lm.min()):.2f} dB)")
    if (post_lm.max()-post_lm.min()) < (pre_lm.max()-pre_lm.min()):
        print("  -> LMG is COMPRESSIVE (reduces envelope variation) vs pre-LM.")
        print("     Removing LMG would make output MORE dynamically variable, not less.")
    else:
        print("  -> LMG is EXPANSIVE (increases envelope variation) vs pre-LM.")
        print("     Removing LMG might reduce perceived wobble.")

    # === Correlation analysis ===
    # Correlate HF energy with LMG to see if LMG variation tracks HF modulation
    tel_times = tel_p['time_sec'].values
    lmg_interp = np.interp(t_s11a, tel_times, lmg)
    pre_interp  = np.interp(t_s11a, tel_times, pre_lm)
    post_interp = np.interp(t_s11a, tel_times, post_lm)

    corr_lmg_hf    = pearson(lmg_interp, hf_s11a)
    corr_pre_hf    = pearson(pre_interp,  hf_s11a)
    corr_nolm_hf   = pearson(pre_interp,  hf_nolm)
    corr_fixed_hf  = pearson(pre_interp,  hf_fixedlm)

    print(f"\n  Pearson corr (LMG vs HF STFT energy): {corr_lmg_hf:.3f}")
    print(f"  Pearson corr (pre-LM RMS vs HF STFT energy): {corr_pre_hf:.3f}")
    print(f"  Pearson corr (pre-LM RMS vs no-LM HF STFT energy): {corr_nolm_hf:.3f}")
    print(f"  Pearson corr (pre-LM RMS vs fixed-LM HF STFT energy): {corr_fixed_hf:.3f}")

    # === Key diagnostic ===
    print("\n" + "=" * 70)
    print("LEVEL-MATCH HYPOTHESIS TEST")
    print("=" * 70)

    lm_helps = (post_lm.max()-post_lm.min()) < (pre_lm.max()-pre_lm.min())
    nolm_better = mod_nolm < mod_s11a * 0.85
    fixedlm_better = mod_fixedlm < mod_s11a * 0.85

    print(f"\nLMG is compressive (reduces dynamic range): {'YES' if lm_helps else 'NO'}")
    print(f"No-LM version has meaningfully less HF modulation: {'YES' if nolm_better else 'NO'}")
    print(f"Fixed-LM version has meaningfully less HF modulation: {'YES' if fixedlm_better else 'NO'}")

    if lm_helps and not nolm_better:
        print("""
VERDICT: Level-match is HELPING, not hurting.
Removing LMG gives MORE modulation, not less.
The LM compresses the envelope variation by
tracking toward the reference level.
HF modulation at source level (no-LM) is NOT
reduced — it is input-power-driven, not LM-driven.

RECOMMENDATION: Do not pursue Level-Match Inertia.
Accept HH001a as a scope limitation of STFT-domain
per-bin suppression. Freeze HissSafe at Stage 11A.
""")
    elif nolm_better or fixedlm_better:
        print("""
VERDICT: LMG variation IS contributing to perceived modulation.
Removing or freezing LMG reduces HF energy modulation.
RECOMMENDATION: Proceed with Level-Match Inertia (Stage 13A).
Target alpha reduction: from 0.08 per block to 0.004 (2s), 0.002 (5s) per block.
""")
    else:
        print("""
VERDICT: LMG removal neither clearly helps nor hurts HF modulation.
The HF energy range is similar with or without LMG.
Both no-LM and fixed-LM are close to the original.
RECOMMENDATION: Defer Level-Match Inertia; accept scope limitation.
""")

    # === Plot ===
    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=False)

    ax = axes[0]
    ax.plot(t_s11a, hf_ref,     'k-', alpha=0.4, lw=0.9, label='Reference')
    ax.plot(t_s11a, hf_s11a,    'b-', alpha=0.8, lw=1.0, label='Stage 11A (LM applied)')
    ax.plot(t_s11a, hf_nolm,    'r-', alpha=0.7, lw=1.0, label='No LM (level-normalized)')
    ax.plot(t_s11a, hf_fixedlm, 'g-', alpha=0.7, lw=1.0, label='Fixed LM (level-normalized)')
    ax.set_title('HF energy (4kHz+) — Stage 11A vs Level-Match variants', fontsize=10)
    ax.set_ylabel('Mean power (dB)')
    ax.legend(fontsize=8)
    ax.set_xlim(PROBLEM_START, PROBLEM_END)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(tel_p['time_sec'], pre_lm,  'b--', alpha=0.7, lw=1.0, label='Pre-LM RMS')
    ax.plot(tel_p['time_sec'], post_lm, 'b-',  alpha=0.9, lw=1.0, label='Post-LM RMS')
    ax2 = ax.twinx()
    ax2.plot(tel_p['time_sec'], lmg, 'r-', alpha=0.7, lw=1.0, label='LMG (dB)')
    ax2.set_ylabel('level_match_gain (dB)', color='red', fontsize=8)
    ax2.tick_params(axis='y', labelcolor='red')
    ax.set_title('Pre/Post level-match RMS and LMG over time', fontsize=10)
    ax.set_ylabel('RMS (dB)')
    ax.legend(fontsize=8, loc='upper left')
    ax2.legend(fontsize=8, loc='upper right')
    ax.set_xlim(PROBLEM_START, PROBLEM_END)
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    # Per-block LMG from telemetry
    block_times = tel['time_sec'].values
    block_lmg   = safe_db(tel['level_match_gain'].values)
    ax.plot(block_times, block_lmg, 'r-', alpha=0.8, lw=1.0, label='LMG per block (dB)')
    ax.axhline(y=20*np.log10(mean_lmg), color='g', ls='--', lw=1.5, label=f'Mean LMG = {20*np.log10(mean_lmg):.2f} dB')
    ax.set_title('Level-match gain trajectory (full file)', fontsize=10)
    ax.set_ylabel('level_match_gain (dB)')
    ax.set_xlabel('Time (s)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(REPORT_DIR, 'stage13_lm_pretest_timeseries.png')
    plt.savefig(plot_path, dpi=130, bbox_inches='tight')
    print(f"\nSaved plot: {plot_path}")
    plt.close()

    # === Summary table for report ===
    print("\n" + "=" * 70)
    print("SUMMARY TABLE FOR REPORT")
    print("=" * 70)
    print(f"""
| Version              | HF energy range (dB) | Modulation vs S11A |
|----------------------|---------------------|--------------------|
| Reference (no proc)  | {mod_ref:.2f}               | baseline           |
| Stage 11A (round_20) | {mod_s11a:.2f}               | —                  |
| No LM (normalized)   | {mod_nolm:.2f}               | {'better' if mod_nolm < mod_s11a - 0.3 else 'similar' if abs(mod_nolm - mod_s11a) < 0.5 else 'worse'} |
| Fixed LM (normalized)| {mod_fixedlm:.2f}               | {'better' if mod_fixedlm < mod_s11a - 0.3 else 'similar' if abs(mod_fixedlm - mod_s11a) < 0.5 else 'worse'} |

LMG effect on RMS range:
  pre-LM range:  {pre_lm.max()-pre_lm.min():.2f} dB
  post-LM range: {post_lm.max()-post_lm.min():.2f} dB
  LMG range:     {lmg.max()-lmg.min():.2f} dB
  LMG is {'compressive (helpful)' if lm_helps else 'expansive (harmful)'}: post < pre = {lm_helps}

Render paths for listening:
  Stage 11A:    {S11A_WAV}
  No LM:        {NOLM_WAV}
  Fixed LM:     {FIXEDLM_WAV}
""")

if __name__ == '__main__':
    main()
