import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib.pyplot as plt


# ---------- Loading + basic SNR ----------

def load_mono_float(path):
    """
    Load a WAV file, convert to mono float32 in [-1, 1].
    Returns: sample_rate, signal (1D numpy array)
    """
    sr, data = wavfile.read(path)

    # Convert to float in [-1, 1] if integer
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    else:
        data = data.astype(np.float32)

    # If stereo, average channels to mono
    if data.ndim > 1:
        data = data.mean(axis=1)

    return sr, data


def compute_snr_db(transmit, receive):
    """
    Compute SNR (in dB) between a reference signal and a test signal.
    Assumes both are aligned versions of the same content.
    """
    N = min(len(transmit), len(receive))
    transmit = transmit[:N]
    receive = receive[:N]

    noise = transmit - receive
    signal_power = np.mean(transmit**2) + 1e-12
    noise_power = np.mean(noise**2) + 1e-12

    snr_db = 10 * np.log10(signal_power / noise_power)
    return float(snr_db)


# ---------- Single-file metrics ----------
'''
def analyze_audio_single(path):
    """
    Analyze a single audio file and return multiple quality-related metrics.
    All metrics are computed from the file itself (no reference needed).
    """
    sr, data = wavfile.read(path)

    # Convert to float mono in [-1, 1]
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    else:
        data = data.astype(np.float32)

    if data.ndim > 1:
        data = data.mean(axis=1)

    x = data
    N = len(x)

    # 1) Overall RMS level (dBFS)
    rms = np.sqrt(np.mean(x**2) + 1e-12)
    rms_dbfs = 20 * np.log10(rms + 1e-12)

    # 2) Dynamic range: 95th vs 5th percentile of |x|
    absx = np.abs(x)
    p95, p05 = np.percentile(absx, [95, 5])
    dyn_range_db = 20 * np.log10((p95 + 1e-9) / (p05 + 1e-9))

    # 3) Crest factor: peak vs RMS (dB)
    peak = np.max(absx) + 1e-12
    crest_factor_db = 20 * np.log10(peak / (rms + 1e-12))

    # 4) Zero-crossing rate (proportion of sign changes)
    if N > 1:
        sign_changes = x[1:] * x[:-1] < 0
        zero_crossing_rate = float(np.mean(sign_changes))
    else:
        zero_crossing_rate = 0.0

    # 5) Estimated SNR from frames: average frame energy vs quietest frames
    frame_len = 2048
    num_frames = N // frame_len
    if num_frames > 0:
        frames = x[:num_frames * frame_len].reshape(num_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)

        # Quietest 10% of frames -> noise floor estimate
        k = max(1, num_frames // 10)
        noise_rms = np.mean(np.sort(frame_rms)[:k])
        signal_rms = np.mean(frame_rms)

        est_snr_db = 20 * np.log10((signal_rms + 1e-12) / (noise_rms + 1e-12))
    else:
        est_snr_db = 0.0
        frames = None

    # 6) Spectral measures (flatness, band energies, HF noise)
    # Use frames if we have them, otherwise whole signal
    if frames is not None:
        mag = np.abs(np.fft.rfft(frames, axis=1)) + 1e-12
        geom_mean = np.exp(np.mean(np.log(mag), axis=1))
        arith_mean = np.mean(mag, axis=1)
        flatness_vals = geom_mean / arith_mean
        spectral_flatness = float(np.mean(flatness_vals))
    else:
        spectral_flatness = 0.0

    # Welch PSD for band energy ratios
    f, Pxx = signal.welch(x, sr, nperseg=min(4096, N))
    total_power = np.sum(Pxx) + 1e-20

    # High-frequency noise ratio (> 8 kHz)
    hf_power = np.sum(Pxx[f > 8000.0])
    hf_noise_ratio = float(hf_power / total_power)

    # Mid-band ratio (1–4 kHz, “content” band)
    mid_band = (f >= 1000.0) & (f <= 4000.0)
    mid_power = np.sum(Pxx[mid_band])
    mid_band_ratio = float(mid_power / total_power)

    # 7) Clipping ratio: fraction of samples near full scale
    clip_threshold = 0.99
    clipping_ratio = float(np.mean(absx >= clip_threshold))

    return {
        "sr": int(sr),
        "rms_dbfs": float(rms_dbfs),
        "dynamic_range_db": float(dyn_range_db),
        "crest_factor_db": float(crest_factor_db),
        "zero_crossing_rate": float(zero_crossing_rate),
        "est_snr_db": float(est_snr_db),
        "spectral_flatness": float(spectral_flatness),
        "hf_noise_ratio": float(hf_noise_ratio),
        "mid_band_ratio": float(mid_band_ratio),
        "clipping_ratio": float(clipping_ratio),
    }
'''

# ---------- Turn metrics into 0–100 score ----------

'''
This Logic is bad

def compute_quality_score(metrics):
    """
    Turn metrics from analyze_audio_single() into:
      - a 0–100 quality score
      - a text rating label

    Heavily weighted toward noise/cleanliness:
      - higher est_snr_db           => better
      - lower hf_noise_ratio        => better
      - lower spectral_flatness     => better (less noise-like)
      - higher crest_factor_db      => better
    """
    est_snr = metrics["est_snr_db"]
    flatness = metrics["spectral_flatness"]
    hf_ratio = metrics["hf_noise_ratio"]
    crest = metrics["crest_factor_db"]

    # 1) SNR component: treat ~10 dB as "very good"
    snr_norm = np.clip(est_snr / 10.0, 0.0, 1.0)  # 0–10+ dB -> 0–1

    # 2) Spectral flatness: good ~0.15, bad ~0.5
    flat_norm = 1.0 - np.clip((flatness - 0.15) / 0.35, 0.0, 1.0)

    # 3) HF noise: good ~0, bad ~0.02+
    hf_norm = 1.0 - np.clip(hf_ratio / 0.02, 0.0, 1.0)

    # 4) Crest factor: good ~10–15 dB, bad ~0–3 dB
    crest_norm = np.clip((crest - 5.0) / 10.0, 0.0, 1.0)

    # Combine into 0–100 score
    score = 0.0
    score += 30.0 * snr_norm
    score += 25.0 * flat_norm
    score += 25.0 * hf_norm
    score += 20.0 * crest_norm

    score = float(np.clip(score, 0.0, 100.0))

    # Text rating
    if score >= 85:
        label = "Excellent (very clean)"
    elif score >= 70:
        label = "Good"
    elif score >= 50:
        label = "Fair"
    elif score >= 30:
        label = "Poor"
    else:
        label = "Very noisy"

    return score, label


# ---------- Plotting ----------

def plot_quality_and_metrics(results):
    """
    results: list of (label, metrics_dict, score)
    Makes a bar chart of quality scores and a few key metrics.
    """
    labels = [r[0] for r in results]
    scores = [r[2] for r in results]
    est_snrs = [r[1]["est_snr_db"] for r in results]
    flatness = [r[1]["spectral_flatness"] for r in results]
    hf_ratios = [r[1]["hf_noise_ratio"] for r in results]

    x = np.arange(len(labels))

    # Quality score bar chart
    plt.figure()
    plt.bar(x, scores)
    plt.xticks(x, labels)
    plt.ylabel("Quality score (0–100)")
    plt.title("Audio quality score per recording")
    plt.ylim(0, 100)
    plt.tight_layout()

    # Estimated SNR, spectral flatness, HF noise
    plt.figure()

    plt.subplot(3, 1, 1)
    plt.bar(x, est_snrs)
    plt.xticks(x, labels)
    plt.ylabel("Est. SNR (dB)")
    plt.title("Estimated SNR, spectral flatness, HF noise ratio")

    plt.subplot(3, 1, 2)
    plt.bar(x, flatness)
    plt.xticks(x, labels)
    plt.ylabel("Spectral flatness")

    plt.subplot(3, 1, 3)
    plt.bar(x, hf_ratios)
    plt.xticks(x, labels)
    plt.ylabel("HF noise ratio")

    plt.tight_layout()
    plt.show()
'''


# ---------- Main ----------

if __name__ == "__main__":
    
    files = [
        ("TX", "tx_aligned_2.wav"),
        ("RX", "rx_aligned_2.wav"),
    ]

    # Compute pairwise SNR
    if len(files) >= 2:
        _, transmit_sig = load_mono_float("tx_aligned.wav")
        _, receive_sig = load_mono_float("rx_aligned.wav")

       
        print("=== Pairwise SNR (requires same content) ===")
        snr_pair = compute_snr_db(transmit_sig,receive_sig)
        print(f"SNR({files[0][0]} vs {files[1][0]}): {snr_pair:.2f} dB\n")

    # print("=== Single-file quality metrics and ratings ===\n")

    results = []  # (label, metrics, score)

'''
    for label, path in files:
        metrics = analyze_audio_single(path)
        score, rating = compute_quality_score(metrics)
        results.append((label, metrics, score))

        print(f"{label} file ({path}):")
        print(f"  Sample rate:          {metrics['sr']} Hz")
        print(f"  RMS level:            {metrics['rms_dbfs']:.2f} dBFS")
        print(f"  Dynamic range:        {metrics['dynamic_range_db']:.2f} dB")
        print(f"  Crest factor:         {metrics['crest_factor_db']:.2f} dB")
        print(f"  Zero-crossing rate:   {metrics['zero_crossing_rate']:.4f}")
        print(f"  Estimated SNR:        {metrics['est_snr_db']:.2f} dB")
        print(f"  Spectral flatness:    {metrics['spectral_flatness']:.3f}")
        print(f"  HF noise ratio:       {metrics['hf_noise_ratio']:.3f}")
        print(f"  Mid-band ratio:       {metrics['mid_band_ratio']:.3f}")
        print(f"  Clipping ratio:       {metrics['clipping_ratio']:.4f}")
        print(f"  Quality score:        {score:.1f} / 100")
        print(f"  Rating:               {rating}\n")

        
        '''
    # Show plots
        
    # plot_quality_and_metrics(results)
