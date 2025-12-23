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
