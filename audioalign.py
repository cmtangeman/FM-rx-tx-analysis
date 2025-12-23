import numpy as np
import librosa
import soundfile as sf
from scipy.signal import correlate

def align_signals_fft(x_ref, x_to_shift):
    """
    Align x_to_shift to x_ref using FFT-based cross-correlation.
    Returns: aligned_ref, aligned_shift, best_lag (in samples)
    """

    # DC Removal / mean subtraction
    xr = x_ref - np.mean(x_ref)
    print(xr)
    xs = x_to_shift - np.mean(x_to_shift)
    print(xs)

    # FFT-based cross-correlation
    corr = correlate(xs, xr, mode='full', method='fft')
    lags = np.arange(-len(xr) + 1, len(xs))

    best_lag = lags[np.argmax(corr)]

    if best_lag >= 0:
        start_ref = 0
        start_shift = best_lag
    else:
        start_ref = -best_lag
        start_shift = 0

    L = min(len(x_ref) - start_ref, len(x_to_shift) - start_shift)

    aligned_ref   = x_ref[start_ref:start_ref + L]
    aligned_shift = x_to_shift[start_shift:start_shift + L]

    return aligned_ref, aligned_shift, best_lag



tx, fs_tx = librosa.load("txaudio.wav", sr=None, mono=True)
rx, fs_rx = librosa.load("rx_8k_2.wav", sr=None, mono=True)

if fs_tx != fs_rx:
    raise ValueError(f"Sample rates differ: {fs_tx} vs {fs_rx}")
 
tx_aligned, rx_aligned, lag = align_signals_fft(tx, rx)
print("Best lag (rx relative to tx):", lag, "samples")
print("Aligned length:", len(tx_aligned))

# Save aligned RX and TX to new files for a more accurate signal integrity comparison between the two.
sf.write("tx_aligned_2.wav", tx_aligned, fs_tx)
sf.write("rx_aligned_2.wav", rx_aligned, fs_tx)
