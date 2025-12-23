import numpy as np
import librosa
import soundfile as sf
from scipy.signal import correlate

def align_signals_fft(x_ref, x_to_shift):

    """
    Align x_to_shift to x_ref using FFT-based cross-correlation.
    Returns: aligned_ref, aligned_shift, best_lag (in samples)
    """

    # DC Removal via mean subtraction
    xr = x_ref - np.mean(x_ref)
    xs = x_to_shift - np.mean(x_to_shift)

    print("XR:", np.mean(xr), "mean of DC removed signal should be ~0")
    print("XS:", np.mean(xs), "mean of DC removed signal should be ~0")

    # FFT-based cross-correlation
    corr = correlate(xs, xr, mode='full', method='fft')

    # Lag axis
    lags = np.arange(-len(xr) + 1, len(xs))

    # Find the best alignment using correlation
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


# Enter in desired name of aligned audio files or keep as default
rxaudio_aligned = "rxaudio_aligned.wav"
txaudio_aligned = "txaudio_aligned.wav"


tx, fs_tx = librosa.load("txaudio.wav", sr=None, mono=True)
rx, fs_rx = librosa.load("rxaudio.wav", sr=None, mono=True)

if fs_tx != fs_rx:
    raise ValueError(f"Sample rates differ: {fs_tx} vs {fs_rx}")
 
tx_aligned, rx_aligned, lag = align_signals_fft(tx, rx)
print("Best lag (rx relative to tx):", lag, "samples")
print("Aligned length:", len(tx_aligned))

# Save aligned RX and TX to new files for a more accurate signal integrity comparison between the two.
sf.write(txaudio_aligned, tx_aligned, fs_tx)
sf.write(rxaudio_aligned, rx_aligned, fs_tx)
