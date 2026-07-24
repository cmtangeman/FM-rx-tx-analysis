# FM RX/TX Analysis

A small DSP toolkit for evaluating FM transmit/receive signal quality: converting captured audio to a common sample rate, automatically time-aligning transmit and receive recordings via cross-correlation, and computing signal-to-noise ratio between them.

## Background

Built around an RTL-SDR used to capture live FM transmissions, this project grew out of learning software-defined radio theory through Prof. John (Jason) Harvey Mudd's SDR YouTube series — covering sampling, downconversion, and demodulation concepts that motivated wanting to actually *measure* signal quality end-to-end rather than just get audio out the other side.

The pipeline: capture TX and RX audio (RX pulled live off the air via RTL-SDR through a GNU Radio flowgraph), align the two recordings in time, then quantify how much the channel degraded the signal.

## What it does

- **Sample rate conversion** — downsamples 48kHz audio to 8kHz for consistent comparison
- **Signal alignment** — uses FFT-based cross-correlation to find and correct the time offset between a transmitted and received recording, so the two can be compared sample-for-sample
- **SNR computation** — computes signal-to-noise ratio in dB between aligned TX/RX pairs
- **Format conversion** — converts C-style hex byte arrays (`.h`/`.sh` files, e.g. from embedded audio buffers) into standard `.wav` files
- **Visualization** — plots received audio waveforms for quick visual inspection

## File structure

```
sdr/
  fm_capture.grc       — GNU Radio flowgraph used to capture live FM RX audio via RTL-SDR
48khz_to_8khz.py        — downsamples a 48kHz WAV to 8kHz
audioalign.py           — FFT cross-correlation based TX/RX alignment
display_audio_rx.py     — plots a received audio waveform
find_snr.py             — computes SNR (dB) between aligned TX/RX audio
h2wav.py                — converts a hex-byte .h/.sh array into a playable WAV file
```

## Usage

Each script currently expects specific input filenames (e.g. `txaudio.wav`, `rxaudio.wav`) set near the top of the file — update these paths for your own captures. Typical flow:

1. Capture RX audio via the GNU Radio flowgraph (`sdr/fm_capture.grc`) using an RTL-SDR
2. Downsample to a common rate with `48khz_to_8khz.py` if needed
3. Align TX and RX recordings with `audioalign.py`
4. Compute SNR between the aligned pair with `find_snr.py`

## Dependencies

`numpy`, `scipy`, `soundfile`, `librosa`, `matplotlib`

## Notes

This is an active toolkit, not a polished package — filenames are currently hardcoded per-script rather than passed as arguments, and error handling is minimal. Next steps include parameterizing file paths via CLI args and extending `find_snr.py` with additional single-file quality metrics (dynamic range, spectral flatness, clipping detection).
