import re
import numpy as np
import wave

# Converts .h 8bit 8kHz sampled C array audio file into .wav

# === CONFIG ===
H_FILE = "txaudio.sh"
OUT_WAV = "example.wav"
SAMPLE_RATE = 8000       # Set to your actual rate
IS_UNSIGNED_8BIT = True     # True if array is uint8_t (0–255)


# === 1. EXTRACT HEX VALUES FROM .H FILE ===
with open(H_FILE, "r") as f:
    text = f.read()

# Find all 0x## style hex bytes
hex_bytes = re.findall(r"0x([0-9A-Fa-f]{2})", text)
if not hex_bytes:
    raise ValueError("No hex byte data found in the .h file!")

# Convert to integers
data = np.array([int(hb, 16) for hb in hex_bytes], dtype=np.uint8)

print(f"Extracted {len(data)} samples from {H_FILE}")


# === 2. CONVERT TO AUDIO FORMAT ===
if IS_UNSIGNED_8BIT:
    # For unsigned 8-bit PCM WAV: byte range 0–255 is correct
    audio_bytes = data.tobytes()
    sampwidth = 1
else:
    # For signed 8-bit: convert 0–255 to -128..127
    signed = (data.astype(np.int16) - 128).astype(np.int8)
    audio_bytes = signed.tobytes()
    sampwidth = 1


# === 3. WRITE WAV FILE ===
with wave.open(OUT_WAV, "wb") as w:
    w.setnchannels(1)           # mono
    w.setsampwidth(sampwidth)   # 1 byte = 8-bit
    w.setframerate(SAMPLE_RATE)
    w.writeframes(audio_bytes)

print(f"Wrote {OUT_WAV} as 8-bit PCM WAV at {SAMPLE_RATE} Hz.")
