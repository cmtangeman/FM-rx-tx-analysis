import soundfile as sf 
import numpy as np
from scipy.signal import resample_poly

# Enter what 48kHz .wav you want to convert to 8kHz.
example = "rxaudio.wav"
x, fs = sf.read(example) 

# Down samples the signal by a factor of 6. Doesent up sample. R 
resampled = resample_poly(x, up=1, down=6) 

# Rewrites the downsampled signal to a new file.
sf.write("downsampled.wav", resampled, 8000)
