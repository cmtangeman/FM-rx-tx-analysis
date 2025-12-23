import soundfile as sf 
import numpy as np
from scipy.signal import resample_poly

x, fs = sf.read("rx2.wav") # Enter what 48kHz .wav you want to convert to 8kHz.

resampled = resample_poly(x, up=1, down=6) 

sf.write("rx_8k_2.wav", resampled, 8000)
