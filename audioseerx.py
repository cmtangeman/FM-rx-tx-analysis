from __future__ import print_function
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

import librosa
import librosa.display


# plots an audio signal 
x_2, fs = librosa.load("rxaudio.wav")
plt.figure(figsize=(16, 4))
librosa.display.waveshow(x_2, sr=fs)
plt.title('RX $X_2$')
plt.tight_layout()
plt.show()