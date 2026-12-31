"""Streaming conversion from Realtime PCM (24 kHz) to the detector and ear (16 kHz)."""
import numpy as np


# Interpolate by two, low-pass below the new Nyquist frequency, take every third sample.
# The causal filter delays sound by one millisecond. Carry its history and phase across packets.
_TIME = np.arange(-48, 49)
_FILTER = np.sinc(_TIME * 0.30) * np.hamming(len(_TIME))
_FILTER *= 2 / _FILTER.sum()


class Microphone:
    def __init__(self):
        self.history = np.zeros(len(_FILTER) - 1)
        self.phase = 0

    def convert(self, pcm):
        if not pcm:
            return b""
        samples = np.zeros(len(pcm))
        samples[::2] = np.frombuffer(pcm, dtype="<i2")
        block = np.concatenate((self.history, samples))
        self.history = block[-len(self.history):].copy()
        out = np.convolve(block, _FILTER, mode="valid")[self.phase::3]
        self.phase = (self.phase - len(samples)) % 3
        return np.rint(out).clip(-32768, 32767).astype("<i2").tobytes()
