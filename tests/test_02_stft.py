import numpy as np

from constellation.peaks import N_FFT
from constellation.sample import VoiceSample


def test_stft_shape_and_freq_axis_mapping():
    sr = 22050
    t = np.linspace(0, 3.0, int(3.0 * sr), endpoint=False)
    x = (0.8 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    sample = VoiceSample(audio=x, sample_rate=sr).transform()
    assert sample.stft.shape[0] == 1025
    expected = np.arange(1025, dtype=np.float32) * sr / N_FFT
    assert np.allclose(sample.freq_axis, expected)


def test_440hz_bin_dominant_power():
    sr = 22050
    t = np.linspace(0, 3.0, int(3.0 * sr), endpoint=False)
    x = (0.9 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    sample = VoiceSample(audio=x, sample_rate=sr).transform()
    power = sample.spectrogram
    mean_power = power.mean(axis=1)
    dominant_bin = int(np.argmax(mean_power))
    hz = dominant_bin * sr / N_FFT
    assert abs(hz - 440.0) < 20.0
