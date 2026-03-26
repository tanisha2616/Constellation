import numpy as np

from constellation.peaks import N_FFT
from constellation.sample import VoiceSample


def test_dual_tone_peaks_and_hashset():
    sr = 22050
    t = np.linspace(0, 3.0, int(3.0 * sr), endpoint=False)
    x = 0.6 * np.sin(2 * np.pi * 600 * t) + 0.6 * np.sin(2 * np.pi * 1800 * t)
    sample = VoiceSample(audio=x.astype(np.float32), sample_rate=sr).extract_peaks(threshold_db=3.0, max_peaks=1000)
    assert sample.constellation
    bins = [p.freq_bin for p in sample.constellation]
    b600 = int(round(600 * N_FFT / sr))
    b1800 = int(round(1800 * N_FFT / sr))
    assert any(abs(b - b600) <= 2 for b in bins)
    assert any(abs(b - b1800) <= 2 for b in bins)
    assert sample.hash_set


def test_no_peak_below_threshold():
    sr = 22050
    t = np.linspace(0, 2.0, int(2.0 * sr), endpoint=False)
    x = (0.8 * np.sin(2 * np.pi * 700 * t)).astype(np.float32)
    sample = VoiceSample(audio=x, sample_rate=sr).transform().extract_peaks(threshold_db=10.0, max_peaks=500)
    power = sample.spectrogram
    med = float(np.median(power))
    threshold = med * (10 ** (10.0 / 10.0))
    for p in sample.constellation:
        assert power[p.freq_bin, p.time_frame] >= threshold
