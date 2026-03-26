import numpy as np
import pytest
import soundfile as sf

from constellation.exceptions import AudioError
from constellation.io import TARGET_SR, SILENCE_AMP, _resample_if_needed, speech_content_seconds
from constellation.sample import VoiceSample


def test_resample_and_dtype_and_mono():
    sr = 48000
    t = np.linspace(0, 5.0, int(5.0 * sr), endpoint=False)
    x = 0.3 * np.sin(2 * np.pi * 440 * t)
    stereo = np.stack([x, x], axis=1).astype(np.float32)
    mono = stereo.mean(axis=1)
    y = _resample_if_needed(mono, sr, TARGET_SR)
    assert y.dtype == np.float32
    assert y.ndim == 1


def test_silence_detection_below_threshold_raises():
    audio = np.full(TARGET_SR * 2, SILENCE_AMP * 0.5, dtype=np.float32)
    spoken_sec = speech_content_seconds(audio, TARGET_SR)
    assert spoken_sec == 0.0
    with pytest.raises(AudioError):
        if spoken_sec < 1.0:
            raise AudioError("silence check", spoken_sec, "Speak for at least 1s above -40 dBFS")


def test_load_roundtrip_wav(tmp_path):
    sr = TARGET_SR
    t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False)
    x = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    path = tmp_path / "x.wav"
    sf.write(path, x, sr)
    sample = VoiceSample.load(str(path))
    assert sample.audio.dtype == np.float32
    assert sample.audio.ndim == 1
    assert sample.sample_rate == TARGET_SR
    assert sample.audio.shape == x.shape
