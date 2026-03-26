import numpy as np
import pytest

from constellation.exceptions import AudioError
from constellation.sample import VoiceSample


def test_profile_save_load_roundtrip(tmp_path):
    sr = 22050
    t = np.linspace(0, 2.0, int(2.0 * sr), endpoint=False)
    ref = (0.5 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    s = VoiceSample(audio=None, sample_rate=sr, reference=ref)
    path = tmp_path / "voice_profile.wav"
    s.save_profile(str(path))
    loaded = VoiceSample.load_profile(str(path))
    assert np.allclose(loaded.reference, ref, atol=1e-6)


def test_load_nonexistent_profile_error_message(tmp_path):
    path = tmp_path / "missing_profile.wav"
    with pytest.raises(AudioError) as exc:
        VoiceSample.load_profile(str(path))
    assert "No profile found. Run: python -m constellation record" in str(exc.value)
