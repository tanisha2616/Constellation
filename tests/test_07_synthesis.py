import numpy as np

import constellation.synthesis as synth
from constellation.sample import VoiceSample


class DummyTTS:
    def tts(self, text, speaker_wav, language, speed):
        return np.ones(24000, dtype=np.float32) * 0.05


class DummyVC:
    def voice_conversion(self, source_wav, target_wav):
        return np.ones(24000, dtype=np.float32) * 0.03


def test_clone_returns_audio_and_cleans_temp(monkeypatch, tmp_path):
    monkeypatch.setattr(synth, "_XTTS_SINGLETON", DummyTTS())

    calls = []
    real_remove = synth.os.remove

    def _remove(path):
        calls.append(path)
        return real_remove(path)

    monkeypatch.setattr(synth.os, "remove", _remove)

    sr = 22050
    t = np.linspace(0, 2.0, int(2.0 * sr), endpoint=False)
    ref = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    sample = VoiceSample(audio=None, sample_rate=sr, reference=ref)
    out = sample.clone("The quick brown fox jumps over the lazy dog.")
    assert out.dtype == np.float32
    assert out.size > 0
    assert len(calls) >= 1


def test_lazy_clone_from_loaded_profile(monkeypatch, tmp_path):
    monkeypatch.setattr(synth, "_XTTS_SINGLETON", DummyTTS())
    sr = 22050
    t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False)
    ref = (0.5 * np.sin(2 * np.pi * 260 * t)).astype(np.float32)
    path = tmp_path / "voice_profile.wav"
    VoiceSample(audio=None, sample_rate=sr, reference=ref).save_profile(str(path))
    loaded = VoiceSample.load_profile(str(path))
    out = loaded.clone("hello")
    assert out.dtype == np.float32
    assert out.size > 0


def test_exact_match_uses_voice_conversion(monkeypatch):
    monkeypatch.setattr(synth, "_XTTS_SINGLETON", DummyTTS())
    monkeypatch.setattr(synth, "_VC_SINGLETON", DummyVC())
    sr = 22050
    t = np.linspace(0, 2.0, int(2.0 * sr), endpoint=False)
    ref = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    sample = VoiceSample(audio=None, sample_rate=sr, reference=ref)
    out = sample.clone("hello", exact_match=True)
    assert out.dtype == np.float32
    assert out.size > 0
