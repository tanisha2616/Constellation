from pathlib import Path

import numpy as np

from constellation import __main__ as cli


def test_cli_record(monkeypatch, tmp_path):
    out = tmp_path / "voice_profile.wav"

    class DummySample:
        def extract_peaks(self):
            return self

        def fingerprint(self, identity_boost=False):
            return self

        def save_profile(self, path):
            Path(path).write_bytes(b"RIFF")
            return path

    monkeypatch.setattr(cli.VoiceSample, "record", lambda seconds: DummySample())
    parser = cli.build_parser()
    args = parser.parse_args(["record", "--seconds", "5", "--output", str(out)])
    args.func(args)
    assert out.exists()


def test_cli_say_out(monkeypatch, tmp_path):
    out = tmp_path / "say.wav"

    class DummySample:
        def clone(self, text, language, speed, identity_boost=False, exact_match=False):
            return np.ones(2400, dtype=np.float32)

        def save(self, audio, path):
            Path(path).write_bytes(b"RIFF")

        def play(self, audio):
            raise AssertionError("play should not run when --out is set")

    monkeypatch.setattr(cli.VoiceSample, "load_profile", lambda path: DummySample())
    parser = cli.build_parser()
    args = parser.parse_args(["say", "hello", "--out", str(out)])
    args.func(args)
    assert out.exists()
