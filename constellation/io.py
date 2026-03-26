from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import butter, filtfilt, resample_poly

from .exceptions import AudioError

TARGET_SR = 22050
SILENCE_DBFS = -40.0
SILENCE_AMP = float(10 ** (SILENCE_DBFS / 20.0))


def _ensure_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio
    if audio.ndim == 2:
        return audio.mean(axis=1)
    raise AudioError("audio load", audio.shape, "Use mono or stereo audio only")


def _normalize(audio: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(audio)) if audio.size else 0.0
    if peak <= 0:
        return audio.astype(np.float32, copy=False)
    return (audio / peak).astype(np.float32, copy=False)


def _resample_if_needed(audio: np.ndarray, sample_rate: int, target_sr: int = TARGET_SR) -> np.ndarray:
    if sample_rate == target_sr:
        return audio.astype(np.float32, copy=False)
    gcd = np.gcd(sample_rate, target_sr)
    up = target_sr // gcd
    down = sample_rate // gcd
    return resample_poly(audio, up=up, down=down).astype(np.float32, copy=False)


def _highpass_voice(audio: np.ndarray, sample_rate: int, cutoff_hz: float = 70.0) -> np.ndarray:
    if audio.size < 64:
        return audio.astype(np.float32, copy=False)
    nyq = 0.5 * float(sample_rate)
    if cutoff_hz >= nyq:
        return audio.astype(np.float32, copy=False)
    b, a = butter(2, cutoff_hz / nyq, btype="highpass")
    filtered = filtfilt(b, a, audio.astype(np.float64, copy=False))
    return filtered.astype(np.float32, copy=False)


def _prepare_recorded_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    clean = np.nan_to_num(np.asarray(audio, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    clean = clean - np.mean(clean, dtype=np.float32)
    clean = _highpass_voice(clean, sample_rate)
    clipping_ratio = float(np.mean(np.abs(clean) >= 0.995)) if clean.size else 0.0
    if clipping_ratio >= 0.01:
        raise AudioError(
            "microphone clipping",
            clipping_ratio,
            "Recording is clipped. Lower microphone input gain and record again.",
        )
    peak = float(np.max(np.abs(clean))) if clean.size else 0.0
    rms = float(np.sqrt(np.mean(clean**2))) if clean.size else 0.0
    target_rms = 10 ** (-20.0 / 20.0)
    if rms > 1e-8:
        clean = clean * float(target_rms / rms)
    peak = float(np.max(np.abs(clean))) if clean.size else 0.0
    if peak > 0.98:
        clean = clean * float(0.98 / peak)
    return clean.astype(np.float32, copy=False)


def speech_content_seconds(audio: np.ndarray, sample_rate: int, amp_threshold: float = SILENCE_AMP) -> float:
    voiced = np.abs(audio) >= amp_threshold
    return float(voiced.sum()) / float(sample_rate)


def load_audio(path: str) -> Tuple[np.ndarray, int, str]:
    source = str(path)
    ext = Path(path).suffix.lower()
    try:
        audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
        audio = _ensure_mono(np.asarray(audio, dtype=np.float32))
        audio = _resample_if_needed(audio, int(sample_rate), TARGET_SR)
        return _normalize(audio), TARGET_SR, source
    except Exception:
        if ext not in {".mp3", ".m4a", ".aac", ".wma", ".opus"}:
            raise AudioError("audio load", path, "Use WAV, FLAC, OGG, or MP3/M4A-compatible audio")
    try:
        from pydub import AudioSegment
    except Exception as exc:
        raise AudioError("audio load", path, f"Install pydub/ffmpeg for {ext} support ({exc})") from exc

    try:
        segment = AudioSegment.from_file(path)
    except Exception as exc:
        raise AudioError("audio load", path, f"Format unrecognized or ffmpeg missing ({exc})") from exc
    segment = segment.set_channels(1)
    samples = np.array(segment.get_array_of_samples(), dtype=np.float32)
    max_int = float(1 << (8 * segment.sample_width - 1))
    audio = samples / max_int
    audio = _resample_if_needed(audio, int(segment.frame_rate), TARGET_SR)
    return _normalize(audio), TARGET_SR, source


def record_audio(seconds: float = 15.0) -> Tuple[np.ndarray, int, None]:
    print(f"Recording {seconds:.1f}s from default microphone... speak now.")
    dev_sr = int(sd.query_devices(kind="input")["default_samplerate"])
    frames = int(seconds * dev_sr)
    try:
        captured = sd.rec(frames, samplerate=dev_sr, channels=1, dtype="float32")
        sd.wait()
    except Exception as exc:
        raise AudioError("microphone record", seconds, f"Check microphone permissions/device ({exc})") from exc
    audio = _ensure_mono(captured.squeeze())
    audio = _prepare_recorded_audio(audio, dev_sr)
    audio = _resample_if_needed(audio, dev_sr, TARGET_SR)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.98:
        audio = audio * float(0.98 / peak)
    spoken = speech_content_seconds(audio, TARGET_SR)
    if spoken < 1.0:
        raise AudioError("silence check", spoken, "Speak for at least 1s above -40 dBFS")
    print("Recording complete.")
    return audio, TARGET_SR, None


def save_audio(audio: np.ndarray, sample_rate: int, path: str) -> None:
    out = str(path)
    ext = Path(out).suffix.lower()
    if ext in {".wav", ".flac", ".ogg"}:
        sf.write(out, np.asarray(audio, dtype=np.float32), sample_rate)
        return
    if ext in {".mp3", ".m4a", ".aac", ".opus", ".wma"}:
        try:
            from pydub import AudioSegment
        except Exception as exc:
            raise AudioError("audio save", out, f"Install pydub/ffmpeg for {ext} export ({exc})") from exc
        pcm = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
        pcm16 = (pcm * 32767.0).astype(np.int16)
        seg = AudioSegment(
            pcm16.tobytes(),
            frame_rate=sample_rate,
            sample_width=2,
            channels=1,
        )
        fmt = ext[1:]
        seg.export(out, format=fmt)
        return
    raise AudioError("audio save", out, "Use .wav/.flac/.ogg/.mp3/.m4a/.aac/.opus/.wma")


def save_profile(reference: np.ndarray, path: str = "voice_profile.wav") -> str:
    sf.write(path, np.asarray(reference, dtype=np.float32), TARGET_SR, subtype="FLOAT")
    print(f"Saved profile: {path}")
    return path


def load_profile(path: str = "voice_profile.wav") -> np.ndarray:
    if not os.path.exists(path):
        raise AudioError("profile load", path, "No profile found. Run: python -m constellation record")
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    audio = _ensure_mono(np.asarray(audio, dtype=np.float32))
    audio = _resample_if_needed(audio, int(sr), TARGET_SR)
    return np.asarray(audio, dtype=np.float32)
