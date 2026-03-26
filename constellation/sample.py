from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .exceptions import AudioError, FingerprintError, TransformError
from .fingerprint import DEFAULT_FORMANT_BANDS, fingerprint_reference
from .io import TARGET_SR, load_audio, load_profile as load_profile_audio, record_audio, save_audio, save_profile
from .peaks import (
    HOP_LENGTH,
    N_FFT,
    ConstellationPoint,
    build_hash_set,
    compute_stft,
    extract_constellation_points,
)
from .plot import plot_constellation, plot_spectrogram
from .synthesis import clone_voice, play_audio, save_output


@dataclass
class VoiceSample:
    audio: Optional[np.ndarray] = None
    sample_rate: int = TARGET_SR
    path: Optional[str] = None
    stft: Optional[np.ndarray] = None
    constellation: Optional[List[ConstellationPoint]] = None
    reference: Optional[np.ndarray] = None
    hash_set: Optional[set[int]] = None
    freq_axis: Optional[np.ndarray] = None
    formant_scores: Optional[np.ndarray] = None
    selected_frames: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.audio is not None:
            if self.audio.dtype != np.float32:
                warnings.warn("Casting non-float32 audio to float32", stacklevel=2)
                self.audio = self.audio.astype(np.float32)
            if self.audio.ndim == 2:
                self.audio = self.audio.mean(axis=1).astype(np.float32)
            if self.sample_rate != TARGET_SR:
                from .io import _resample_if_needed

                self.audio = _resample_if_needed(self.audio, self.sample_rate, TARGET_SR)
                self.sample_rate = TARGET_SR
            self.audio = np.asarray(self.audio, dtype=np.float32)
            if self.audio.shape[0] < TARGET_SR:
                raise AudioError("audio init", self.audio.shape[0] / TARGET_SR, "Provide at least 1.0s of audio")

    @classmethod
    def record(cls, seconds: float = 15.0) -> "VoiceSample":
        audio, sr, path = record_audio(seconds=seconds)
        return cls(audio=audio, sample_rate=sr, path=path)

    @classmethod
    def load(cls, path: str) -> "VoiceSample":
        audio, sr, source = load_audio(path)
        if audio.shape[0] < TARGET_SR:
            raise AudioError("audio load", path, "Provide at least 1.0s of audio")
        return cls(audio=audio, sample_rate=sr, path=source)

    @classmethod
    def load_profile(cls, path: str = "voice_profile.wav") -> "VoiceSample":
        reference = load_profile_audio(path)
        if reference.shape[0] < int(0.5 * TARGET_SR):
            raise AudioError("profile load", path, "Profile is too short. Re-record using the record command")
        return cls(audio=None, sample_rate=TARGET_SR, path=path, reference=reference)

    @property
    def spectrogram(self) -> np.ndarray:
        if self.stft is None:
            raise TransformError("spectrogram access", self.stft, "Run transform() first")
        return np.abs(self.stft) ** 2

    def transform(self) -> "VoiceSample":
        if self.audio is None:
            raise TransformError("stft transform", self.audio, "Load or record audio before transform()")
        self.stft, self.freq_axis = compute_stft(self.audio, self.sample_rate)
        return self

    def extract_peaks(
        self,
        neighborhood: int = 15,
        threshold_db: float = 10.0,
        max_peaks: int = 500,
    ) -> "VoiceSample":
        if self.stft is None:
            self.transform()
        self.constellation = extract_constellation_points(
            self.stft,
            sample_rate=self.sample_rate,
            neighborhood=neighborhood,
            threshold_db=threshold_db,
            max_peaks=max_peaks,
        )
        self.hash_set = build_hash_set(self.constellation)
        return self

    def fingerprint(
        self,
        top_k: int = 320,
        formant_bands: Sequence[Tuple[float, float]] = DEFAULT_FORMANT_BANDS,
        identity_boost: bool = False,
    ) -> "VoiceSample":
        if self.reference is not None:
            return self
        if self.constellation is None:
            self.extract_peaks()
        ref, scores, selected = fingerprint_reference(
            self.audio,
            self.stft,
            self.constellation,
            sample_rate=self.sample_rate,
            top_k=top_k,
            formant_bands=formant_bands,
            identity_boost=identity_boost,
        )
        duration = float(ref.shape[0]) / float(self.sample_rate)
        if duration < 0.5:
            raise FingerprintError(
                "fingerprint reconstruction",
                duration,
                "Reference too short. Record longer or in a quieter space.",
            )
        self.reference = ref.astype(np.float32, copy=False)
        self.formant_scores = scores
        self.selected_frames = selected
        return self

    def save_profile(self, path: str = "voice_profile.wav") -> str:
        if self.reference is None:
            self.fingerprint()
        return save_profile(self.reference, path=path)

    def clone(
        self,
        text: str,
        language: str = "en",
        speed: float = 1.0,
        identity_boost: bool = False,
        exact_match: bool = False,
    ) -> np.ndarray:
        if self.reference is None:
            self.fingerprint(identity_boost=identity_boost)
        return clone_voice(
            self.reference,
            text=text,
            language=language,
            speed=speed,
            identity_boost=identity_boost,
            exact_match=exact_match,
        )

    def play(self, audio: np.ndarray) -> None:
        play_audio(audio, sample_rate=24000)

    def save(self, audio: np.ndarray, path: str) -> None:
        save_output(audio, path=path)

    def plot_spectrogram(self):
        return plot_spectrogram(self.stft, self.sample_rate, HOP_LENGTH)

    def plot_constellation(self):
        return plot_constellation(self.stft, self.constellation, self.sample_rate, HOP_LENGTH)
