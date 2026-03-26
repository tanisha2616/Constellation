from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Set

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import stft, windows

from .exceptions import PeakError, TransformError

N_FFT = 2048
HOP_LENGTH = 512
WINDOW = windows.hann(N_FFT, sym=False)


@dataclass(frozen=True)
class ConstellationPoint:
    time_frame: int
    freq_bin: int
    time_sec: float
    freq_hz: float
    power_db: float


def compute_stft(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    if audio is None:
        raise TransformError("stft transform", audio, "Set audio before transform()")
    _, _, zxx = stft(
        audio,
        fs=sample_rate,
        window=WINDOW,
        nperseg=N_FFT,
        noverlap=N_FFT - HOP_LENGTH,
        nfft=N_FFT,
        boundary="zeros",
        padded=True,
    )
    freq_axis = (np.arange(N_FFT // 2 + 1, dtype=np.float32) * sample_rate / N_FFT).astype(np.float32)
    return zxx.astype(np.complex64), freq_axis


def spectrogram_power(zxx: np.ndarray) -> np.ndarray:
    return (np.abs(zxx) ** 2).astype(np.float32)


def extract_constellation_points(
    zxx: np.ndarray,
    sample_rate: int,
    neighborhood: int = 15,
    threshold_db: float = 10.0,
    max_peaks: int = 500,
) -> List[ConstellationPoint]:
    power = spectrogram_power(zxx)
    if np.allclose(power, 0.0):
        raise PeakError("peak extraction", "all-zero spectrogram", "Record louder audio or verify input pipeline")
    med = float(np.median(power))
    threshold = med * (10.0 ** (threshold_db / 10.0))
    local_max = maximum_filter(power, size=(neighborhood, neighborhood), mode="nearest")
    mask = (power >= local_max) & (power >= threshold)
    if not np.any(mask):
        raise PeakError("peak extraction", threshold_db, "Lower threshold_db or provide cleaner voiced audio")

    rows, cols = np.where(mask)
    powers = power[rows, cols]

    frame_cap = 6
    if rows.size:
        per_frame_keep: list[int] = []
        for frame in np.unique(cols):
            idx = np.where(cols == frame)[0]
            ranked = idx[np.argsort(powers[idx])[::-1]]
            per_frame_keep.extend(ranked[:frame_cap].tolist())
        keep = np.asarray(per_frame_keep, dtype=np.int64)
        rows = rows[keep]
        cols = cols[keep]
        powers = powers[keep]

    order = np.argsort(powers)[::-1][:max_peaks]
    points: List[ConstellationPoint] = []
    for idx in order:
        fbin = int(rows[idx])
        tfrm = int(cols[idx])
        pwr = float(powers[idx])
        points.append(
            ConstellationPoint(
                time_frame=tfrm,
                freq_bin=fbin,
                time_sec=float(tfrm * HOP_LENGTH / sample_rate),
                freq_hz=float(fbin * sample_rate / N_FFT),
                power_db=float(10.0 * np.log10(max(pwr, 1e-12))),
            )
        )
    return points


def build_hash_set(points: Sequence[ConstellationPoint]) -> Set[int]:
    hashes: Set[int] = set()
    ordered = sorted(points, key=lambda p: p.time_frame)
    freq_stride = 8
    dt_stride = 5
    for i, anchor in enumerate(ordered):
        anchor_bin = anchor.freq_bin // freq_stride
        for target in ordered[i + 1 :]:
            dt = target.time_frame - anchor.time_frame
            if dt < 1:
                continue
            if dt > 50:
                break
            target_bin = target.freq_bin // freq_stride
            if abs(target_bin - anchor_bin) > (100 // freq_stride):
                continue
            packed = ((anchor_bin << 20) | (target_bin << 10) | (dt // dt_stride))
            hashes.add(int(np.uint64(packed)))
    return hashes
