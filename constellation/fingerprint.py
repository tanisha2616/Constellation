from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from .exceptions import FingerprintError
from .peaks import HOP_LENGTH, N_FFT, WINDOW, ConstellationPoint

DEFAULT_FORMANT_BANDS = [(200.0, 900.0), (700.0, 2500.0), (1500.0, 3500.0)]


def _minmax(x: np.ndarray) -> np.ndarray:
    lo = float(np.min(x)) if x.size else 0.0
    hi = float(np.max(x)) if x.size else 0.0
    if hi - lo < 1e-12:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - lo) / (hi - lo)).astype(np.float32)


def frame_formant_density(
    points: Sequence[ConstellationPoint],
    n_frames: int,
    formant_bands: Sequence[Tuple[float, float]] = DEFAULT_FORMANT_BANDS,
) -> np.ndarray:
    scores = np.zeros(n_frames, dtype=np.float32)
    for p in points:
        if any(low <= p.freq_hz <= high for low, high in formant_bands):
            scores[p.time_frame] += 1.0
    return scores


def select_top_frames(scores: np.ndarray, top_k: int) -> np.ndarray:
    top_k = max(1, min(int(top_k), scores.shape[0]))
    idx = np.argsort(scores)[::-1][:top_k]
    return np.sort(idx)


def _spectral_flatness_per_frame(zxx: np.ndarray) -> np.ndarray:
    power = (np.abs(zxx) ** 2).astype(np.float32) + 1e-12
    geo = np.exp(np.mean(np.log(power), axis=0))
    arith = np.mean(power, axis=0)
    return (geo / np.maximum(arith, 1e-12)).astype(np.float32)


def _formant_band_energy_ratio(
    zxx: np.ndarray,
    sample_rate: int,
    formant_bands: Sequence[Tuple[float, float]],
) -> np.ndarray:
    power = (np.abs(zxx) ** 2).astype(np.float32)
    freq_axis = np.arange(power.shape[0], dtype=np.float32) * float(sample_rate) / float(N_FFT)
    mask = np.zeros(power.shape[0], dtype=bool)
    for low, high in formant_bands:
        mask |= (freq_axis >= float(low)) & (freq_axis <= float(high))
    total = np.sum(power, axis=0) + 1e-12
    in_band = np.sum(power[mask, :], axis=0)
    return (in_band / total).astype(np.float32)


def _harmonic_concentration(zxx: np.ndarray, sample_rate: int) -> np.ndarray:
    power = (np.abs(zxx) ** 2).astype(np.float32)
    n_bins, n_frames = power.shape
    freq_axis = np.arange(n_bins, dtype=np.float32) * float(sample_rate) / float(N_FFT)
    f0_min, f0_max = 80.0, 350.0
    candidates = np.arange(f0_min, f0_max + 1.0, 5.0, dtype=np.float32)
    harm = np.zeros(n_frames, dtype=np.float32)
    for t in range(n_frames):
        spec = power[:, t]
        total = float(np.sum(spec)) + 1e-12
        best = 0.0
        for f0 in candidates:
            hsum = 0.0
            k = 1
            while True:
                hf = k * f0
                if hf > 4000.0:
                    break
                idx = int(np.argmin(np.abs(freq_axis - hf)))
                lo = max(0, idx - 1)
                hi = min(n_bins, idx + 2)
                hsum += float(np.sum(spec[lo:hi]))
                k += 1
            if hsum > best:
                best = hsum
        harm[t] = float(best / total)
    return harm


def _physics_weighted_scores(
    zxx: np.ndarray,
    density_scores: np.ndarray,
    sample_rate: int,
    formant_bands: Sequence[Tuple[float, float]],
) -> np.ndarray:
    density_n = _minmax(density_scores)
    flatness = _spectral_flatness_per_frame(zxx)
    voiced_tonality = 1.0 - _minmax(flatness)
    formant_ratio = _minmax(_formant_band_energy_ratio(zxx, sample_rate, formant_bands))
    harmonic = _minmax(_harmonic_concentration(zxx, sample_rate))
    combined = (
        0.45 * density_n
        + 0.20 * voiced_tonality
        + 0.20 * formant_ratio
        + 0.15 * harmonic
    ).astype(np.float32)
    kernel = np.ones((5,), dtype=np.float32) / 5.0
    smoothed = np.convolve(combined, kernel, mode="same")
    return smoothed.astype(np.float32)


def reconstruct_reference(
    zxx: np.ndarray,
    selected_frames: np.ndarray,
    sample_rate: int,
) -> np.ndarray:
    selected = np.zeros_like(zxx)
    selected[:, selected_frames] = zxx[:, selected_frames]
    magnitude = np.abs(selected)
    phase = np.angle(selected)
    rebuilt = magnitude * np.exp(1j * phase)
    # Fallback path retained for compatibility when raw waveform is unavailable.
    from scipy.signal import istft

    _, audio = istft(
        rebuilt,
        fs=sample_rate,
        window=WINDOW,
        nperseg=N_FFT,
        noverlap=N_FFT - HOP_LENGTH,
        nfft=N_FFT,
        input_onesided=True,
        boundary=True,
    )
    return np.asarray(audio, dtype=np.float32)


def _expanded_frame_mask(selected_frames: np.ndarray, n_frames: int, pad: int = 3) -> np.ndarray:
    mask = np.zeros(n_frames, dtype=bool)
    mask[selected_frames] = True
    if pad <= 0:
        return mask
    kernel = np.ones((2 * pad + 1,), dtype=np.int32)
    expanded = np.convolve(mask.astype(np.int32), kernel, mode="same") > 0
    return expanded


def _mask_to_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    if mask.size == 0:
        return []
    idx = np.where(mask)[0]
    if idx.size == 0:
        return []
    runs: list[tuple[int, int]] = []
    start = int(idx[0])
    prev = int(idx[0])
    for i in idx[1:]:
        cur = int(i)
        if cur == prev + 1:
            prev = cur
            continue
        runs.append((start, prev))
        start = cur
        prev = cur
    runs.append((start, prev))
    return runs


def _extract_reference_from_audio(
    audio: np.ndarray,
    selected_frames: np.ndarray,
    sample_rate: int,
    n_frames: int,
    pad: int = 3,
    identity_boost: bool = False,
    frame_scores: np.ndarray | None = None,
) -> np.ndarray:
    valid = selected_frames[(selected_frames >= 0) & (selected_frames < n_frames)]
    if valid.size == 0:
        return np.zeros(0, dtype=np.float32)
    mask = _expanded_frame_mask(valid, n_frames=n_frames, pad=pad)
    runs = _mask_to_runs(mask)
    if not runs:
        return np.zeros(0, dtype=np.float32)

    if identity_boost:
        if frame_scores is None:
            frame_scores = np.zeros(n_frames, dtype=np.float32)
        best = None
        best_score = -1.0
        for start_f, end_f in runs:
            length = float(end_f - start_f + 1)
            local = float(np.mean(frame_scores[start_f : end_f + 1])) if end_f >= start_f else 0.0
            score = (0.7 * length) + (0.3 * local)
            if score > best_score:
                best_score = score
                best = (start_f, end_f)
        if best is not None:
            runs = [best]

    segments: list[np.ndarray] = []
    for start_f, end_f in runs:
        start = max(0, start_f * HOP_LENGTH)
        end = min(audio.shape[0], end_f * HOP_LENGTH + N_FFT)
        if end <= start:
            continue
        seg = np.asarray(audio[start:end], dtype=np.float32)
        if seg.size > 0:
            segments.append(seg)
    if not segments:
        return np.zeros(0, dtype=np.float32)

    fade_len = int((0.0 if identity_boost else 0.01) * sample_rate)
    out = segments[0].copy()
    for seg in segments[1:]:
        if fade_len <= 0 or out.size < fade_len or seg.size < fade_len:
            out = np.concatenate([out, seg])
            continue
        fade_out = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        cross = out[-fade_len:] * fade_out + seg[:fade_len] * fade_in
        out = np.concatenate([out[:-fade_len], cross, seg[fade_len:]])

    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 1.0:
        out = out / peak
    return out.astype(np.float32, copy=False)


def fingerprint_reference(
    audio: np.ndarray | None,
    zxx: np.ndarray,
    points: Sequence[ConstellationPoint],
    sample_rate: int,
    top_k: int = 320,
    formant_bands: Sequence[Tuple[float, float]] = DEFAULT_FORMANT_BANDS,
    identity_boost: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_frames = zxx.shape[1]
    density_scores = frame_formant_density(points, n_frames=n_frames, formant_bands=formant_bands)
    physics_scores = _physics_weighted_scores(zxx, density_scores, sample_rate=sample_rate, formant_bands=formant_bands)
    if identity_boost:
        top_k = max(int(top_k), 560)
    selected_frames = select_top_frames(physics_scores, top_k=top_k)
    if audio is not None:
        ref = _extract_reference_from_audio(
            np.asarray(audio, dtype=np.float32),
            selected_frames,
            sample_rate=sample_rate,
            n_frames=n_frames,
            pad=(9 if identity_boost else 3),
            identity_boost=identity_boost,
            frame_scores=physics_scores,
        )
    else:
        ref = reconstruct_reference(zxx, selected_frames, sample_rate=sample_rate)
    duration = float(ref.shape[0]) / float(sample_rate)
    if duration < 0.5:
        raise FingerprintError(
            "fingerprint reconstruction",
            duration,
            "Recovered too little voiced audio. Record longer or in a quieter space.",
        )
    return ref, density_scores, selected_frames
