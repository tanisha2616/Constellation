from __future__ import annotations

from typing import Dict

import numpy as np

from .io import load_audio
from .peaks import build_hash_set, compute_stft, extract_constellation_points


def _safe_float(x: float) -> float:
    return float(np.round(float(x), 6))


def _wave_metrics(audio: np.ndarray, sample_rate: int) -> Dict[str, float]:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return {"duration_sec": 0.0, "peak": 0.0, "rms": 0.0, "crest_factor": 0.0, "zcr": 0.0}
    peak = float(np.max(np.abs(arr)))
    rms = float(np.sqrt(np.mean(arr**2)))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(arr)).astype(np.float32))))
    crest = float(peak / max(rms, 1e-12))
    return {
        "duration_sec": _safe_float(arr.shape[0] / float(sample_rate)),
        "peak": _safe_float(peak),
        "rms": _safe_float(rms),
        "crest_factor": _safe_float(crest),
        "zcr": _safe_float(zcr),
    }


def _spectral_metrics(audio: np.ndarray, sample_rate: int) -> Dict[str, float]:
    zxx, freq_axis = compute_stft(np.asarray(audio, dtype=np.float32), sample_rate)
    power = (np.abs(zxx) ** 2).astype(np.float32) + 1e-12
    frame_power = np.sum(power, axis=0) + 1e-12
    centroid = np.sum(power * freq_axis[:, None], axis=0) / frame_power

    cumsum = np.cumsum(power, axis=0)
    target = 0.85 * cumsum[-1, :]
    rolloff_idx = np.argmax(cumsum >= target[None, :], axis=0)
    rolloff = freq_axis[rolloff_idx]

    flatness = np.exp(np.mean(np.log(power), axis=0)) / np.mean(power, axis=0)
    return {
        "spectral_centroid_hz": _safe_float(np.mean(centroid)),
        "spectral_rolloff_hz": _safe_float(np.mean(rolloff)),
        "spectral_flatness": _safe_float(np.mean(flatness)),
    }


def _constellation_hashes(audio: np.ndarray, sample_rate: int) -> set[int]:
    zxx, _ = compute_stft(np.asarray(audio, dtype=np.float32), sample_rate)
    points = extract_constellation_points(zxx, sample_rate=sample_rate, neighborhood=15, threshold_db=5.0, max_peaks=1400)
    return build_hash_set(points)


def compare_audio(reference_audio: np.ndarray, candidate_audio: np.ndarray, sample_rate: int = 22050) -> Dict[str, float]:
    ref = np.asarray(reference_audio, dtype=np.float32)
    cand = np.asarray(candidate_audio, dtype=np.float32)

    ref_wave = _wave_metrics(ref, sample_rate)
    cand_wave = _wave_metrics(cand, sample_rate)
    ref_spec = _spectral_metrics(ref, sample_rate)
    cand_spec = _spectral_metrics(cand, sample_rate)

    ref_hash = _constellation_hashes(ref, sample_rate)
    cand_hash = _constellation_hashes(cand, sample_rate)
    hash_overlap = float(len(ref_hash.intersection(cand_hash))) / float(max(len(ref_hash), 1))

    z_ref, _ = compute_stft(ref, sample_rate)
    z_cand, _ = compute_stft(cand, sample_rate)
    p_ref = np.mean(np.abs(z_ref) ** 2, axis=1)
    p_cand = np.mean(np.abs(z_cand) ** 2, axis=1)
    p_ref = np.log(np.maximum(p_ref, 1e-12))
    p_cand = np.log(np.maximum(p_cand, 1e-12))
    spec_cos = float(np.dot(p_ref, p_cand) / (np.linalg.norm(p_ref) * np.linalg.norm(p_cand) + 1e-12))

    return {
        "hash_overlap": _safe_float(hash_overlap),
        "spectral_envelope_cosine": _safe_float(spec_cos),
        "reference_duration_sec": ref_wave["duration_sec"],
        "candidate_duration_sec": cand_wave["duration_sec"],
        "reference_rms": ref_wave["rms"],
        "candidate_rms": cand_wave["rms"],
        "reference_centroid_hz": ref_spec["spectral_centroid_hz"],
        "candidate_centroid_hz": cand_spec["spectral_centroid_hz"],
        "reference_flatness": ref_spec["spectral_flatness"],
        "candidate_flatness": cand_spec["spectral_flatness"],
    }


def compare_audio_files(reference_path: str, candidate_path: str) -> Dict[str, float]:
    ref_audio, sr_ref, _ = load_audio(reference_path)
    cand_audio, sr_cand, _ = load_audio(candidate_path)
    if sr_ref != sr_cand:
        raise ValueError(f"Sample-rate mismatch: {sr_ref} vs {sr_cand}")
    return compare_audio(ref_audio, cand_audio, sample_rate=sr_ref)
