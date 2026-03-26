from __future__ import annotations

import os
import inspect
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import butter, filtfilt
from scipy.signal import resample_poly

from .exceptions import AudioError, SynthesisError
from .io import save_audio
from .peaks import build_hash_set, compute_stft, extract_constellation_points

XTTS_MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
_XTTS_SINGLETON = None
VC_MODEL_NAME = "voice_conversion_models/multilingual/vctk/freevc24"
_VC_SINGLETON = None


def _resolve_nested_vc_paths(root_dir: Path) -> tuple[str, str] | None:
    if not root_dir.exists():
        return None
    for cfg in root_dir.rglob("config.json"):
        model = cfg.parent / "model.pth"
        if model.exists():
            return str(model), str(cfg)
    return None


def _prepare_speaker_reference(reference: np.ndarray, sample_rate: int = 22050) -> np.ndarray:
    ref = np.asarray(reference, dtype=np.float32).squeeze()
    if ref.ndim != 1 or ref.size == 0:
        raise SynthesisError("speaker reference", ref.shape if hasattr(ref, "shape") else "empty", "Record a valid voice profile first")

    gate = 10 ** (-45.0 / 20.0)
    voiced_idx = np.where(np.abs(ref) >= gate)[0]
    if voiced_idx.size > 0:
        start = int(voiced_idx[0])
        end = int(voiced_idx[-1]) + 1
        ref = ref[start:end]

    min_samples = int(1.2 * sample_rate)
    if ref.size < min_samples:
        raise SynthesisError(
            "speaker reference",
            float(ref.size) / float(sample_rate),
            "Reference too short after silence trim. Record at least 8-15 seconds of clear speech.",
        )

    rms = float(np.sqrt(np.mean(ref**2))) if ref.size else 0.0
    target_rms = 10 ** (-18.0 / 20.0)
    if rms > 1e-8:
        ref = ref * float(target_rms / rms)

    peak = float(np.max(np.abs(ref))) if ref.size else 0.0
    if peak > 0.98:
        ref = ref * float(0.98 / peak)
    return ref.astype(np.float32, copy=False)


def _postprocess_clone(audio: np.ndarray, sample_rate: int = 24000) -> np.ndarray:
    out = np.asarray(audio, dtype=np.float32)
    if out.size < 32:
        return out
    nyq = 0.5 * float(sample_rate)
    cutoff = min(7800.0, nyq * 0.95)
    b, a = butter(2, cutoff / nyq, btype="lowpass")
    filtered = filtfilt(b, a, out.astype(np.float64, copy=False)).astype(np.float32)
    peak = float(np.max(np.abs(filtered))) if filtered.size else 0.0
    if peak > 0.98:
        filtered = filtered * float(0.98 / peak)
    return filtered.astype(np.float32, copy=False)


def _resample_24000_to_22050(audio_24k: np.ndarray) -> np.ndarray:
    return resample_poly(np.asarray(audio_24k, dtype=np.float32), up=147, down=160).astype(np.float32)


def _spectral_signature(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, set[int], float]:
    zxx, _ = compute_stft(np.asarray(audio, dtype=np.float32), sample_rate)
    points = extract_constellation_points(zxx, sample_rate=sample_rate, neighborhood=15, threshold_db=5.0, max_peaks=1200)
    hashes = build_hash_set(points)
    frame_power = np.mean(np.abs(zxx) ** 2, axis=1).astype(np.float32)
    envelope = np.log(np.maximum(frame_power, 1e-12))
    flatness = float(np.exp(np.mean(np.log(np.maximum(frame_power, 1e-12)))) / np.maximum(np.mean(frame_power), 1e-12))
    return envelope, hashes, flatness


def _candidate_identity_score(candidate_24k: np.ndarray, ref_env: np.ndarray, ref_hashes: set[int], ref_flatness: float) -> float:
    cand_22k = _resample_24000_to_22050(candidate_24k)
    cand_env, cand_hashes, cand_flatness = _spectral_signature(cand_22k, sample_rate=22050)

    overlap = float(len(ref_hashes.intersection(cand_hashes))) / float(max(len(ref_hashes), 1))
    env_cos = float(np.dot(ref_env, cand_env) / (np.linalg.norm(ref_env) * np.linalg.norm(cand_env) + 1e-12))
    flat_penalty = min(abs(cand_flatness - ref_flatness) / 0.2, 1.0)

    score = (0.65 * overlap) + (0.30 * env_cos) + (0.05 * (1.0 - flat_penalty))
    return float(score)


def _xtts_kwargs(model, speed: float, identity_boost: bool = False) -> dict:
    try:
        params = set(inspect.signature(model.tts).parameters)
    except Exception:
        return {"speed": float(speed)}

    kwargs: dict = {"speed": float(speed)}
    if identity_boost:
        tuned = {
            "temperature": 0.42,
            "top_p": 0.72,
            "top_k": 24,
            "repetition_penalty": 8.0,
            "length_penalty": 1.0,
            "enable_text_splitting": False,
        }
    else:
        tuned = {
            "temperature": 0.55,
            "top_p": 0.82,
            "top_k": 40,
            "repetition_penalty": 6.0,
            "length_penalty": 1.0,
            "enable_text_splitting": False,
        }
    for key, value in tuned.items():
        if key in params:
            kwargs[key] = value
    return kwargs


def _supported_kwargs(model, base: dict) -> dict:
    try:
        params = set(inspect.signature(model.tts).parameters)
    except Exception:
        return dict(base)
    return {k: v for k, v in base.items() if k in params}


def get_tts_model():
    global _XTTS_SINGLETON
    if _XTTS_SINGLETON is not None:
        return _XTTS_SINGLETON
    try:
        from TTS.api import TTS

        _XTTS_SINGLETON = TTS(XTTS_MODEL_NAME)
        return _XTTS_SINGLETON
    except Exception as exc:
        raise SynthesisError(
            "xtts model load",
            XTTS_MODEL_NAME,
            "Download the model once with: tts --model_name tts_models/multilingual/multi-dataset/xtts_v2 --download_model",
        ) from exc


def get_vc_model():
    global _VC_SINGLETON
    if _VC_SINGLETON is not None:
        return _VC_SINGLETON
    try:
        from TTS.api import TTS

        _VC_SINGLETON = TTS(VC_MODEL_NAME)
        return _VC_SINGLETON
    except Exception as exc:
        local_root = Path.home() / "AppData" / "Local" / "tts" / "voice_conversion_models--multilingual--vctk--freevc24"
        resolved = _resolve_nested_vc_paths(local_root)
        if resolved is not None:
            try:
                from TTS.api import TTS

                model_path, config_path = resolved
                _VC_SINGLETON = TTS(model_path=model_path, config_path=config_path)
                return _VC_SINGLETON
            except Exception as exc2:
                raise SynthesisError(
                    "voice conversion model load",
                    VC_MODEL_NAME,
                    f"Found local model files but failed to load ({exc2})",
                ) from exc2

        raise SynthesisError(
            "voice conversion model load",
            VC_MODEL_NAME,
            "Download once with: tts --model_name voice_conversion_models/multilingual/vctk/freevc24",
        ) from exc


def _run_voice_conversion(source_24k: np.ndarray, target_22k: np.ndarray) -> np.ndarray:
    vc_model = get_vc_model()
    src_path = None
    tgt_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as src:
            src_path = src.name
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tgt:
            tgt_path = tgt.name
        sf.write(src_path, np.asarray(source_24k, dtype=np.float32), 24000)
        sf.write(tgt_path, np.asarray(target_22k, dtype=np.float32), 22050)
        converted = vc_model.voice_conversion(source_wav=src_path, target_wav=tgt_path)
        out = np.asarray(converted, dtype=np.float32).squeeze()
        if out.ndim != 1 or out.size == 0:
            raise SynthesisError("voice conversion", "empty-output", "VC model returned invalid audio")
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > 0.98:
            out = out * float(0.98 / peak)
        return out.astype(np.float32, copy=False)
    finally:
        if src_path and os.path.exists(src_path):
            os.remove(src_path)
        if tgt_path and os.path.exists(tgt_path):
            os.remove(tgt_path)


def clone_voice(
    reference: np.ndarray,
    text: str,
    language: str = "en",
    speed: float = 1.0,
    identity_boost: bool = False,
    exact_match: bool = False,
) -> np.ndarray:
    model = get_tts_model()
    tmp_path = None
    try:
        prepared_ref = _prepare_speaker_reference(reference, sample_rate=22050)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        sf.write(tmp_path, prepared_ref, 22050)
        kwargs = _xtts_kwargs(model, speed=speed, identity_boost=identity_boost)

        if not identity_boost:
            audio = model.tts(text=text, speaker_wav=tmp_path, language=language, **kwargs)
            out = np.asarray(audio, dtype=np.float32)
            if exact_match:
                out = _run_voice_conversion(out, prepared_ref)
            else:
                out = _postprocess_clone(out, sample_rate=24000)
            return out.astype(np.float32, copy=False)

        ref_env, ref_hashes, ref_flatness = _spectral_signature(prepared_ref, sample_rate=22050)
        candidate_settings = [
            {"temperature": 0.35, "top_p": 0.60, "top_k": 10, "repetition_penalty": 9.0, "length_penalty": 1.0, "enable_text_splitting": False},
            {"temperature": 0.42, "top_p": 0.72, "top_k": 24, "repetition_penalty": 8.0, "length_penalty": 1.0, "enable_text_splitting": False},
            {"temperature": 0.50, "top_p": 0.80, "top_k": 36, "repetition_penalty": 7.0, "length_penalty": 1.0, "enable_text_splitting": False},
        ]

        best_audio = None
        best_score = -1e9
        for setting in candidate_settings:
            setting_with_speed = {"speed": float(speed), **setting}
            tts_kwargs = _supported_kwargs(model, setting_with_speed)
            cand = model.tts(text=text, speaker_wav=tmp_path, language=language, **tts_kwargs)
            cand_np = np.asarray(cand, dtype=np.float32)
            score = _candidate_identity_score(cand_np, ref_env=ref_env, ref_hashes=ref_hashes, ref_flatness=ref_flatness)
            if score > best_score:
                best_score = score
                best_audio = cand_np

        if best_audio is None:
            raise SynthesisError("xtts synthesis", "identity search", "No candidate audio produced")
        if exact_match:
            best_audio = _run_voice_conversion(best_audio, prepared_ref)
        return best_audio.astype(np.float32, copy=False)
    except SynthesisError:
        raise
    except Exception as exc:
        raise SynthesisError("xtts synthesis", text[:64], f"Check text/language/speed and model state ({exc})") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def play_audio(audio: np.ndarray, sample_rate: int = 24000) -> None:
    try:
        sd.play(np.asarray(audio, dtype=np.float32), samplerate=sample_rate)
        sd.wait()
    except Exception as exc:
        raise AudioError("audio play", sample_rate, f"Check playback device ({exc})") from exc


def save_output(audio: np.ndarray, path: str) -> None:
    save_audio(np.asarray(audio, dtype=np.float32), 24000, path)
