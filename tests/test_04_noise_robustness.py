import numpy as np

from constellation.sample import VoiceSample


def _mix_noise_for_snr(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    sig_power = float(np.mean(signal**2))
    noise = rng.standard_normal(signal.shape[0]).astype(np.float32)
    noise_power = float(np.mean(noise**2))
    target_noise_power = sig_power / (10 ** (snr_db / 10.0))
    scaled_noise = noise * np.sqrt(target_noise_power / max(noise_power, 1e-12))
    return (signal + scaled_noise).astype(np.float32)


def test_hash_overlap_at_10db_snr():
    sr = 22050
    t = np.linspace(0, 10.0, int(10.0 * sr), endpoint=False)
    clean = (
        0.4 * np.sin(2 * np.pi * 220 * t)
        + 0.3 * np.sin(2 * np.pi * 660 * t)
        + 0.25 * np.sin(2 * np.pi * 1320 * t)
    ).astype(np.float32)

    rng = np.random.default_rng(42)
    noisy = _mix_noise_for_snr(clean, snr_db=10.0, rng=rng)

    clean_hashes = VoiceSample(audio=clean, sample_rate=sr).extract_peaks(threshold_db=3.0, max_peaks=1200).hash_set
    noisy_hashes = VoiceSample(audio=noisy, sample_rate=sr).extract_peaks(threshold_db=3.0, max_peaks=1200).hash_set

    overlap = len(clean_hashes.intersection(noisy_hashes)) / max(len(clean_hashes), 1)
    assert overlap >= 0.60
