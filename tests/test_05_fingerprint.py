import numpy as np

from constellation.sample import VoiceSample


def test_fingerprint_reference_and_density_quality():
    sr = 22050
    t = np.linspace(0, 10.0, int(10.0 * sr), endpoint=False)
    x = (
        0.5 * np.sin(2 * np.pi * 220 * t)
        + 0.35 * np.sin(2 * np.pi * 880 * t)
        + 0.25 * np.sin(2 * np.pi * 1760 * t)
    ).astype(np.float32)

    sample = VoiceSample(audio=x, sample_rate=sr).extract_peaks(threshold_db=4.0, max_peaks=1500).fingerprint(top_k=200)
    assert sample.reference is not None
    assert sample.reference.shape[0] / sr >= 0.5

    selected = sample.selected_frames
    scores = sample.formant_scores
    mask = np.ones(scores.shape[0], dtype=bool)
    mask[selected] = False
    rejected = np.where(mask)[0]
    if rejected.size > 0:
        assert float(scores[selected].mean()) >= float(scores[rejected].mean())
