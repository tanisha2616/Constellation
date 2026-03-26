from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from .exceptions import PlotError


def plot_spectrogram(stft_matrix: np.ndarray, sample_rate: int, hop_length: int, title: str = "Spectrogram"):
    if stft_matrix is None:
        raise PlotError("plot spectrogram", stft_matrix, "Run transform() first")
    power = np.abs(stft_matrix) ** 2
    db = 10.0 * np.log10(np.maximum(power, 1e-12))
    fig, ax = plt.subplots(figsize=(10, 4))
    extent = [0, db.shape[1] * hop_length / sample_rate, 0, sample_rate / 2]
    im = ax.imshow(db, origin="lower", aspect="auto", extent=extent, cmap="magma")
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    fig.colorbar(im, ax=ax, label="Power (dB)")
    fig.tight_layout()
    return fig, ax


def plot_constellation(stft_matrix: np.ndarray, points, sample_rate: int, hop_length: int):
    fig, ax = plot_spectrogram(stft_matrix, sample_rate, hop_length, title="Constellation")
    if points is None:
        raise PlotError("plot constellation", points, "Run extract_peaks() first")
    times = [p.time_frame * hop_length / sample_rate for p in points]
    freqs = [p.freq_hz for p in points]
    ax.scatter(times, freqs, s=8, c="cyan", alpha=0.8)
    return fig, ax
