# Constellation

![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Status](https://img.shields.io/badge/status-active-success.svg)

Constellation is a lightweight Python library for voice cloning that uses Shazam-style spectral geometry as a preprocessing layer before XTTS v2 synthesis.

It is designed for researchers and builders who want a practical, chainable API with minimal setup and strong defaults.

## Why Constellation

- One central object (`VoiceSample`) for the full workflow
- Physics-aware preprocessing to improve speaker conditioning quality
- Lazy pipeline with sensible defaults and optional strict identity controls
- Reusable voice profiles with one recording and no model fine-tuning

## Features

- Record from microphone or load from disk (`wav`, `flac`, `ogg`, `mp3` + common compressed formats)
- Convert all references to mono `float32` at `22050 Hz`
- Compute STFT and Wang-style constellation peaks
- Build spectral-geometry hashes (`f1`, `f2`, `Δt`) for robust comparison
- Select voiced/formant-rich segments for speaker conditioning
- Synthesize with XTTS v2 zero-shot cloning
- Optional strict modes: `--identity-boost`, `--exact-match`
- Compare reference vs clone using waveform/spectral/hash diagnostics

## Installation

```bash
pip install -e .
```

For development:

```bash
git clone https://github.com/tanisha2616/Constellation.git
cd Constellation
pip install -e .[dev]
```

For XTTS runtime compatibility, use Python `3.11` in practice.

## Quick Start

```python
from constellation import VoiceSample

sample = VoiceSample.record(15).extract_peaks().fingerprint()
sample.save_profile("voice_profile.wav")

audio = VoiceSample.load_profile("voice_profile.wav").clone("Say anything in my voice.")
```

## CLI

Record and save profile:

```bash
python -m constellation record --seconds 15 --output voice_profile.wav
```

Synthesize speech:

```bash
python -m constellation say "The quick brown fox jumps over the lazy dog." --lang en --speed 0.9 --out clone.wav
```

Strict identity-focused run:

```bash
python -m constellation say "hello" --identity-boost --exact-match --out clone.wav
```

Compare clone against reference:

```bash
python -m constellation analyze --reference voice_profile.wav --candidate clone.wav
```

## API Overview

### VoiceSample

`VoiceSample` is the core object for all stages.

Primary attributes:

- `audio`, `sample_rate`, `path`
- `stft`, `freq_axis`
- `constellation`, `hash_set`
- `reference`

Direct construction is also supported:

```python
sample = VoiceSample(audio=arr, sample_rate=22050)
```

### Core Operations

Pipeline steps:

- `sample.transform()`
- `sample.extract_peaks(...)`
- `sample.fingerprint(...)`
- `sample.clone(text, language="en", speed=1.0, identity_boost=False, exact_match=False)`

Persistence and playback:

- `sample.save_profile(path)`
- `VoiceSample.load_profile(path)`
- `sample.save(audio, path)`
- `sample.play(audio)`

## Supported Languages

`en`, `es`, `fr`, `de`, `it`, `pt`, `pl`, `tr`, `ru`, `nl`, `cs`, `ar`, `zh`, `ja`, `hu`, `ko`, `hi`

## Error Model

All custom exceptions inherit from `ConstellationError`:

- `AudioError`
- `TransformError`
- `PeakError`
- `FingerprintError`
- `SynthesisError`
- `PlotError`

Errors include operation context and actionable guidance.

## Development

Run tests:

```bash
pytest
```

Project layout:

```text
constellation/
	sample.py
	io.py
	peaks.py
	fingerprint.py
	synthesis.py
	analysis.py
	plot.py
	exceptions.py
	__main__.py
tests/
```

## Citation

If you use Constellation in research or demos, please cite using `CITATION.cff`.

Example BibTeX:

```bibtex
@software{constellation_voice,
	title = {Constellation: Spectral-Geometry Voice Profiling for Zero-Shot XTTS Synthesis},
	author = {Constellation Contributors},
	year = {2026},
	version = {0.1.0},
	url = {https://github.com/tanisha2616/Constellation}
}
```

## License

MIT. See `LICENSE`.
