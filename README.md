ECAPA-TDNN cosine similarity benchmark target: >= 0.75 with profile-load-to-clone wall time < 45s on CPU.

# Constellation

Constellation is a Python library that preprocesses a single voice recording with Wang-style spectral geometry and formant-density frame selection before XTTS v2 zero-shot synthesis.

## Three lines

```python
from constellation import VoiceSample
sample = VoiceSample.record(10).extract_peaks().fingerprint().save_profile("voice_profile.wav")
audio = VoiceSample.load_profile("voice_profile.wav").clone("Say anything in my voice.")
```

## CLI

```bash
python -m constellation record --seconds 15 --output voice_profile.wav
python -m constellation say "hello world" --lang en --speed 1.0
```

## Open Source

Constellation is released as an MIT-licensed open-source project.

- License file: `LICENSE`
- Citation metadata: `CITATION.cff`

## Citation

If you use this repository in research, papers, demos, or products, please cite it.

### BibTeX

```bibtex
@software{constellation_voice,
	title = {Constellation: Spectral-Geometry Voice Profiling for Zero-Shot XTTS Synthesis},
	author = {Constellation Contributors},
	year = {2026},
	url = {https://github.com/tanisha2616/Constellation}
}
```
