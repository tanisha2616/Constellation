from __future__ import annotations

import argparse

from .analysis import compare_audio_files
from .exceptions import ConstellationError
from .sample import VoiceSample

SUPPORTED_LANGS = {
    "en",
    "es",
    "fr",
    "de",
    "it",
    "pt",
    "pl",
    "tr",
    "ru",
    "nl",
    "cs",
    "ar",
    "zh",
    "ja",
    "hu",
    "ko",
    "hi",
}


def run_record(args: argparse.Namespace) -> None:
    print("[record] Capturing reference audio...")
    sample = VoiceSample.record(seconds=args.seconds)
    print("[record] Transforming and extracting constellation peaks...")
    sample.extract_peaks()
    print("[record] Fingerprinting voiced/formant-rich frames...")
    sample.fingerprint(identity_boost=args.identity_boost)
    print("[record] Saving profile...")
    sample.save_profile(args.output)


def run_say(args: argparse.Namespace) -> None:
    print("[say] Loading profile...")
    sample = VoiceSample.load_profile(args.profile)
    print("[say] Synthesizing text...")
    audio = sample.clone(
        args.text,
        language=args.lang,
        speed=args.speed,
        identity_boost=args.identity_boost,
        exact_match=args.exact_match,
    )
    if args.out:
        print(f"[say] Saving output to {args.out}...")
        sample.save(audio, args.out)
    else:
        print("[say] Playing output...")
        sample.play(audio)


def run_analyze(args: argparse.Namespace) -> None:
    print("[analyze] Comparing reference and candidate audio...")
    metrics = compare_audio_files(args.reference, args.candidate)
    for key, value in metrics.items():
        print(f"{key}: {value}")

    if metrics["hash_overlap"] < 0.25:
        print("[analyze] Low hash overlap: clone may not be preserving speaker geometry.")
    if metrics["spectral_envelope_cosine"] < 0.85:
        print("[analyze] Spectral envelope mismatch: tone/accent identity drift is likely.")
    if metrics["candidate_flatness"] > metrics["reference_flatness"] + 0.08:
        print("[analyze] Candidate is spectrally flatter/noisier than reference (robotic tendency).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m constellation")
    sub = parser.add_subparsers(dest="command", required=True)

    p_rec = sub.add_parser("record", help="record, process, and save a reusable voice profile")
    p_rec.add_argument("--seconds", type=float, default=15.0)
    p_rec.add_argument("--output", type=str, default="voice_profile.wav")
    p_rec.add_argument("--identity-boost", action="store_true", help="retain longer contiguous voiced identity segments")
    p_rec.set_defaults(func=run_record)

    p_say = sub.add_parser("say", help="synthesize text from an existing voice profile")
    p_say.add_argument("text", type=str)
    p_say.add_argument("--profile", type=str, default="voice_profile.wav")
    p_say.add_argument("--lang", type=str, default="en", choices=sorted(SUPPORTED_LANGS))
    p_say.add_argument("--speed", type=float, default=1.0)
    p_say.add_argument("--out", type=str, default=None)
    p_say.add_argument("--identity-boost", action="store_true", help="maximize speaker likeness over stylistic variation")
    p_say.add_argument("--exact-match", action="store_true", help="apply voice conversion stage for closer timbre match")
    p_say.set_defaults(func=run_say)

    p_an = sub.add_parser("analyze", help="compare reference and clone physics/constellation similarity")
    p_an.add_argument("--reference", type=str, default="voice_profile.wav")
    p_an.add_argument("--candidate", type=str, default="clone.wav")
    p_an.set_defaults(func=run_analyze)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except ConstellationError as exc:
        print(f"[error] {exc}")
        raise SystemExit(1) from exc
    except KeyboardInterrupt:
        print("[error] Operation cancelled by user.")
        raise SystemExit(130)


if __name__ == "__main__":
    main()
