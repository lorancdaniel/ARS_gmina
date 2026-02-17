#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Tuple

from asr_core import AsrService, DEFAULT_MODEL, write_srt


def _output_paths(audio_path: Path, output_override: Optional[Path]) -> Tuple[Path, Path]:
    if output_override is None:
        base = audio_path.with_suffix("")
        return base.with_suffix(".txt"), base.with_suffix(".srt")

    out = output_override
    suffix = out.suffix.lower()
    if suffix == ".txt":
        return out, out.with_suffix(".srt")
    if suffix == ".srt":
        return out.with_suffix(".txt"), out
    return out.with_suffix(".txt"), out.with_suffix(".srt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audio -> TXT/SRT with local STT backend (MLX on macOS, CUDA/Whisper on Linux).",
    )
    parser.add_argument("audio", nargs="+", help="Path to audio file(s), e.g. .mp3/.wav/.m4a")
    parser.add_argument(
        "-o",
        "--output",
        help="Output path (single input only). Use .txt or .srt extension.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"ASR model id/path (default: {DEFAULT_MODEL})")
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=40.0,
        help="Chunk duration in seconds for long audio (default: 40.0)",
    )
    parser.add_argument("--no-srt", action="store_true", help="Generate only .txt (skip .srt)")
    parser.add_argument("--language", default=None, help="Optional language hint")
    parser.add_argument("--force-cpu", action="store_true", help="Force CPU mode")
    parser.add_argument("--max-chars", type=int, default=42, help="Max characters per subtitle line (default: 42)")
    parser.add_argument("--max-seconds", type=float, default=4.0, help="Max cue duration in seconds (default: 4.0)")
    parser.add_argument("--max-gap", type=float, default=0.9, help="Split cue on silence gap in seconds (default: 0.9)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_override = Path(args.output).expanduser() if args.output else None

    if output_override is not None and len(args.audio) != 1:
        print("`--output` can be used only with one input file.", file=sys.stderr)
        return 2

    want_srt = not args.no_srt
    service = AsrService(model_id=args.model, force_cpu=args.force_cpu, chunk_seconds=args.chunk_seconds)
    print(f"[INFO] Loading model `{args.model}` on {service.device} ({service.dtype})...", file=sys.stderr)
    service.ensure_loaded()
    print("[INFO] Model ready.", file=sys.stderr)

    exit_code = 0
    for audio_in in args.audio:
        audio_path = Path(audio_in).expanduser().resolve()
        if not audio_path.exists():
            print(f"[ERROR] File not found: {audio_path}", file=sys.stderr)
            exit_code = 1
            continue

        txt_path, srt_path = _output_paths(audio_path, output_override)
        txt_path.parent.mkdir(parents=True, exist_ok=True)
        srt_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"[INFO] Transcribing: {audio_path}", file=sys.stderr)
        result = service.transcribe_file(
            audio_path=audio_path,
            language=args.language,
            want_srt=want_srt,
            max_chars=args.max_chars,
            max_seconds=args.max_seconds,
            max_gap=args.max_gap,
            chunk_seconds=args.chunk_seconds,
        )

        transcript = result.text
        txt_path.write_text(transcript + ("\n" if transcript else ""), encoding="utf-8")
        print(f"[OK] TXT: {txt_path}")

        if want_srt:
            write_srt(srt_path, result.cues)
            print(f"[OK] SRT: {srt_path}")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
