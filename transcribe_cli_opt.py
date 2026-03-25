#!/usr/bin/env python
# transcribe_cli_opt.py
"""
CLI tool to transcribe audio files with optimized settings.
Usage: python transcribe_cli_opt.py <audio_file> [--save]
"""
import os
import sys
import argparse
import time

# Add backend to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from transcribe_opt import transcribe_file


def main():
    parser = argparse.ArgumentParser(description="Transcribe audio files (optimized)")
    parser.add_argument(
        "audio_file", help="Path to audio file (mp3, wav, m4a, ogg, flac, webm)"
    )
    parser.add_argument(
        "--save", action="store_true", help="Save transcript to a text file (default: yes)"
    )
    parser.add_argument(
        "--model", default=None, help="Whisper model name (default: medium)"
    )
    parser.add_argument(
        "--output", "-o", default=None, help="Output file path (default: <audio>_transcript.txt)"
    )

    args = parser.parse_args()

    if not os.path.exists(args.audio_file):
        print(f"[X] Error: File not found: {args.audio_file}")
        sys.exit(1)

    print(f"[*] Transcribing (optimized): {args.audio_file}")
    print("=" * 50)

    start_time = time.time()
    result = transcribe_file(args.audio_file, model_name=args.model)
    elapsed = time.time() - start_time

    if result.get("error"):
        print(f"[X] Error: {result['error']}")
        sys.exit(1)

    transcript = result.get("transcript", "")

    # Determine output path
    if args.output:
        output_path = args.output
    else:
        base = os.path.splitext(args.audio_file)[0]
        output_path = base + "_transcript.txt"

    # Always save to file (default behavior)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(transcript)

    print(f"[+] Done! {len(transcript)} chars in {elapsed:.1f}s")
    print(f"[>] Transcript saved to: {output_path}")


if __name__ == "__main__":
    main()