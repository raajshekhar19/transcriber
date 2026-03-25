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
        "--save", action="store_true", help="Save transcript to a text file"
    )

    args = parser.parse_args()

    if not os.path.exists(args.audio_file):
        print(f"[X] Error: File not found: {args.audio_file}")
        sys.exit(1)

    print(f"[*] Transcribing (optimized): {args.audio_file}")
    print("=" * 50)

    start_time = time.time()
    result = transcribe_file(args.audio_file)
    elapsed = time.time() - start_time

    if result.get("error"):
        print(f"[X] Error: {result['error']}")
        sys.exit(1)

    print(f"\n[?] Transcript ({result['duration']:.2f}s, {result['language']}):")
    print("-" * 50)
    print(result["transcript"])
    print("-" * 50)
    print(f"\n[+] Done! {len(result['transcript'])} characters in {elapsed:.1f}s")

    if args.save:
        output_path = os.path.splitext(args.audio_file)[0] + "_opt.txt"
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(result["transcript"])
        print(f"[>] Saved to: {output_path}")


if __name__ == "__main__":
    main()