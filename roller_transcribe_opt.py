""" # transcribe_opt.py
"""
Optimized transcription for 4GB GPU + lecture audio.

Key optimizations:
1. int8 compute on GPU (saves ~2GB VRAM vs float16)
2. Silence-based chunking (keeps sentences intact)
3. Optimized two-pass with higher threshold
4. Smart overlap resolution for merging chunks
"""

import os
import re
import sys
import tempfile
from typing import Optional
from pathlib import Path

# Fix Windows console Unicode output
if sys.platform == "win32":
    try:
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass  # Not all environments have buffer

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

MIN_CHARS_RATIO = 0.60  # Skip pass 2 if >60% yield (was 25%)
EXPECTED_CPS = 8.0

# -----------------------------------------------------------------------------
# Hallucination phrases (light filter)
# -----------------------------------------------------------------------------

_HALLUCINATION_RE = re.compile(
    r"("
    r"thank you for watching|thanks for watching|please subscribe|"
    r"like and subscribe|see you next time|don't forget to subscribe|"
    r"smash the like button|hit the bell|leave a comment|"
    r"♪|🎵"
    r")",
    re.IGNORECASE,
)

_REPEATED_WORD_RE = re.compile(r"\b(\w+)(\s+\1){2,}\b", re.IGNORECASE)

# -----------------------------------------------------------------------------
# Prompt
# -----------------------------------------------------------------------------

INITIAL_PROMPT = (
    "This is a university lecture in English with some Hindi words. "
)

# -----------------------------------------------------------------------------
# Silence-based chunking
# -----------------------------------------------------------------------------

def _split_by_silence(
    audio_path: str,
    silence_thresh_db: float = -40.0,
    min_silence_len_ms: int = 2000,
    keep_padding_ms: int = 500,
) -> list[dict]:
    """
    Split audio by natural silence boundaries instead of fixed time chunks.
    Returns list of dicts: {'path': str, 'start_ms': int, 'end_ms': int}
    """
    from pydub import AudioSegment
    from pydub.silence import split_on_silence

    audio = AudioSegment.from_file(audio_path)
    total_len = len(audio)

    chunks = split_on_silence(
        audio,
        min_silence_len=min_silence_len_ms,
        silence_thresh=silence_thresh_db,
        keep_silence=keep_padding_ms,
    )

    if not chunks:
        return [{'path': audio_path, 'start_ms': 0, 'end_ms': total_len}]

    result = []
    current_pos = 0

    for i, chunk in enumerate(chunks):
        start_ms = current_pos
        end_ms = start_ms + len(chunk)

        # Export chunk to temp file
        with tempfile.NamedTemporaryFile(
            suffix='.wav', delete=False
        ) as tmp:
            chunk.export(tmp.name, format='wav')
            result.append({
                'path': tmp.name,
                'start_ms': start_ms,
                'end_ms': end_ms,
            })

        current_pos = end_ms

    return result


def _find_best_overlap(text1: str, text2: str, min_match_len: int = 20) -> int:
    """
    Find the best overlap between end of text1 and start of text2.
    Returns the index in text2 where overlap ends (0 means no overlap found).
    Uses word-level matching for better natural language results.
    """
    if not text1 or not text2:
        return 0

    words1 = text1.split()
    words2 = text2.split()

    if len(words1) < 3 or len(words2) < 3:
        return 0

    # Try matching from longest to shortest (word-level)
    for overlap_len in range(min(len(words1), len(words2)), 2, -1):
        # Check if last N words of text1 match first N words of text2
        suffix_words = words1[-overlap_len:]
        prefix_words = words2[:overlap_len]

        if suffix_words == prefix_words:
            # Found match - return byte offset in text2 where overlap ends
            prefix_text = " ".join(prefix_words)
            idx = text2.find(prefix_text)
            if idx >= 0:
                return idx + len(prefix_text)

    # Fallback: try character-level matching for partial word matches
    text1_lower = text1.lower()
    text2_lower = text2.lower()

    for match_len in range(min(len(text1), len(text2)), 10, -1):
        suffix = text1_lower[-match_len:]
        idx = text2_lower.find(suffix)
        if idx >= 0:
            return idx + match_len

    return 0


def _merge_chunks(
    chunk_results: list[dict],
    overlap_ms: int = 500,
) -> str:
    """
    Merge transcribed chunks with overlap resolution.
    Uses text matching to find and remove duplicate overlapping regions.
    """
    if not chunk_results:
        return ""

    if len(chunk_results) == 1:
        return chunk_results[0]['text']

    merged = chunk_results[0]['text']

    for i in range(1, len(chunk_results)):
        next_text = chunk_results[i]['text']
        if not next_text:
            continue

        # Find best overlap
        overlap_idx = _find_best_overlap(merged, next_text)

        if overlap_idx > 0:
            # Remove overlapping portion from next_text and merge
            next_text = next_text[overlap_idx:].strip()
            if merged and next_text and not merged.endswith((' ', '.', ',', '!', '?')):
                merged += " " + next_text
            else:
                merged += " " + next_text
        else:
            # No overlap found - add with space
            merged += " " + next_text

    return merged


# -----------------------------------------------------------------------------
# Post-processing (light)
# -----------------------------------------------------------------------------

def _postprocess(text: str) -> str:
    if not text:
        return text

    # Light hallucination filter
    text = _HALLUCINATION_RE.sub("", text)

    # Remove repeated words
    text = _REPEATED_WORD_RE.sub(lambda m: m.group(1), text)

    # Clean up whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


# -----------------------------------------------------------------------------
# Single chunk transcription
# -----------------------------------------------------------------------------

def _transcribe_chunk(
    model,
    audio_path: str,
    no_speech_threshold: float,
    log_prob_threshold: float,
    temperature,
    initial_prompt: str,
) -> tuple[list[str], object, int]:
    """
    Transcribe a single chunk with given parameters.
    """
    segments_iter, info = model.transcribe(
        audio_path,
        language="en",
        beam_size=5,
        temperature=temperature,
        condition_on_previous_text=False,
        initial_prompt=initial_prompt,
        no_speech_threshold=no_speech_threshold,
        hallucination_silence_threshold=1.0,
        log_prob_threshold=log_prob_threshold,
        vad_filter=True,
        vad_parameters=dict(
            threshold=0.45,
            min_silence_duration_ms=400,
            speech_pad_ms=150,
            min_speech_duration_ms=600,
            max_speech_duration_s=28.0,
        ),
    )

    parts = []
    rejected = 0
    for seg in segments_iter:
        text = seg.text.strip()
        if not text:
            continue
        if seg.no_speech_prob > no_speech_threshold:
            rejected += 1
            continue
        parts.append(text)

    return parts, info, rejected


# -----------------------------------------------------------------------------
# Main API
# -----------------------------------------------------------------------------

def transcribe_file(file_path: str, model_name: Optional[str] = None) -> dict:
    """
    Optimized transcription for 4GB GPU + lecture audio.

    Strategy:
    1. Split audio by silence (natural boundaries)
    2. Transcribe each chunk with optimized two-pass
    3. Merge results with overlap handling

    Parameters
    ----------
    file_path : audio file path
    model_name : Whisper model (default: medium)

    Returns
    -------
    dict: transcript, duration, language, error
    """
    try:
        import faster_whisper
    except ImportError:
        return {
            "error": "faster-whisper not installed. Run: pip install faster-whisper",
            "transcript": "",
            "duration": 0,
        }

    if not os.path.exists(file_path):
        return {"error": f"File not found: {file_path}", "transcript": "", "duration": 0}

    # Model setup
    if model_name is None:
        model_name = os.getenv("TRANSCRIBER_MODEL", "medium")

    # KEY OPTIMIZATION: int8 on GPU instead of float16
    device = os.getenv("TRANSCRIBER_DEVICE", "cuda")
    compute = "int8" if device == "cuda" else "int8"

    print(f"[*] Loading Whisper '{model_name}' on {device} ({compute})...")

    try:
        model = faster_whisper.WhisperModel(
            model_name, device=device, compute_type=compute
        )
    except Exception as e:
        print(f"⚠️  GPU load failed ({e}), falling back to CPU...")
        device = "cpu"
        compute = "int8"
        model = faster_whisper.WhisperModel(
            model_name, device="cpu", compute_type="int8"
        )

    # Get audio duration first
    from pydub import AudioSegment
    audio = AudioSegment.from_file(file_path)
    total_duration_s = len(audio) / 1000
    print(f"📊 Audio duration: {total_duration_s:.1f}s ({total_duration_s/60:.1f} min)")
    print(f"📂 Splitting by silence...")

    # Split by silence
    chunks = _split_by_silence(file_path)
    print(f"📂 Split into {len(chunks)} natural chunks")

    try:
        all_parts = []
        total_rejected = 0
        last_chunk_text = ""

        # For ETA calculation
        import time
        chunk_times = []
        start_time = time.time()

        # Process each chunk
        for i, chunk in enumerate(chunks):
            chunk_start = time.time()

            # Calculate ETA
            if i > 0:
                avg_time = sum(chunk_times) / len(chunk_times)
                remaining = len(chunks) - i
                eta_seconds = avg_time * remaining
                eta_str = f"{int(eta_seconds//60)}m {int(eta_seconds%60)}s"
                progress_pct = (i / len(chunks)) * 100
                print(f"\n[*] Chunk {i+1}/{len(chunks)} ({chunk['end_ms']-chunk['start_ms']:.0f}ms) | Progress: {progress_pct:.0f}% | ETA: {eta_str}")
            else:
                print(f"\n[*] Chunk {i+1}/{len(chunks)} ({chunk['end_ms']-chunk['start_ms']:.0f}ms)")

            # Build prompt with cross-chunk context (last 50 chars from previous chunk)
            context_prompt = INITIAL_PROMPT
            if last_chunk_text:
                # Use last 50 chars to maintain continuity
                context_suffix = last_chunk_text[-50:] if len(last_chunk_text) > 50 else last_chunk_text
                context_prompt = f"{INITIAL_PROMPT} Continue: ...{context_suffix}"

            # Pass 1: aggressive
            parts1, info, rejected1 = _transcribe_chunk(
                model,
                chunk['path'],
                no_speech_threshold=0.65,  # Higher = less aggressive
                log_prob_threshold=-1.5,
                temperature=0.0,
                initial_prompt=context_prompt,
            )
            raw1 = " ".join(parts1).strip()

            expected_chars = (chunk['end_ms'] - chunk['start_ms']) / 1000 * EXPECTED_CPS
            ratio = len(raw1) / max(expected_chars, 1)

            # Pass 2 only if needed
            if ratio < MIN_CHARS_RATIO:
                print(f"   Pass 1 yield low ({ratio:.2f}), trying Pass 2...")
                parts2, _, rejected2 = _transcribe_chunk(
                    model,
                    chunk['path'],
                    no_speech_threshold=0.80,
                    log_prob_threshold=-2.0,
                    temperature=[0.0, 0.3],
                    initial_prompt=context_prompt,
                )
                raw2 = " ".join(parts2).strip()
                # Use whichever pass yielded more content
                if len(raw2) > len(raw1):
                    raw = raw2
                    rejected = rejected2
                else:
                    raw = raw1
                    rejected = rejected1
            else:
                raw = raw1
                rejected = rejected1

            all_parts.append({
                'text': raw,
                'start_ms': chunk['start_ms'],
                'end_ms': chunk['end_ms'],
            })
            last_chunk_text = raw  # Store for next chunk's context
            total_rejected += rejected

            # Track chunk processing time for ETA
            chunk_times.append(time.time() - chunk_start)

            print(f"   ✅ {len(raw)} chars, {rejected} rejected")

        # Merge chunks
        print("\n🔗 Merging chunks...")
        raw = _merge_chunks(all_parts)

        # Post-process
        clean = _postprocess(raw)
        removed_chars = len(raw) - len(clean)
        if removed_chars > 0:
            print(f"🧹 Post-processing removed {removed_chars} chars")

        # Stats
        print(f"\n📊 Final stats:")
        print(f"   Chunks processed: {len(chunks)}")
        print(f"   Total rejected:  {total_rejected}")
        print(f"   Transcript:     {len(clean)} chars")
        print(f"   Chars/sec:      {len(clean)/max(total_duration_s, 1):.2f}")

        return {
            "transcript": clean,
            "duration": total_duration_s,
            "language": "en",
            "error": None,
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": str(e), "transcript": "", "duration": 0}

    finally:
        # Cleanup temp chunk files
        for chunk in chunks:
            if os.path.exists(chunk['path']) and chunk['path'] != file_path:
                try:
                    os.unlink(chunk['path'])
                except:
                    pass """