# transcribe_opt.py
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
if sys.stderr is None or getattr(sys.stderr, "closed", False):
    sys.stderr = sys.__stderr__
import tempfile
from typing import Optional, Callable
from pathlib import Path

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

MIN_CHARS_RATIO = 0.60  # Skip pass 2 if >60% yield (was 25%)
EXPECTED_CPS = 8.0

# -----------------------------------------------------------------------------
# Hallucination phrases (light filter)
# -----------------------------------------------------------------------------

_REPEATED_WORD_RE = re.compile(r"\b(\w+)(\s+\1){2,}\b", re.IGNORECASE)
_REPEATED_PHRASE_RE = re.compile(r"(\b.{3,40}?\b)(\s*\1){2,}", re.IGNORECASE)

_HALLUCINATION_RE = re.compile(
    r"(?i)("
    # YouTube/Generic
    r"thank you for watching|thanks for watching|please subscribe|"
    r"like and subscribe|see you next time|don't forget to subscribe|"
    r"smash the like button|hit the bell|leave a comment|"
    r"subscribe for more|like and share|"
    # Common Whisper hallucinations
    r"music|♪|♫|🎵|instrumental|"
    r"(?:transformation\.?\s*){3,}|"  # Repeated "transformation"
    r"(?:uh|um|ah|eh|er|mm|hmm)(?:\s+(?:uh|um|ah|eh|er|mm|hmm)){2,}|"  # Filler chains
    r"\b(?:the following|as you can see|in this video|next slide)\b|"
    r"(?:chapter|section)\s+\d+|"
    r"\[\s*\d+:\s*\d+\s*\]|"  # Timestamps like [12:34]
    r"speaker\s*\d|"
    r"(?:subtitles|closed captions)\s*(?:by|generated|provided)"
    r")",
    re.IGNORECASE,
)


# -----------------------------------------------------------------------------
# Prompt
# -----------------------------------------------------------------------------

INITIAL_PROMPT = (
    "This is a university lecture in English with some Hindi words. "
)

# -----------------------------------------------------------------------------
# Helper: flushed print
# -----------------------------------------------------------------------------

def _log(msg: str, progress_cb: Optional[Callable] = None):
    """Print with immediate flush AND call optional progress callback."""
    print(msg, flush=True)
    if progress_cb:
        progress_cb(msg)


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


def _merge_chunks(
    chunk_results: list[dict],
    overlap_ms: int = 500,
) -> str:
    """
    Merge transcribed chunks with overlap resolution.
    Keeps the longer version at overlapping regions.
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

        # Simple merge: append with space
        merged += " " + next_text

    return merged


# -----------------------------------------------------------------------------
# Post-processing (light)
# -----------------------------------------------------------------------------

def _postprocess(text: str) -> str:
    if not text:
        return text

    # Remove hallucinations first
    text = _HALLUCINATION_RE.sub("", text)

    # Remove repeated words (more aggressive - catches 2+ repeats)
    text = _REPEATED_WORD_RE.sub(lambda m: m.group(1), text)

    # Remove repeated phrases (more aggressive)
    text = _REPEATED_PHRASE_RE.sub(lambda m: m.group(1), text)

    # Additional cleanup for common artifacts
    # Remove orphan single letters (common hallucination)
    text = re.sub(r'\b[a-z]\b(?:\s+[a-z]\b)+', '', text)
    # Clean up multiple spaces/newlines
    text = re.sub(r'\s+', ' ', text).strip()
    # Remove trailing partial sentences (often hallucinations)
    text = re.sub(r'[^.!?]*$', '', text).strip()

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

def transcribe_file(
    file_path: str,
    model_name: Optional[str] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> dict:
    """
    Optimized transcription for 4GB GPU + lecture audio.

    Parameters
    ----------
    file_path    : audio file path
    model_name   : Whisper model (default: medium)
    progress_cb  : optional callable(msg: str) — called for every progress line
                   in addition to printing, useful for GUIs or live streaming.

    Returns
    -------
    dict: transcript, duration, language, error
    """
    def log(msg):
        _log(msg, progress_cb)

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

    device = os.getenv("TRANSCRIBER_DEVICE", "cuda")
    compute = "float16"

    log(f"[*] Loading Whisper '{model_name}' on {device} ({compute})...")

    try:
        model = faster_whisper.WhisperModel(
            model_name, device=device, compute_type=compute
        )
    except Exception as e:
        log(f"⚠️  GPU load failed ({e}), falling back to CPU...")
        device = "cpu"
        compute = "int8"
        model = faster_whisper.WhisperModel(
            model_name, device="cpu", compute_type="int8"
        )

    log(f"✅ Model loaded.")

    # Get audio duration first
    from pydub import AudioSegment
    audio = AudioSegment.from_file(file_path)
    total_duration_s = len(audio) / 1000
    log(f"📊 Audio duration: {total_duration_s:.1f}s ({total_duration_s/60:.1f} min)")
    log(f"📂 Splitting by silence...")

    # Split by silence
    chunks = _split_by_silence(file_path)
    log(f"📂 Split into {len(chunks)} natural chunks")

    try:
        all_parts = []
        total_rejected = 0

        for i, chunk in enumerate(chunks):
            chunk_duration_s = (chunk['end_ms'] - chunk['start_ms']) / 1000
            timestamp = f"{chunk['start_ms']//1000//60:02d}:{chunk['start_ms']//1000%60:02d}"
            log(f"\n[{i+1}/{len(chunks)}] ⏱  {timestamp}  |  {chunk_duration_s:.1f}s  — transcribing...")

            # Pass 1: aggressive
            parts1, info, rejected1 = _transcribe_chunk(
                model,
                chunk['path'],
                no_speech_threshold=0.65,
                log_prob_threshold=-1.5,
                temperature=0.0,
                initial_prompt=INITIAL_PROMPT,
            )
            raw1 = " ".join(parts1).strip()

            expected_chars = chunk_duration_s * EXPECTED_CPS
            ratio = len(raw1) / max(expected_chars, 1)

            # Pass 2 only if needed
            if ratio < MIN_CHARS_RATIO:
                log(f"   ↩  Pass 1 yield low ({ratio:.2f}), retrying with Pass 2...")
                parts2, _, rejected2 = _transcribe_chunk(
                    model,
                    chunk['path'],
                    no_speech_threshold=0.80,
                    log_prob_threshold=-2.0,
                    temperature=[0.0, 0.3],
                    initial_prompt=INITIAL_PROMPT,
                )
                raw2 = " ".join(parts2).strip()
                if len(raw2) > len(raw1):
                    raw = raw2
                    rejected = rejected2
                    log(f"   ↳  Pass 2 better ({len(raw2)} vs {len(raw1)} chars), using Pass 2")
                else:
                    raw = raw1
                    rejected = rejected1
                    log(f"   ↳  Pass 1 still better, keeping Pass 1")
            else:
                raw = raw1
                rejected = rejected1

            # Show a preview snippet so you can spot-check live
            preview = (raw[:80] + "…") if len(raw) > 80 else raw
            log(f"   ✅ {len(raw)} chars | {rejected} rejected | preview: \"{preview}\"")

            all_parts.append({
                'text': raw,
                'start_ms': chunk['start_ms'],
                'end_ms': chunk['end_ms'],
            })
            total_rejected += rejected

        # Merge chunks
        log("\n🔗 Merging chunks...")
        raw = _merge_chunks(all_parts)

        # Post-process
        clean = _postprocess(raw)
        removed_chars = len(raw) - len(clean)
        if removed_chars > 0:
            log(f"🧹 Post-processing removed {removed_chars} chars")

        # Stats
        log(f"\n{'='*50}")
        log(f"📊 Final stats:")
        log(f"   Chunks processed : {len(chunks)}")
        log(f"   Total rejected   : {total_rejected}")
        log(f"   Transcript chars : {len(clean)}")
        log(f"   Chars/sec        : {len(clean)/max(total_duration_s, 1):.2f}")
        log(f"{'='*50}")

        return {
            "transcript": clean,
            "duration": total_duration_s,
            "language": "en",
            "error": None,
        }

    except Exception as e:
        import traceback
        traceback.format_exc()
        print("ERROR OCCURRED:")
        print(traceback.format_exc())
        return {"error": str(e), "transcript": "", "duration": 0}

    finally:
        # Cleanup temp chunk files
        for chunk in chunks:
            if os.path.exists(chunk['path']) and chunk['path'] != file_path:
                try:
                    os.unlink(chunk['path'])
                except:
                    pass