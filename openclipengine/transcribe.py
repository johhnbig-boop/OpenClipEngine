"""Local speech-to-text with faster-whisper (int8 on CPU, model loaded once).
Audio is decoded by ffmpeg into numpy (avoids faster-whisper's PyAV loader).
Results are cached on disk keyed by file identity + window + model."""
import hashlib
import json
import os
import subprocess

import numpy as np

from pathlib import Path

MODEL_NAME = os.environ.get("OPENCLIPENGINE_WHISPER", "small")  # 'small' (accurate) or 'base' (faster)
_model = None


class TranscriptionError(RuntimeError):
    pass


def _get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        _model = WhisperModel(MODEL_NAME, device="cpu", compute_type="int8", cpu_threads=4)
    return _model


def _cache_file(path, start, dur):
    st = os.stat(path)
    key = f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime}|{start:.2f}|{dur:.2f}|{MODEL_NAME}|v2"
    d = Path(os.environ.get("OPENCLIPENGINE_CACHE", str(Path.home() / ".cache" / "openclipengine"))) / "transcripts"
    d.mkdir(parents=True, exist_ok=True)
    return d / (hashlib.sha1(key.encode()).hexdigest() + ".json")


def transcribe_window(path, start, dur):
    """Return word list [{start,end,word}] with times relative to the window start."""
    if dur <= 0:
        raise TranscriptionError(f"invalid window: start={start} dur={dur}")
    cache = _cache_file(path, start, dur)
    if cache.exists():
        return json.loads(cache.read_text())
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start}", "-t", f"{dur}", "-i", str(path),
                        "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True)
    if r.returncode != 0:
        msg = r.stderr.decode(errors="replace")
        if "does not contain any stream" in msg or "matches no streams" in msg:
            raise TranscriptionError(f"{path} has no audio track")
        raise TranscriptionError(f"audio extraction failed: {msg[-300:]}")
    audio = np.frombuffer(r.stdout, dtype=np.float32)
    if audio.size == 0:
        raise TranscriptionError(f"no audio in {path} between {start}s and {start + dur}s")
    # condition_on_previous_text=False stops Whisper repeating phrases (seen with crosstalk)
    segs, _ = _get_model().transcribe(audio, word_timestamps=True, vad_filter=True,
                                      condition_on_previous_text=False)
    words = [{"start": round(w.start, 3), "end": round(w.end, 3), "word": w.word.strip()}
             for s in segs for w in (s.words or [])]
    cache.write_text(json.dumps(words))
    return words
