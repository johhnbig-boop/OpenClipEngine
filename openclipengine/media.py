"""FFmpeg/FFprobe helpers: probe, hash, loudness curve, scene cuts."""
import hashlib
import json
import re
import subprocess

import numpy as np

SR = 8000  # analysis sample rate; low to save RAM/CPU


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, check=True, **kw)


def probe(path):
    out = json.loads(run(["ffprobe", "-v", "error", "-print_format", "json",
                          "-show_format", "-show_streams", str(path)]).stdout)
    v = next((s for s in out["streams"] if s["codec_type"] == "video"), None)
    if not v:
        raise ValueError(f"no video stream in {path}")
    return {
        "duration": float(out["format"]["duration"]),
        "width": int(v["width"]), "height": int(v["height"]),
        "has_audio": any(s["codec_type"] == "audio" for s in out["streams"]),
    }


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def loudness_per_second(path):
    """RMS level in dB for each 1 s of audio, streamed (constant memory)."""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
                          "-ar", str(SR), "-f", "s16le", "-"], stdout=subprocess.PIPE)
    db = []
    while chunk := p.stdout.read(SR * 2):
        x = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768
        db.append(20 * np.log10(np.sqrt(np.mean(x * x)) + 1e-6))
    p.wait()
    return np.array(db)


def scene_cuts(path, threshold=0.3):
    """Timestamps of hard visual changes (downscaled for speed)."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path), "-an", "-vf",
                        f"scale=160:-2,select='gt(scene,{threshold})',showinfo", "-f", "null", "-"],
                       capture_output=True, text=True)
    return [float(t) for t in re.findall(r"pts_time:([\d.]+)", r.stderr)]
