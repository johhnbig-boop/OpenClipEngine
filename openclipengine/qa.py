"""Automated quality checks for a rendered Short. Results saved to data/clips/<id>/qa.json."""
import json
import re
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from . import facecam, media, render as rnd


def check_clip(source_path, output_path, start, end, sync=True):
    """Validate a rendered clip without a database connection."""
    c = {
        "src": str(source_path),
        "output_path": str(output_path),
        "start": float(start),
        "end": float(end),
        "has_audio": media.probe(source_path)["has_audio"],
    }

    if c["end"] <= c["start"]:
        raise ValueError("Clip end must be greater than start")

    out = Path(c["output_path"] or "")
    d = out.parent
    plan = json.loads((d / "layout.json").read_text()) if (d / "layout.json").exists() else {"mode": "blur"}
    dur = c["end"] - c["start"]
    r = {}

    def ok(name, passed, detail=""):
        r[name] = {"pass": bool(passed), "detail": detail}

    ok("1_file_exists", out.is_file(), str(out))
    if not out.is_file():
        return _save(d, r)
    dec = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-f", "null", "-"], capture_output=True, text=True)
    ok("2_decodes", dec.returncode == 0 and not dec.stderr.strip(), dec.stderr.strip()[-200:])
    info = media.probe(out)
    ok("3_audio_present", info["has_audio"] or not c["has_audio"], f"output audio={info['has_audio']}")
    size = tuple(plan.get("size") or (rnd.W, rnd.H))  # Faceless Studio formats: 16:9, 1:1, 4:5
    ok("4_resolution", (info["width"], info["height"]) == size and abs(info["duration"] - dur) < 1,
       f"{info['width']}x{info['height']} {info['duration']:.2f}s")

    # 5 captions visible: same frame with vs. without captions must differ in the caption area
    lines = rnd.read_srt(d / "captions.srt") if (d / "captions.srt").exists() else []
    seen = 0
    with tempfile.TemporaryDirectory() as tmp:
        for l in lines[:: max(1, len(lines) // 3)][:3]:
            t = c["start"] + (l["start"] + l["end"]) / 2
            a = cv2.imread(str(rnd.still(c["src"], t, plan, Path(tmp) / "a.png", d / "captions.ass", c["start"])))
            b = cv2.imread(str(rnd.still(c["src"], t, plan, Path(tmp) / "b.png", None, c["start"])))
            changed = (np.abs(a.astype(int) - b.astype(int)).max(axis=2) > 60).mean()
            seen += changed > 0.002
    checked = min(3, len(lines))
    silent = False
    if not lines and c["has_audio"]:  # no captions is right only if nobody speaks
        from .transcribe import transcribe_window
        silent = not transcribe_window(out, 0, info["duration"])
    if silent:
        ok("5_captions_visible", True, "no speech in this clip (checked with Whisper), so no captions needed")
    else:
        ok("5_captions_visible", checked and seen == checked, f"{seen}/{checked} sampled caption lines drawn")

    # 6 caption timing vs. independent re-transcription of the output
    if sync and lines:
        from .transcribe import transcribe_window
        heard = transcribe_window(out, 0, info["duration"])
        offs = [min(abs(w["start"] - l["start"]) for w in heard) for l in lines] if heard else [99]
        ok("6_caption_sync", max(offs) < 0.6, f"max {max(offs):.2f}s median {sorted(offs)[len(offs) // 2]:.2f}s")
    elif not lines:
        ok("6_caption_sync", silent or not c["has_audio"], "no speech, nothing to sync" if silent or not c["has_audio"] else "speech but no captions")

    frames, _ = facecam.sample_frames(out, 0, info["duration"], rnd.W, rnd.H)
    fh = frames[0].shape[0] if frames else 0
    split = plan.get("mode") == "split"
    cut = int(plan["top_h"] * fh / rnd.H) if split else 0
    # 7 streamer visible in the top section
    if split:
        det = facecam._detector()
        absent = plan.get("cam_absent") or []
        idx = [i for i in range(len(frames))  # only judge times the streamer should be shown
               if not any(a <= i / facecam.SAMPLE_FPS < b for a, b in absent)]
        hits = sum(len(det.detectMultiScale(frames[i][:cut], 1.1, 5, minSize=(40, 40))) > 0 for i in idx)
        ok("7_streamer_visible", idx and hits / len(idx) >= 0.75,
           f"face found in {hits}/{len(idx)} samples where the cam is shown; "
           f"wide-gameplay fallback during {absent or 'none'}")
    else:
        ok("7_streamer_visible", True, "no face-cam layout (none detected); not applicable")
    # 8 gameplay visible (bottom section has real picture content)
    game = [f[cut:] for f in frames]
    lively = sum(g.std() > 12 and g.mean() > 15 for g in game)
    ok("8_gameplay_visible", lively / max(1, len(game)) >= 0.9, f"{lively}/{len(game)} samples have content")
    # 9 no distortion: each crop has exactly its slot's aspect ratio
    if split:
        cw, ch = plan["cam"][2:]
        g = plan["game"]
        e1 = abs(cw / ch - rnd.W / plan["top_h"]) / (rnd.W / plan["top_h"])
        e2 = abs(g["w"] / g["h"] - rnd.W / (rnd.H - plan["top_h"])) / (rnd.W / (rnd.H - plan["top_h"]))
        ok("9_no_distortion", max(e1, e2) < 0.01, f"aspect error cam {e1:.3%} game {e2:.3%}")
    else:
        ok("9_no_distortion", True, "uniform scale with blurred fill")
    # 10 no black frames
    bd = subprocess.run(["ffmpeg", "-i", str(out), "-vf", "blackdetect=d=0.3:pix_th=0.08", "-an", "-f", "null", "-"],
                        capture_output=True, text=True).stderr
    blacks = re.findall(r"black_start:([\d.]+)", bd)
    ok("10_no_black_frames", not blacks, f"black segments at {blacks}" if blacks else "none")
    return _save(d, r)


def _save(d, r):
    r["all_pass"] = all(v["pass"] for k, v in r.items() if isinstance(v, dict))
    (d / "qa.json").write_text(json.dumps(r, indent=1))
    return r
