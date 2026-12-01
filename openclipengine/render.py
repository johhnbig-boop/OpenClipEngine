"""Vertical 1080x1920 render with blurred background, burned captions, hook title,
then a real decode check before the render counts as successful."""
import subprocess
from pathlib import Path

from .media import probe

W, H = 1080, 1920

# Caption look. Colours are #RRGGBB; highlight=None turns word highlighting off.
DEFAULT_STYLE = {"font": "Arial", "size": 78, "color": "#FFFFFF", "highlight": "#FFE500",
                 "position": "bottom", "outline": 6, "uppercase": True}
_ALIGN = {"bottom": (2, 520), "middle": (5, 0), "top": (8, 420)}


def _ass_color(hex_rgb):
    h = hex_rgb.lstrip("#")
    if len(h) != 6:
        raise ValueError(f"colour must be #RRGGBB, got {hex_rgb!r}")
    return f"&H00{h[4:6]}{h[2:4]}{h[0:2]}".upper()


def _ts_srt(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def _ts_ass(t):
    cs = int(round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02}:{cs // 100 % 60:02}.{cs % 100:02}"


def merge_tokens(words):
    """Whisper splits '4.5' / '1,100' / 'thirty-three' into '4' '.5' etc.; rejoin them."""
    out = []
    for w in words:
        t = w["word"]
        if out and len(t) > 1 and t[0] in "-.,'" and t[1].isalnum():
            out[-1] = {**out[-1], "end": w["end"], "word": out[-1]["word"] + t}
        else:
            out.append(dict(w))
    return out


def words_to_lines(words, max_words=4):
    """Short caption chunks (shorts style)."""
    lines, cur = [], []
    for w in merge_tokens(words):
        cur.append(w)
        if len(cur) >= max_words or w["word"].endswith((".", "?", "!")):
            lines.append(cur)
            cur = []
    if cur:
        lines.append(cur)
    out = [{"start": l[0]["start"], "end": l[-1]["end"], "text": " ".join(w["word"] for w in l),
            "words": l} for l in lines]
    for i, l in enumerate(out):  # Whisper can return zero-length words: give each line >=0.25 s
        nxt = out[i + 1]["start"] if i + 1 < len(out) else l["start"] + 0.25
        l["end"] = max(l["end"], min(l["start"] + 0.25, max(nxt, l["start"] + 0.05)))
    return out


def write_srt(lines, path):
    Path(path).write_text("".join(f"{i}\n{_ts_srt(l['start'])} --> {_ts_srt(l['end'])}\n{l['text']}\n\n"
                                  for i, l in enumerate(lines, 1)), encoding="utf-8")


def read_srt(path):
    """Parse an (operator-edited) SRT back into lines."""
    out = []
    to_s = lambda s: sum(float(x) * m for x, m in zip(s.strip().replace(",", ".").split(":"), (3600, 60, 1)))
    for n, block in enumerate(Path(path).read_text(encoding="utf-8").strip().split("\n\n"), 1):
        rows = block.strip().splitlines()
        if len(rows) < 3:
            continue
        try:
            a, b = rows[1].split("-->")
            st, en = to_s(a), to_s(b)
        except ValueError:
            raise ValueError(f"SRT block {n}: bad timestamp line {rows[1]!r}")
        if st < 0 or en <= st:
            raise ValueError(f"SRT block {n}: end must be after start ({rows[1]})")
        out.append({"start": st, "end": en, "text": " ".join(rows[2:])})
    return out


def write_ass(lines, hook, path, style=None, res=None):
    """res=(w, h) for non-9:16 videos (Faceless Studio formats); default is the 1080x1920 Short."""
    st = {**DEFAULT_STYLE, **(style or {})}
    rw, rh = res or (W, H)
    if st["position"] not in _ALIGN:
        raise ValueError(f"position must be one of {list(_ALIGN)}")
    align, margin = _ALIGN[st["position"]]
    margin = st.get("margin", margin)  # explicit vertical margin (safe zones) wins
    base, hi = _ass_color(st["color"]), st["highlight"] and _ass_color(st["highlight"])
    up = (lambda t: t.upper()) if st["uppercase"] else (lambda t: t)
    esc = lambda s: up(s.replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " "))
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {rw}
PlayResY: {rh}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{st["font"]},{st["size"]},{base},{base},&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,{st["outline"]},2,{align},60,60,{margin},1
Style: Hook,Arial,{st.get("hook_size", 70)},&H0000E5FF,&H0000E5FF,&H00000000,&H80000000,1,0,0,0,100,100,0,0,1,6,2,8,60,60,{st.get("hook_margin", 220)},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = []
    for l in lines:
        ws = l.get("words")
        if not (hi and ws):
            ev.append(f"Dialogue: 0,{_ts_ass(l['start'])},{_ts_ass(l['end'])},Cap,,0,0,0,,{esc(l['text'])}")
            continue
        for i, w in enumerate(ws):  # one event per word: current word in highlight colour
            t0 = l["start"] if i == 0 else w["start"]
            t1 = ws[i + 1]["start"] if i + 1 < len(ws) else l["end"]
            txt = " ".join((f"{{\\c{hi}}}{esc(x['word'])}{{\\c{base}}}" if j == i else esc(x["word"]))
                           for j, x in enumerate(ws))
            ev.append(f"Dialogue: 0,{_ts_ass(t0)},{_ts_ass(t1)},Cap,,0,0,0,,{txt}")
    if hook:
        ev.append(f"Dialogue: 1,{_ts_ass(0)},{_ts_ass(3)},Hook,,0,0,0,,{esc(hook)}")
    Path(path).write_text(head + "\n".join(ev) + "\n", encoding="utf-8")


def split_filter(layout):
    """Face-cam crop on top, tracked gameplay crop below; both cropped to the exact
    aspect of their slot, so nothing is stretched."""
    top = layout["top_h"]
    cx, cy, cw, ch = layout["cam"]
    g = layout["game"]
    absent = layout.get("cam_absent") or []
    if absent:  # streamer missing: show a wide gameplay strip instead of whatever is there
        on = "+".join(f"between(t,{a},{b})" for a, b in absent)
        return (f"[0:v]split=3[c][g][w];[c]crop={cw}:{ch}:{cx}:{cy},scale={W}:{top},setsar=1[cam0];"
                f"[w]scale={W}:-2,crop={W}:{top},setsar=1[wide];"
                f"[cam0][wide]overlay=0:0:enable='{on}'[cam];"
                f"[g]crop={g['w']}:{g['h']}:'{g['x_expr']}':{g['y']},scale={W}:{H - top},setsar=1[game];"
                f"[cam][game]vstack=2,")
    return (f"[0:v]split[c][g];[c]crop={cw}:{ch}:{cx}:{cy},scale={W}:{top},setsar=1[cam];"
            f"[g]crop={g['w']}:{g['h']}:'{g['x_expr']}':{g['y']},scale={W}:{H - top},setsar=1[game];"
            f"[cam][game]vstack=2,")


def build_vf(layout, ass_path=None):
    subs = ""
    if ass_path:
        ass = str(ass_path).replace("\\", "/").replace(":", r"\:").replace("'", r"\'")
        subs = f"ass='{ass}',"
    if layout and layout.get("mode") == "split":
        return split_filter(layout) + f"{subs}format=yuv420p[v]"
    return (f"[0:v]split[a][b];[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
            f"boxblur=20:2[bg];[b]scale={W}:-2[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2,"
            f"{subs}format=yuv420p[v]")


def still(src, t, layout, out_png, ass_path=None, sub_offset=0.0):
    """One rendered frame at source time t (preview / QA). sub_offset = clip start, so
    the ASS file's clip-relative times line up."""
    # shift timestamps so captions and the gameplay-crop path use clip-relative time
    vf = build_vf(layout, ass_path).replace("[0:v]", f"[0:v]setpts=PTS+{t - sub_offset}/TB,", 1)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t}", "-i", str(src), "-filter_complex", vf,
                    "-map", "[v]", "-frames:v", "1", str(out_png)], check=True)
    return out_png


def render(src, start, end, ass_path, out_path, burn=True, layout=None):
    """burn=False renders without captions (the .srt is still written next to the MP4).
    layout = facecam split plan (see pipeline.plan_layout); None = blurred-fill layout."""
    dur = end - start
    if start < 0 or dur <= 0:
        raise ValueError(f"invalid clip range {start}-{end}")
    vf = build_vf(layout, ass_path if burn else None)
    base = ["ffmpeg", "-v", "error", "-y", "-ss", f"{start}", "-t", f"{dur}", "-i", str(src),
            "-filter_complex", vf, "-map", "[v]", "-map", "0:a?", "-r", "30"]
    if probe(src)["has_audio"]:  # Shorts-standard loudness (-14 LUFS), back to 48 kHz
        base += ["-af", "loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000"]
    tail = ["-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out_path)]
    # Hardware encoder first (cheap on this Intel Mac), software fallback.
    for enc in (["-c:v", "h264_videotoolbox", "-b:v", "8M"],
                ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]):
        r = subprocess.run(base + enc + tail, capture_output=True, text=True)
        if r.returncode == 0:
            break
    else:
        raise RuntimeError(f"ffmpeg render failed: {r.stderr[-800:]}")
    verify(out_path, dur)
    return out_path


def overlay_logo(path, logo, width_frac=0.42, position="top", margin=50):
    """Burn a custom logo (PNG with transparency) onto a finished clip for its whole length.
    position: top (centred), top-right, bottom (centred above the captions)."""
    path = Path(path)
    tmp = path.with_suffix(".logo.mp4")
    x = {"top": "(W-w)/2", "top-right": f"W-w-{margin}", "bottom": "(W-w)/2"}[position]
    y = {"top": str(margin), "top-right": str(margin), "bottom": f"H-h-{margin + 160}"}[position]  # top: above the hook text
    fc = f"[1:v]scale=iw*{W * width_frac:.0f}/iw:-1[l];[0:v][l]overlay={x}:{y}:format=auto,format=yuv420p[v]"
    err = ""
    for enc in (["-c:v", "h264_videotoolbox", "-b:v", "8M"], ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]):
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-i", str(logo), "-filter_complex", fc,
                            "-map", "[v]", "-map", "0:a?", "-c:a", "copy", *enc, "-movflags", "+faststart", str(tmp)],
                           capture_output=True, text=True)
        if r.returncode == 0:
            tmp.replace(path)
            return path
        err = r.stderr[-400:]
    tmp.unlink(missing_ok=True)
    raise RuntimeError(f"could not add the custom overlay: {err}")


def verify(path, expected_dur):
    """Fail unless the file is 1080x1920, right length and fully decodable."""
    info = probe(path)
    if (info["width"], info["height"]) != (W, H):
        raise RuntimeError(f"bad size {info['width']}x{info['height']}")
    if abs(info["duration"] - expected_dur) > 1.0:
        raise RuntimeError(f"bad duration {info['duration']:.2f}s, expected {expected_dur:.2f}s")
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"],
                       capture_output=True, text=True)
    if r.returncode != 0 or r.stderr.strip():
        raise RuntimeError(f"decode errors: {r.stderr[-400:]}")
    return info
