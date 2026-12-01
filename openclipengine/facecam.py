"""Streamer face-cam detection + gameplay framing for split-screen Shorts.

Lightweight: frames are sampled at SAMPLE_FPS, downscaled to 960 px wide grey,
and run through OpenCV's bundled Haar face detector (no model downloads).
A face-cam is a face that stays in roughly the same place in most samples;
faces that come and go (in-game characters, cut-scenes) are ignored.
If no persistent face is found we report None rather than invent a streamer.
"""
import subprocess

import cv2
import numpy as np

SAMPLE_FPS = 2
AW = 960  # analysis width
MIN_PRESENCE = 0.4  # face must be in >=40% of sampled frames to count as a face-cam
_cascade = None


def _detector():
    global _cascade
    if _cascade is None:
        _cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return _cascade


def sample_frames(path, start, dur, src_w, src_h):
    """Grey frames (AW wide) at SAMPLE_FPS, streamed from ffmpeg (low RAM)."""
    ah = int(round(src_h * AW / src_w / 2)) * 2
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{start}", "-t", f"{dur}", "-i", str(path),
                          "-an", "-vf", f"fps={SAMPLE_FPS},scale={AW}:{ah},format=gray",
                          "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    size = AW * ah
    frames = []
    while (b := p.stdout.read(size)) and len(b) == size:
        frames.append(np.frombuffer(b, np.uint8).reshape(ah, AW))
    p.wait()
    return frames, src_w / AW


def detect_facecam(frames, scale):
    """Return {'face': [x,y,w,h], 'presence': 0..1} in source pixels, or None."""
    if not frames:
        return None
    dets = []  # (frame_idx, x, y, w, h)
    for i, f in enumerate(frames):
        for (x, y, w, h) in _detector().detectMultiScale(f, scaleFactor=1.1, minNeighbors=6, minSize=(24, 24)):
            dets.append((i, x, y, w, h))
    clusters = []  # each: list of detections with similar centre/size
    for d in dets:
        cx, cy = d[1] + d[3] / 2, d[2] + d[4] / 2
        for c in clusters:
            m = np.median([[e[1] + e[3] / 2, e[2] + e[4] / 2, e[3]] for e in c], axis=0)
            if abs(cx - m[0]) < 0.6 * m[2] and abs(cy - m[1]) < 0.6 * m[2] and 0.6 < d[3] / m[2] < 1.6:
                c.append(d)
                break
        else:
            clusters.append([d])
    best, best_presence = None, 0.0
    for c in clusters:
        presence = len({e[0] for e in c}) / len(frames)
        if presence > best_presence:
            best, best_presence = c, presence
    if best is None or best_presence < MIN_PRESENCE:
        return None
    x, y, w, h = np.median([e[1:] for e in best], axis=0)
    seen = {e[0] for e in best}
    return {"face": [round(v * scale) for v in (x, y, w, h)], "presence": round(best_presence, 2),
            "absent": absent_intervals([i in seen for i in range(len(frames))])}


def absent_intervals(present, min_gap_s=3.0):
    """Clip-relative (start, end) spans where the face-cam is missing for >= min_gap_s
    (layout change, cam switched off). Short misses (head turned) are ignored."""
    out, i, n = [], 0, len(present)
    while i < n:
        if present[i]:
            i += 1
            continue
        j = i
        while j < n and not present[j]:
            j += 1
        if (j - i) / SAMPLE_FPS >= min_gap_s:
            out.append((round(i / SAMPLE_FPS, 2), round(j / SAMPLE_FPS, 2)))
        i = j
    return out


def cam_crop(face, src_w, src_h, out_aspect, size=1.0):
    """Crop box (x,y,w,h) around the face: head + shoulders, in out_aspect (w/h).
    size>1 zooms out (more body), size<1 zooms in."""
    fx, fy, fw, fh = face
    w = min(fw * 2.8 * size, src_w, src_h * out_aspect)
    h = w / out_aspect
    x = fx + fw / 2 - w / 2
    y = fy + fh * 0.45 - h * 0.35  # face slightly above centre
    x, y = min(max(0, x), src_w - w), min(max(0, y), src_h - h)
    return [int(v) // 2 * 2 for v in (x, y, w, h)]


def content_bounds(frames, scale):
    """Columns/rows that are not black bars (pillar/letterbox), in source pixels."""
    if not frames:
        return None
    mean = np.mean(frames[:: max(1, len(frames) // 10)], axis=0)
    cols, rows = np.where(mean.max(axis=0) > 20)[0], np.where(mean.max(axis=1) > 20)[0]
    if not len(cols) or not len(rows):
        return None
    return [int(cols[0] * scale), int(rows[0] * scale),
            int((cols[-1] - cols[0] + 1) * scale), int((rows[-1] - rows[0] + 1) * scale)]


def track_gameplay(frames, scale, crop_w, bounds, exclude=None, max_speed=0.08):
    """Horizontal crop positions (source px) per sample, following where the motion is.
    Smoothed (EMA + speed limit); falls back to a centred crop when motion is weak/scattered.
    exclude = face-cam box (source px) to ignore streamer movement."""
    bx, _, bw, _ = bounds
    centre = bx + (bw - crop_w) / 2
    if len(frames) < 3 or crop_w >= bw:
        return [max(bx, centre)] * max(len(frames), 1), "centred"
    xs, conf = [], []
    for a, b in zip(frames, frames[1:]):
        diff = cv2.absdiff(a, b).astype(np.float32)
        if exclude:
            ex, ey, ew, eh = [int(v / scale) for v in exclude]
            diff[ey:ey + eh, ex:ex + ew] = 0
        col = diff.sum(axis=0)
        tot = col.sum()
        if tot < 1e3:
            xs.append(None)
            conf.append(0)
            continue
        cx = (col * np.arange(len(col))).sum() / tot * scale
        spread = np.sqrt((col * (np.arange(len(col)) * scale - cx) ** 2).sum() / tot)
        xs.append(cx)
        conf.append(1.0 if spread < bw * 0.3 else 0.0)
    if np.mean(conf) < 0.5:  # motion all over the place: stay centred and stable
        return [centre] * len(frames), "centred"
    out, cur = [], centre
    step = max_speed * bw / SAMPLE_FPS
    for x, c in zip([xs[0]] + xs, [conf[0]] + conf):
        target = cur if (x is None or c == 0) else x - crop_w / 2
        target = 0.7 * cur + 0.3 * target  # EMA
        cur = cur + float(np.clip(target - cur, -step, step))  # speed limit: no jumps
        out.append(min(max(bx, cur), bx + bw - crop_w))
    return out, "tracked"


def piecewise_expr(values, fps=SAMPLE_FPS):
    """ffmpeg expression for x(t): linear interpolation between samples."""
    vals = [int(v) // 2 * 2 for v in values]
    if len(set(vals)) == 1:
        return str(vals[0])
    expr = str(vals[-1])
    for i in range(len(vals) - 2, -1, -1):
        t0, t1 = i / fps, (i + 1) / fps
        seg = f"{vals[i]}+({vals[i + 1] - vals[i]})*(t-{t0})*{fps}"
        expr = f"if(lt(t,{t1}),{seg},{expr})"
    return expr
