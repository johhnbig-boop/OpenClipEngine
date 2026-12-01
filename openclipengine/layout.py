"""Intelligent video layout planning."""

from . import media, render as rnd

DEFAULT_LAYOUT = {"split": "auto",   # auto: split only if a face-cam is found; on; off
                  "cam_box": None,    # manual face-cam region [x,y,w,h] in source px
                  "cam_size": 1.0,    # >1 shows more of the streamer, <1 zooms in
                  "cam_ratio": 0.30,  # share of the 1920 px height for the streamer
                  "game_offset": 0.0}

def plan_layout(path, s, e, opts):
    """Decide blur vs split layout and every crop box for this clip window."""
    from . import facecam
    o = {**DEFAULT_LAYOUT, **(opts or {})}
    info = media.probe(path)
    sw, sh = info["width"], info["height"]
    if o["split"] == "off":
        return {"mode": "blur", "opts": o}
    frames, scale = facecam.sample_frames(path, s, e - s, sw, sh)
    bounds = facecam.content_bounds(frames, scale) or [0, 0, sw, sh]
    top = int(rnd.H * float(o["cam_ratio"])) // 2 * 2
    if not 0.15 <= o["cam_ratio"] <= 0.5:
        raise ValueError("cam_ratio must be between 0.15 and 0.5")
    det = None
    if o["cam_box"]:
        x, y, w, h = o["cam_box"]
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > sw or y + h > sh:
            raise ValueError(f"cam_box {o['cam_box']} is outside the {sw}x{sh} video")
        a = rnd.W / top  # fit the slot's aspect inside the manual box, centred
        cw, ch = (w, w / a) if w / h <= a else (h * a, h)
        cam = [int(v) // 2 * 2 for v in (x + (w - cw) / 2, y + (h - ch) / 2, cw, ch)]
        overlay = o["cam_box"]
    else:
        det = facecam.detect_facecam(frames, scale)
        if det is None:
            if o["split"] == "on":
                raise ValueError("no persistent face-cam found; set cam_box manually")
            return {"mode": "blur", "opts": o, "facecam": None}
        cam = facecam.cam_crop(det["face"], sw, sh, rnd.W / top, float(o["cam_size"]))
        fx, fy, fw, fh = det["face"]
        overlay = [fx - fw * 1.5, fy - fh, fw * 4, fh * 4]  # rough webcam overlay extent
    bx, by, bw, bh = bounds
    gh = bh
    gw = int(gh * rnd.W / (rnd.H - top)) // 2 * 2
    if gw > bw:
        gw = bw // 2 * 2
        gh = int(gw * (rnd.H - top) / rnd.W) // 2 * 2
    gy = int(by + (bh - gh) / 2) // 2 * 2
    xs, how = facecam.track_gameplay(frames, scale, gw, bounds, exclude=overlay)
    lo, hi = bx, bx + bw - gw
    ox = overlay[0]  # keep the webcam overlay out of the gameplay crop when there's room
    if ox > bx + bw / 2 and ox - gw >= bx:
        hi = min(hi, ox - gw)
    elif ox + overlay[2] < bx + bw / 2 and ox + overlay[2] <= hi:
        lo = max(lo, ox + overlay[2])
    shift = float(o["game_offset"]) * (bw - gw) / 2
    xs = [min(max(lo, x + shift), hi) for x in xs]
    return {"mode": "split", "opts": o, "top_h": top, "cam": cam, "facecam": det,
            "cam_absent": det["absent"] if det else [],
            "game": {"w": gw, "h": gh, "y": gy, "x_expr": facecam.piecewise_expr(xs),
                     "x_min": int(min(xs)), "x_max": int(max(xs)), "framing": how}}
