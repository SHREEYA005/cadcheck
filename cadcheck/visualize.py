"""Operator-facing renderings of an inspection result."""
from __future__ import annotations
import cv2, numpy as np
from .decide import PRESENT, ABSENT, UNCERTAIN, NOT_OBSERVABLE

# BGR
COL = {PRESENT: (90, 205, 95), ABSENT: (60, 60, 245),
       UNCERTAIN: (40, 190, 250), NOT_OBSERVABLE: (150, 150, 150)}
INK   = (28, 26, 24)
PAPER = (248, 246, 243)
MUTED = (120, 116, 112)
F = cv2.FONT_HERSHEY_SIMPLEX
FD = cv2.FONT_HERSHEY_DUPLEX


def _contours(labels, sv):
    bm = (labels == sv).astype(np.uint8)
    cs, _ = cv2.findContours(bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in cs if cv2.contourArea(c) > 300]


def overlay(base: np.ndarray, labels: np.ndarray, verdicts, fill=0.26,
            thick=7, show_observable_only=True) -> np.ndarray:
    out = base.copy(); tint = base.copy()
    for v in verdicts:
        if show_observable_only and v.status == NOT_OBSERVABLE:
            continue
        cs = _contours(labels, v.stencil)
        if not cs:
            continue
        col = COL[v.status]
        if v.status != PRESENT:
            cv2.drawContours(tint, cs, -1, col, cv2.FILLED)
        cv2.drawContours(out, cs, -1, col, thick)
    out = cv2.addWeighted(tint, fill, out, 1 - fill, 0)
    return out


def _label(img, text, org, col, scale, pad=14, thick=8):
    (w, h), _ = cv2.getTextSize(text, F, scale, thick)
    x, y = org
    cv2.rectangle(img, (x - pad, y - h - pad), (x + w + pad, y + pad + 6), col, cv2.FILLED)
    cv2.putText(img, text, (x, y), F, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return (x - pad, y - h - pad, w + 2 * pad, h + 2 * pad + 6)


def annotate_flags(img, labels, verdicts):
    """Call-outs for everything that is not a clean PRESENT.

    Labels are parked in a free column and joined to their part by a leader so
    that two faults a few hundred pixels apart stay readable.
    """
    H, W = img.shape[:2]
    scale = W / 900.0                       # keep text legible after downscaling
    thick = max(4, int(W / 620))
    flagged = [v for v in verdicts if v.status in (ABSENT, UNCERTAIN)]
    if not flagged:
        return img
    boxes = []
    for v in flagged:
        cs = _contours(labels, v.stencil)
        if cs:
            boxes.append((v, cv2.boundingRect(max(cs, key=cv2.contourArea))))
    boxes.sort(key=lambda b: b[1][1])
    lane_x = int(W * 0.035)
    row_h = int(70 * scale)
    y_cursor = int(H * 0.175)   # clear of the panel title
    for v, (x, y, w, h) in boxes:
        col = COL[v.status]
        cv2.rectangle(img, (x - 18, y - 18), (x + w + 18, y + h + 18), col, thick + 2)
        short = v.name if len(v.name) < 30 else v.name[:28] + "..."
        txt = f"{short}   {v.status}  {v.confidence:.2f}"
        bx, by, bw, bh = _label(img, txt, (lane_x, y_cursor), col, scale, thick=thick)
        cv2.line(img, (bx + bw, by + bh // 2), (x - 18, y + h // 2), col, thick, cv2.LINE_AA)
        cv2.circle(img, (x - 18, y + h // 2), thick * 2, col, cv2.FILLED)
        y_cursor += bh + row_h
    return img


def banner(width, title, subtitle, h=190):
    b = np.full((h, width, 3), PAPER, np.uint8)
    cv2.putText(b, title, (46, 82), FD, 2.0, INK, 4, cv2.LINE_AA)
    cv2.putText(b, subtitle, (48, 142), F, 1.25, MUTED, 2, cv2.LINE_AA)
    cv2.line(b, (0, h - 3), (width, h - 3), (225, 222, 218), 3)
    return b


def legend(width, counts, h=120):
    b = np.full((h, width, 3), PAPER, np.uint8)
    x = 46
    for st in (PRESENT, ABSENT, UNCERTAIN, NOT_OBSERVABLE):
        cv2.rectangle(b, (x, 42), (x + 44, 86), COL[st], cv2.FILLED)
        t = f"{st.replace('_',' ').title()}  {counts.get(st,0)}"
        cv2.putText(b, t, (x + 62, 76), F, 1.15, INK, 2, cv2.LINE_AA)
        x += 100 + cv2.getTextSize(t, F, 1.15, 2)[0][0]
    return b


def detail_strip(cad, real, labels, verdicts, width, cell=430, pad=26):
    """Zoomed CAD-vs-photo pairs for every flagged part."""
    flagged = [v for v in verdicts if v.status in (ABSENT, UNCERTAIN)]
    if not flagged:
        return None
    tiles = []
    for v in flagged:
        cs = _contours(labels, v.stencil)
        if not cs:
            continue
        x, y, w, h = cv2.boundingRect(max(cs, key=cv2.contourArea))
        cx, cy = x + w // 2, y + h // 2
        r = int(max(w, h) * 0.95)
        def crop(im):
            y0, y1 = max(0, cy - r), min(im.shape[0], cy + r)
            x0, x1 = max(0, cx - r), min(im.shape[1], cx + r)
            c = im[y0:y1, x0:x1]
            return cv2.resize(c, (cell, cell)) if c.size else np.zeros((cell, cell, 3), np.uint8)
        a, b = crop(cad), crop(real)
        cv2.putText(a, "CAD", (14, 42), F, 1.1, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(b, "PHOTO", (14, 42), F, 1.1, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.rectangle(b, (2, 2), (cell - 3, cell - 3), COL[v.status], 8)
        tile = np.hstack([a, np.full((cell, 8, 3), PAPER, np.uint8), b])
        cap = np.full((112, tile.shape[1], 3), PAPER, np.uint8)
        nm = v.name if len(v.name) < 34 else v.name[:32] + "..."
        cv2.putText(cap, nm, (6, 42), F, 0.92, INK, 2, cv2.LINE_AA)
        cv2.putText(cap, f"{v.status}   confidence {v.confidence:.2f}", (6, 88),
                    F, 0.92, COL[v.status], 2, cv2.LINE_AA)
        tiles.append(np.vstack([tile, cap]))
    rowh = tiles[0].shape[0]
    strip = np.full((rowh + 2 * pad, width, 3), PAPER, np.uint8)
    x = pad
    for t in tiles:
        if x + t.shape[1] > width - pad:
            break
        strip[pad:pad + rowh, x:x + t.shape[1]] = t
        x += t.shape[1] + pad
    return strip


def build_report_image(result, out_w=2400) -> np.ndarray:
    from collections import Counter
    real, cad, labels = result.real, result.cad_warped, result.labels_warped
    vs = result.verdicts
    counts = Counter(v.status for v in vs)

    left = overlay(cad, labels, vs, fill=0.30, thick=max(6, cad.shape[1] // 450))
    right = annotate_flags(overlay(real, labels, vs, fill=0.22,
                                   thick=max(6, real.shape[1] // 450)), labels, vs)
    ts = cad.shape[1] / 780.0
    cv2.putText(left, "CAD reference view", (40, int(110 * ts / 5.2 + 60)), FD, ts,
                (255, 255, 255), max(4, int(ts * 2.4)), cv2.LINE_AA)
    cv2.putText(right, "Physical part under inspection", (40, int(110 * ts / 5.2 + 60)), FD, ts,
                (255, 255, 255), max(4, int(ts * 2.4)), cv2.LINE_AA)

    pane_w = out_w // 2 - 12
    sc = pane_w / left.shape[1]
    pane_h = int(left.shape[0] * sc)
    L = cv2.resize(left, (pane_w, pane_h)); R = cv2.resize(right, (pane_w, pane_h))
    body = np.hstack([L, np.full((pane_h, out_w - 2 * pane_w, 3), PAPER, np.uint8), R])

    n_abs = counts.get(ABSENT, 0); n_unc = counts.get(UNCERTAIN, 0)
    status = "PASS" if n_abs == 0 and n_unc == 0 else ("REVIEW" if n_abs == 0 else "FAIL")
    sub = (f"{counts.get(PRESENT,0)} present   |   {n_abs} absent   |   {n_unc} uncertain   |   "
           f"{counts.get(NOT_OBSERVABLE,0)} not observable in this view   |   "
           f"registration ECC {result.registration.ecc:.3f}   |   {result.runtime_s:.1f}s")
    head = banner(out_w, f"CADCheck  -  {result.scene_name}   [{status}]", sub)
    cv2.putText(head, status, (out_w - 420, 100), FD, 2.6,
                (60, 60, 245) if status == "FAIL" else
                ((40, 190, 250) if status == "REVIEW" else (90, 175, 95)), 6, cv2.LINE_AA)
    leg = legend(out_w, counts)
    parts = [head, body, leg]
    strip = detail_strip(cad, real, labels, vs, out_w)
    if strip is not None:
        cap = np.full((86, out_w, 3), PAPER, np.uint8)
        cv2.putText(cap, "Flagged parts  -  CAD expectation vs. photograph",
                    (46, 58), F, 1.3, INK, 3, cv2.LINE_AA)
        parts += [cap, strip]
    return np.vstack(parts)
