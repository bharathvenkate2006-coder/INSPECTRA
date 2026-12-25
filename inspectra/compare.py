"""Check 1: compare the card with its correct design."""
from dataclasses import dataclass, field
import cv2
import numpy as np


EDGE = 0.8                         # mm along the board edge that is not compared


@dataclass
class Finding:
    kind: str                      # e.g. missing_part
    source: str                    # design, difference, anomaly, yolo, thermal, scan
    box: tuple                     # x0, y0, x1, y1 in board mm
    score: float
    text: str
    ref: str = ""
    certain: bool = False          # certain findings fail the card on their own
    support: list = field(default_factory=list)


def _crop(img, x0, y0, x1, y1):
    h, w = img.shape[:2]
    X0, Y0, X1, Y1 = (int(round(v)) for v in (x0, y0, x1, y1))
    pad = [max(0, -Y0), max(0, Y1 - h), max(0, -X0), max(0, X1 - w)]
    out = img[max(Y0, 0):min(Y1, h), max(X0, 0):min(X1, w)]
    return cv2.copyMakeBorder(out, *pad, cv2.BORDER_REPLICATE) if any(pad) and out.size else out


def match_gain(img, ref):
    """Removes a brightness difference between the two pictures."""
    a, b = img.reshape(-1, 3), ref.reshape(-1, 3)
    g = (np.median(b, 0) + 5) / (np.median(a, 0) + 5)
    return np.clip(img * np.clip(g, .6, 1.6), 0, 255).astype(np.uint8)


def overlap(a, b):
    """Shared area of two boxes divided by their joint area: 1 is the same box, 0 is no contact."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0: return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return float(w * h / (area(a) + area(b) - w * h))


def check_part(part, card, good, ppm, cfg):
    """card and good are whole-board pictures in the same coordinates."""
    c = cfg["checks"]
    x0, y0, x1, y1 = (v * ppm for v in part.rect(.4))
    reach = 2.0 * ppm
    want = _crop(good, x0, y0, x1, y1)
    area = _crop(card, x0 - reach, y0 - reach, x1 + reach, y1 + reach)
    if want.size == 0 or min(want.shape[:2]) < 6:
        return None
    H, W = want.shape[:2]
    cx, cy = area.shape[1] / 2, area.shape[0] / 2

    _, s0, _, (px, py) = cv2.minMaxLoc(cv2.matchTemplate(area, want, cv2.TM_CCOEFF_NORMED))
    dx, dy = px - reach, py - reach
    box = part.rect(.2)
    shift = float(np.hypot(dx, dy) / ppm)
    if shift > c["part_shift_mm"] + .5 and s0 < .6: dx = dy = shift = 0.0        # a poor match proves no shift

    def now_at(px, py):
        return _crop(card, x0 + px, y0 + py, x0 + px + W, y0 + py + H)

    now = now_at(0, 0)
    changed = _changed(now, want)
    h5, w5 = H // 5, W // 5
    middle = (slice(h5, H - h5), slice(w5, W - w5))         # mostly the body, not the pads
    differs = max(float(changed.mean()), float(changed[middle].mean()))
    if shift < c["part_shift_mm"] and differs < .02:
        return None

    # Something is different. Is there still a part, or only board and pads?
    h4, w4 = H // 4, W // 4
    core, base = now[h4:H - h4, w4:W - w4].astype(float), np.median(card.reshape(-1, 3), 0)
    good_core = want[h4:H - h4, w4:W - w4].astype(float)
    bare = lambda i: float((np.abs(i - base).max(2) < 45).mean())
    if bare(core) > .6 and bare(good_core) < .4:
        return Finding("missing_part", "design", box, bare(core), f"{part.ref} is missing", part.ref, True)

    # Pads stay where they are when a part turns, so judge the turn by the body only.
    def body_differs(angle):
        a = cv2.warpAffine(area, cv2.getRotationMatrix2D((cx, cy), -angle, 1), area.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
        r = int(.3 * ppm); m0 = int(reach)
        inner = want[middle]
        win = a[m0 + h5 - r:m0 + H - h5 + r, m0 + w5 - r:m0 + W - w5 + r]
        _, _, _, (px, py) = cv2.minMaxLoc(cv2.matchTemplate(win, inner, cv2.TM_CCOEFF_NORMED))
        return float(_changed(win[py:py + inner.shape[0], px:px + inner.shape[1]], inner).mean())

    still = body_differs(0)
    if still > .012:
        turns = {a: body_differs(a) for a in [*range(-40, 0, 5), *range(5, 41, 5), 90, 180, 270]}
        turn = min(turns, key=turns.get)
        if turns[turn] < .4 * still:
            if turn == 180:
                return Finding("reversed_part", "design", box, 1 - turns[turn], f"{part.ref} is fitted the wrong way round", part.ref, True)
            if min(abs(turn), 360 - abs(turn)) >= c["part_rotation_deg"]:
                return Finding("rotated_part", "design", box, 1 - turns[turn], f"{part.ref} is turned by about {min(abs(turn), 360 - abs(turn))} degrees", part.ref, True)
    if s0 >= c["part_min_score"] and shift >= c["part_shift_mm"]:
        return Finding("shifted_part", "design", box, s0, f"{part.ref} is shifted by {shift:.1f} mm", part.ref, True)
    if changed.mean() > .25:
        return Finding("wrong_part", "design", box, float(changed.mean()), f"{part.ref} does not look like the good card's part", part.ref, True)
    return None                                    # small local change: left to the difference check


def _changed(now, want, level=38):
    k = np.ones((5, 5), np.uint8)
    a, b = (cv2.GaussianBlur(i, (3, 3), 0) for i in (now, want))
    return cv2.max(cv2.subtract(a, cv2.dilate(b, k)), cv2.subtract(cv2.erode(b, k), a)).max(2) > level


def differences(card, good, valid, ppm, cfg, skip=()):
    """Finds what is on the card but not on the good card, or the other way round."""
    c = cfg["checks"]
    a, b = (cv2.GaussianBlur(i, (5, 5), 0) for i in (card, good))
    k = np.ones((7, 7), np.uint8)                    # allows about 0.15 mm of edge movement
    over = cv2.subtract(a, cv2.dilate(b, k))
    under = cv2.subtract(cv2.erode(b, k), a)
    d = cv2.max(over, under).max(2)
    d[cv2.erode(valid, k) == 0] = 0
    e = int(EDGE * ppm)                              # the cut edge of the board always varies
    d[:e] = 0; d[-e:] = 0; d[:, :e] = 0; d[:, -e:] = 0
    for x0, y0, x1, y1 in skip:                      # already explained by a part finding
        cv2.rectangle(d, (int((x0 - .8) * ppm), int((y0 - .8) * ppm)), (int((x1 + .8) * ppm), int((y1 + .8) * ppm)), 0, -1)
    m = cv2.morphologyEx((d > c["diff_threshold"]).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        area = st[i, 4] / ppm ** 2
        if area < c["diff_min_area_mm2"]: continue
        x, y, w, h = st[i, :4] / ppm
        sub = d[st[i, 1]:st[i, 1] + st[i, 3], st[i, 0]:st[i, 0] + st[i, 2]]
        out.append(Finding("difference", "difference", (x - .2, y - .2, x + w + .2, y + h + .2), float(sub.max() / 255),
                           f"Different from the good card over {area:.1f} mm2"))
    return out


def copper_of(card):
    """Finds copper on a bare board: warm metal against a dark or green board."""
    b, g, r = (card[..., i].astype(np.int16) for i in range(3))
    warm = np.clip(r - b, 0, 255).astype(np.uint8)
    warm = cv2.GaussianBlur(warm, (3, 3), 0)
    t, m = cv2.threshold(warm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return m


def check_copper(card, expected, valid, ppm, cfg, ignore=None):
    """Compares a bare board's copper with the Gerber layer: opens, shorts, extra and lost copper."""
    c = cfg["checks"]
    real = copper_of(card)
    k = 2 * int(round(c["copper_tolerance_mm"] * ppm)) + 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    ok = cv2.erode(valid, ker) > 0
    if ignore is not None: ok &= ignore == 0
    lost = ((cv2.erode(expected, ker) > 0) & (real == 0) & ok).astype(np.uint8)
    extra = ((cv2.dilate(expected, ker) == 0) & (real > 0) & ok).astype(np.uint8)
    _, nets = cv2.connectedComponents((expected > 0).astype(np.uint8))
    out = []
    for m, sign in ((lost, -1), (extra, 1)):
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        for i in range(1, n):
            if st[i, 4] / ppm ** 2 < c["copper_min_area_mm2"]: continue
            x, y, w, h = (int(v) for v in st[i, :4])
            g = k + 3
            Y, X = slice(max(y - g, 0), y + h + g), slice(max(x - g, 0), x + w + g)
            touched = cv2.dilate((lab[Y, X] == i).astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
            if sign > 0:
                joined = np.unique(nets[Y, X][touched]); joined = joined[joined > 0]
                kind, text = ("short", "Copper joins two separate tracks") if len(joined) > 1 else ("extra_copper", "Extra copper")
            else:
                want = (expected[Y, X] > 0).astype(np.uint8)
                have = want & (real[Y, X] > 0)
                have = cv2.morphologyEx(have, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                kind, text = ("open_circuit", "Track is cut") if cv2.connectedComponents(have)[0] > cv2.connectedComponents(want)[0] else ("lost_copper", "Copper is missing")
            out.append(Finding(kind, "design", (x / ppm, y / ppm, (x + w) / ppm, (y + h) / ppm), 1.0, text, certain=True))
    return out
