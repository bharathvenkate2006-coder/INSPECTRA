"""Measures where a tile really is, by matching it with the good card."""
import cv2
import numpy as np


def _edges(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def locate(tile, ref, mask=None, max_shift=100):
    """Shift (dx, dy) in px such that tile[y, x] == ref[y + dy, x + dx], with a 0..1 score.

    mask marks the valid pixels of ref (used while the good card is still being stitched).
    """
    s = .5
    a = cv2.resize(_edges(tile), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    b = _edges(ref)
    if mask is not None:
        b = b * (cv2.erode(mask, np.ones((9, 9), np.uint8)) > 0)
    b = cv2.resize(b, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    a, b = np.minimum(a, 160), np.minimum(b, 160)
    m = int(max_shift * s)
    if a.std() < 1 or b.std() < 1:
        return 0.0, 0.0, 0.0                                   # nothing to match on
    if mask is None:
        inner = a[m:-m, m:-m]
        if inner.size == 0 or inner.std() < 1: return 0.0, 0.0, 0.0
        r = _prefer_near(cv2.matchTemplate(b, inner, cv2.TM_CCOEFF_NORMED), m)
        _, score, _, (px, py) = cv2.minMaxLoc(r)
        off = m
    else:
        # The valid strip may touch the tile's edge, so pad the tile instead of shrinking the strip.
        X, Y = np.nonzero((b > 0).any(0))[0], np.nonzero((b > 0).any(1))[0]
        t = b[Y[0]:Y[-1] + 1, X[0]:X[-1] + 1]
        if min(t.shape) < 12 or (t > 25).sum() < 60: return 0.0, 0.0, 0.0
        pad = cv2.copyMakeBorder(a, m, m, m, m, cv2.BORDER_CONSTANT)
        win = pad[Y[0]:Y[-1] + 1 + 2 * m, X[0]:X[-1] + 1 + 2 * m]
        r = cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED, mask=(t > 0).astype(np.float32))
        r[~np.isfinite(r)] = 0
        r = _prefer_near(r, m)
        _, score, _, (px, py) = cv2.minMaxLoc(r)
        fx, fy = _sub(r, px, py)
        return -(px + fx - m) / s, -(py + fy - m) / s, float(score)
    fx, fy = _sub(r, px, py)
    return (px + fx - off) / s, (py + fy - off) / s, float(score)


def _prefer_near(r, m):
    """Straight tracks fit equally well anywhere along their length; then the nearest place wins."""
    y, x = np.mgrid[:r.shape[0], :r.shape[1]]
    return (r - .002 * np.hypot(x - m, y - m)).astype(np.float32)


def _sub(r, x, y):
    """Sub-pixel peak position."""
    def f(a, b, c):
        d = a - 2 * b + c
        return 0.0 if abs(d) < 1e-9 else float(np.clip(.5 * (a - c) / d, -.5, .5))
    fx = f(r[y, x - 1], r[y, x], r[y, x + 1]) if 0 < x < r.shape[1] - 1 else 0
    fy = f(r[y - 1, x], r[y, x], r[y + 1, x]) if 0 < y < r.shape[0] - 1 else 0
    return fx, fy
