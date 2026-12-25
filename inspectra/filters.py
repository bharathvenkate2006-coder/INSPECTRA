"""The fixed image filters. Teaching, inspection and training all use this one function."""
import cv2
import numpy as np


def preprocess(img, flat=None):
    """Even out the light, remove light noise. Deliberately gentle so small defects survive."""
    out = img
    if flat is not None:                              # picture of a plain white sheet
        f = cv2.GaussianBlur(flat, (0, 0), 25).astype(np.float32) + 1
        gain = f.reshape(-1, 3).mean(0) / f
        out = np.clip(out.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return cv2.bilateralFilter(out, 5, 18, 3)


def sharpness(img):
    """Higher is sharper. Normalised by brightness so a dim picture is not called blurred."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    lap = cv2.Laplacian(g.astype(np.float32), cv2.CV_32F).var()
    return float(lap * (110.0 / max(g.mean(), 15.0)) ** 2)


def merge_lights(low, high):
    """Shiny solder saturates under one light; keep the better exposed of the two at each pixel."""
    a, b = low.astype(np.float32), high.astype(np.float32)
    wa = np.exp(-((a.mean(2) - 120) / 70) ** 2) + 1e-3
    wb = np.exp(-((b.mean(2) - 120) / 70) ** 2) + 1e-3
    wa, wb = cv2.GaussianBlur(wa, (0, 0), 3), cv2.GaussianBlur(wb, (0, 0), 3)
    return ((a * wa[..., None] + b * wb[..., None]) / (wa + wb)[..., None]).astype(np.uint8)
