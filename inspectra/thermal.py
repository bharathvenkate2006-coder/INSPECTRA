"""The power-up test: finds faulty parts by heat, without testing each part by hand.

The same part on a good card and on the tested card has the same surface, so comparing
part with part avoids most of the error caused by shiny surfaces.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import cv2
import numpy as np
from .compare import Finding
from .config import missing_power_values


class PowerNotAllowed(RuntimeError):
    pass


@dataclass
class ThermalRun:
    times: list
    rises: dict                 # part -> temperature rise at each time
    currents: list
    peak_c: float
    aborted: str
    last_frame: np.ndarray
    small: list                 # parts smaller than the camera can resolve


def part_pixels(parts, board_wh, cfg):
    """Which thermal pixels cover each part. The board is centred below the thermal camera."""
    fw, fh = cfg["thermal"]["fov_mm"]
    out, small = {}, []
    for p in parts:
        cx, cy = (p.x - board_wh[0] / 2 + fw / 2) / fw * 32, (p.y - board_wh[1] / 2 + fh / 2) / fh * 24
        w, h = p.w / fw * 32, p.h / fh * 24
        x0, x1 = int(np.floor(cx - w / 2 + .3)), int(np.ceil(cx + w / 2 - .3))
        y0, y1 = int(np.floor(cy - h / 2 + .3)), int(np.ceil(cy + h / 2 - .3))
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(max(x1, x0 + 1), 32), min(max(y1, y0 + 1), 24)
        if x0 >= 32 or y0 >= 24 or x1 <= x0 or y1 <= y0: continue
        out[p.ref] = (x0, y0, x1, y1)
        if w < 1.5 or h < 1.5: small.append(p.ref)
    return out, small


def run_test(hw, card, parts, board_wh, cfg, on_sample=None, stop=lambda: False):
    missing = missing_power_values(card)
    if missing:
        raise PowerNotAllowed("The power-up test is locked. Ask the card's owner for: " + ", ".join(missing))
    t, p = cfg["thermal"], card["power"]
    px, small = part_pixels(parts, board_wh, cfg)
    base = np.mean([hw.thermal() for _ in range(5)], axis=0)
    times, rises, currents, aborted, frame, peak = [], {r: [] for r in px}, [], "", base, float(base.max())
    try:
        hw.power(True, p["voltage_v"], p["current_limit_a"])
        for i in range(int(t["duration_s"] / t["sample_s"])):
            hw.wait(t["sample_s"])
            frame, amps = hw.thermal(), hw.current()
            times.append((i + 1) * t["sample_s"]); currents.append(amps)
            d = frame - base
            for r, (x0, y0, x1, y1) in px.items(): rises[r].append(float(d[y0:y1, x0:x1].max()))
            peak = max(peak, float(frame.max()))
            if on_sample: on_sample(times[-1], frame, amps)
            if peak >= t["abort_c"]: aborted = f"Power was switched off at {peak:.0f} C"
            elif amps >= .98 * p["current_limit_a"]: aborted = "Power was switched off: the card reached the current limit"
            elif stop(): aborted = "Stopped by the operator"
            if aborted: break
    finally:
        hw.power(False)
    return ThermalRun(times, rises, currents, peak, aborted, frame, small)


def signature(runs):
    """Learns the normal heat pattern from one or more good cards."""
    if any(r.aborted for r in runs): raise ValueError("An aborted run cannot be used as the good pattern")
    n = min(len(r.times) for r in runs)
    out = {"times": runs[0].times[:n], "current": float(np.mean([r.currents[-1] for r in runs])), "parts": {}}
    for ref in runs[0].rises:
        c = np.array([r.rises[ref][:n] for r in runs])
        out["parts"][ref] = {"rise": np.round(c.mean(0), 2).tolist(), "spread": round(float(c[:, -10:].std()), 2)}
    return out


def _end(v): return float(np.median(v[-8:]))


def compare(run, good, parts, cfg):
    t, out = cfg["thermal"], []
    where = {p.ref: p for p in parts}
    n = len(run.times)
    if run.aborted:
        out.append(Finding("power_abort", "thermal", (0, 0, 0, 0), 1.0, run.aborted, certain=True))
    if n < 10: return out
    raw = {}
    for ref, g in good["parts"].items():
        if ref not in run.rises or ref not in where: continue
        want, got = _end(g["rise"][:n]), _end(run.rises[ref])
        raw[ref] = (got - want, want, got, max(3 * g["spread"], 0))
    hot = {r for r, (d, w, g, s) in raw.items() if d > max(t["hot_delta_c"], t["relative"] * w, s)}
    cold = {r for r, (d, w, g, s) in raw.items() if -d > max(t["cold_delta_c"], t["relative"] * w, s)}
    for r in sorted(hot, key=lambda r: -raw[r][0]):
        # Heat spreads: a warm neighbour of a much hotter part is not a second fault.
        near = [o for o in hot if o != r and raw[o][0] > 1.5 * raw[r][0] and np.hypot(where[o].x - where[r].x, where[o].y - where[r].y) < 18]
        if near: continue
        d, w, g, _ = raw[r]
        out.append(Finding("overheating_part", "thermal", where[r].rect(.3), min(1, d / 30), f"{r} is {d:.0f} C hotter than on the good card", r, r not in run.small))
    for r in sorted(cold):
        d, w, g, _ = raw[r]
        out.append(Finding("cold_part", "thermal", where[r].rect(.3), min(1, -d / 15), f"{r} stays cold; it may be dead or have no supply", r, r not in run.small))
    amps, want = _end(run.currents), good["current"]
    if abs(amps - want) > .25 * max(want, .05):
        out.append(Finding("current", "thermal", (0, 0, 0, 0), 1.0, f"The card draws {amps:.2f} A; the good card draws {want:.2f} A"))
    return out


def heat_picture(frame, size=(640, 480)):
    lo, hi = float(np.percentile(frame, 2)), max(float(frame.max()), float(np.percentile(frame, 2)) + 5)
    g = np.clip((cv2.resize(frame, size, interpolation=cv2.INTER_CUBIC) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)


def save_signature(path, sig): Path(path).write_text(json.dumps(sig))
def load_signature(path): return json.loads(Path(path).read_text()) if Path(path).exists() else None
