"""The power-up test: finds faulty parts by heat, without testing each part by hand.

The same part on a good card and on the tested card has the same surface, so comparing
part with part avoids most of the error caused by shiny surfaces.
"""
from dataclasses import dataclass, field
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
    base_map: np.ndarray = None             # the card before power is switched on
    rise_map: np.ndarray = None             # rise of every pixel at the end
    board_wh: tuple = (0, 0)
    pixels: dict = field(default_factory=dict)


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
    base = np.mean([hw.thermal() for _ in range(8)], axis=0)
    last = []
    times, rises, currents, aborted, frame, peak = [], {r: [] for r in px}, [], "", base, float(base.max())
    try:
        hw.power(True, p["voltage_v"], p["current_limit_a"])
        for i in range(int(t["duration_s"] / t["sample_s"])):
            hw.wait(t["sample_s"])
            frame, amps = hw.thermal(), hw.current()
            times.append((i + 1) * t["sample_s"]); currents.append(amps)
            d = frame - base; last = [*last[-7:], d]
            for r, (x0, y0, x1, y1) in px.items(): rises[r].append(float(d[y0:y1, x0:x1].max()))
            peak = max(peak, float(frame.max()))
            if on_sample: on_sample(times[-1], frame, amps)
            if peak >= t["abort_c"]: aborted = f"Power was switched off at {peak:.0f} C"
            elif amps >= .98 * p["current_limit_a"]: aborted = "Power was switched off: the card reached the current limit"
            elif stop(): aborted = "Stopped by the operator"
            if aborted: break
    finally:
        hw.power(False)
    return ThermalRun(times, rises, currents, peak, aborted, frame, small, base, np.mean(last, axis=0) if last else np.zeros_like(base), tuple(board_wh), px)


def signature(runs):
    """Learns the normal heat pattern from one or more good cards."""
    if any(r.aborted for r in runs): raise ValueError("An aborted run cannot be used as the good pattern")
    n = min(len(r.times) for r in runs)
    out = {"times": runs[0].times[:n], "current": float(np.mean([r.currents[-1] for r in runs])), "parts": {},
           "current_jumps": max(_jumps(r.currents) for r in runs)}
    if all(r.rise_map is not None for r in runs):
        out["rise_map"] = np.round(np.mean([r.rise_map for r in runs], axis=0), 2).tolist()
        out["base_map"] = np.round(np.mean([r.base_map for r in runs], axis=0), 2).tolist()
    for ref in runs[0].rises:
        c = np.array([r.rises[ref][:n] for r in runs])
        out["parts"][ref] = {"rise": np.round(c.mean(0), 2).tolist(), "spread": round(float(c[:, -10:].std()), 2)}
    return out


def _end(v): return float(np.median(v[-8:]))


def _jumps(currents):
    """How often the current drops or rises suddenly after the start."""
    a = np.array(currents[5:])
    return int((np.abs(np.diff(a)) > .2 * max(float(np.median(a)), .05)).sum()) if len(a) > 5 else 0


def _blobs(mask):
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    return [lab == i for i in range(1, n)]


def _mm(blob, board_wh, cfg):
    """The board area in mm that a group of thermal pixels covers."""
    fw, fh = cfg["thermal"]["fov_mm"]; ys, xs = np.nonzero(blob); ox, oy = fw / 2 - board_wh[0] / 2, fh / 2 - board_wh[1] / 2
    return (xs.min() / 32 * fw - ox, ys.min() / 24 * fh - oy, (xs.max() + 1) / 32 * fw - ox, (ys.max() + 1) / 24 * fh - oy)


def _spot(kind, at, score, text, certain=False):
    x, y = (at[0] + at[2]) / 2, (at[1] + at[3]) / 2
    return Finding(kind, "thermal", at, min(1, score), text.format(at=f"{x:.0f} mm from the left, {y:.0f} mm from the top"), "", certain)


def _hot_spots(run, good, hot, raw, cfg):
    """Heat that does not come from a part: a shorted or cracked track, or a leak in the board.
    Returns the findings and the parts that are only warmed by such a spot."""
    t, out, warmed = cfg["thermal"], [], set()
    want = np.array(good["rise_map"]); d = run.rise_map - want
    for blob in _blobs(d > np.maximum(t["hot_delta_c"], t["relative"] * want)):
        peak = float(d[blob].max()); y, x = np.unravel_index(np.argmax(np.where(blob, d, -np.inf)), d.shape)
        if any(x0 - 1 <= x <= x1 and y0 - 1 <= y <= y1 for x0, y0, x1, y1 in run.pixels.values()): continue     # a part explains it
        core = _mm(blob & (d > .5 * peak), run.board_wh, cfg)
        out.append(_spot("hot_spot", core, peak / 30, f"The board is {peak:.0f} C hotter than the good card {{at}}, beside the parts. Look for a shorted, cracked or burnt track", peak > 2 * t["hot_delta_c"]))
        for r in hot:
            x0, y0, x1, y1 = run.pixels[r]
            if raw[r][0] < .67 * peak and blob[y0:y1, x0:x1].any(): warmed.add(r)
    return out, warmed


def _wet_spots(run, good, cfg):
    """Evaporating water cools the card before power is switched on. A weak sign, so a person always decides."""
    a, b = run.base_map, np.array(good["base_map"])
    d = cv2.GaussianBlur(((a - np.median(a)) - (b - np.median(b))).astype(np.float32), (3, 3), 0)
    return [_spot("cool_spot", _mm(m, run.board_wh, cfg), -float(d[m].min()) / 5, f"Before power-on the board is {-d[m].min():.1f} C cooler than the good card {{at}}. It may be wet; dry it and test again")
            for m in _blobs(d < -cfg["thermal"]["wet_delta_c"]) if m.sum() >= 3]


def compare(run, good, parts, cfg):
    t, out = cfg["thermal"], []
    where = {p.ref: p for p in parts}
    n = len(run.times)
    if run.aborted:
        out.append(Finding("power_abort", "thermal", (0, 0, 0, 0), 1.0, run.aborted, certain=True))
    maps = "rise_map" in good and run.rise_map is not None       # patterns recorded by older versions have no maps
    if maps: out += _wet_spots(run, good, cfg)
    if n < 10:
        # Switched off at once: the warmest place still shows where the current goes.
        if maps and run.aborted and float(run.rise_map.max()) >= t["first_heat_c"]:
            m = run.rise_map >= max(.6 * float(run.rise_map.max()), t["first_heat_c"] / 2)
            big = max(_blobs(m), key=lambda b: run.rise_map[b].max())
            out.append(_spot("first_heat", _mm(big, run.board_wh, cfg), .8, "The first heat appeared {at}. Look for the short there"))
        return out
    raw = {}
    for ref, g in good["parts"].items():
        if ref not in run.rises or ref not in where: continue
        want, got = _end(g["rise"][:n]), _end(run.rises[ref])
        raw[ref] = (got - want, want, got, max(3 * g["spread"], 0))
    hot = {r for r, (d, w, g, s) in raw.items() if d > max(t["hot_delta_c"], t["relative"] * w, s)}
    cold = {r for r, (d, w, g, s) in raw.items() if -d > max(t["cold_delta_c"], t["relative"] * w, s)}
    if maps:
        spots, warmed = _hot_spots(run, good, hot, raw, cfg)
        out += spots; hot -= warmed
    amps, want = _end(run.currents), good["current"]
    warm = {r for r, (d, w, g, s) in raw.items() if w > t["cold_delta_c"] and r not in run.small}
    if want > .05 and amps < .1 * want:
        out.append(Finding("no_supply", "thermal", (0, 0, 0, 0), 1.0, f"The card draws almost no current ({amps:.2f} A; the good card draws {want:.2f} A). Look for a broken supply track, a blown fuse or a bad connector joint", certain=True))
        return out                                              # everything is cold; naming every part would only hide the reason
    if len(cold) >= 3 and cold & warm:
        q = [where[r].rect(.3) for r in cold]
        out.append(Finding("cold_area", "thermal", (min(b[0] for b in q), min(b[1] for b in q), max(b[2] for b in q), max(b[3] for b in q)), 1.0,
                           f"{', '.join(sorted(cold))} all stay cold. They may share a broken supply track or joint", certain=True))
        cold = set()
    if not run.aborted and _jumps(run.currents) > good.get("current_jumps", 0) + 3:
        out.append(Finding("unsteady_current", "thermal", (0, 0, 0, 0), .9, f"The current changed suddenly {_jumps(run.currents)} times. Look for a loose or cracked joint"))
    for r in sorted(hot, key=lambda r: -raw[r][0]):
        # Heat spreads: a warm neighbour of a much hotter part is not a second fault.
        near = [o for o in hot if o != r and raw[o][0] > 1.5 * raw[r][0] and np.hypot(where[o].x - where[r].x, where[o].y - where[r].y) < 18]
        if near: continue
        d, w, g, _ = raw[r]
        out.append(Finding("overheating_part", "thermal", where[r].rect(.3), min(1, d / 30), f"{r} is {d:.0f} C hotter than on the good card", r, r not in run.small))
    for r in sorted(cold):
        d, w, g, _ = raw[r]
        out.append(Finding("cold_part", "thermal", where[r].rect(.3), min(1, -d / 15), f"{r} stays cold; it may be dead or have no supply", r, r not in run.small))
    if abs(amps - want) > .25 * max(want, .05):
        out.append(Finding("current", "thermal", (0, 0, 0, 0), 1.0, f"The card draws {amps:.2f} A; the good card draws {want:.2f} A"))
    return out


def heat_picture(frame, size=(640, 480), marks=(), board_wh=None, cfg=None):
    lo, hi = float(np.percentile(frame, 2)), max(float(frame.max()), float(np.percentile(frame, 2)) + 5)
    g = np.clip((cv2.resize(frame, size, interpolation=cv2.INTER_CUBIC) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    out = cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)
    if marks and board_wh and cfg:
        fw, fh = cfg["thermal"]["fov_mm"]; kx, ky = size[0] / fw, size[1] / fh; ox, oy = fw / 2 - board_wh[0] / 2, fh / 2 - board_wh[1] / 2
        for i, f in enumerate(marks, 1):
            if f.box[2] <= f.box[0]: continue
            a, b = (int((f.box[0] + ox) * kx), int((f.box[1] + oy) * ky)), (int((f.box[2] + ox) * kx), int((f.box[3] + oy) * ky))
            cv2.rectangle(out, a, b, (255, 255, 255), 2); cv2.putText(out, str(i), (a[0] + 3, max(a[1] - 5, 14)), 0, .6, (255, 255, 255), 2)
    return out


def save_signature(path, sig): Path(path).write_text(json.dumps(sig))
def load_signature(path): return json.loads(Path(path).read_text()) if Path(path).exists() else None
