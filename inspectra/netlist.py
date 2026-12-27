"""Draft connection list: which pin of which part is connected to which other pins.

The scan of the bare board gives the copper (trace.py). The parts list gives position, package and rotation of each part.
Put together, "R1 pin 2 is connected to U1 pin 5". It is a draft for drawing a schematic: a person must check it.
Nothing is guessed silently: a pin without copper, a pin between two nets and an unknown package are listed as doubts.
"""
import csv
import io
import re
import numpy as np

# Two-pad parts: distance from the middle to each pad, in mm. Pin 1 is left at 0 degrees (IPC and KiCad).
TWO = {"0402": .48, "0603": .8, "0805": .95, "1206": 1.48, "1210": 1.48, "2010": 2.3, "2512": 2.95, "SOD-323": 1.05, "SOD-123": 1.65, "SMA": 2.0, "SMB": 2.15, "SMC": 3.4}
FIXED = {"SOT-23-5": [("1", -1.14, -.95), ("2", -1.14, 0), ("3", -1.14, .95), ("4", 1.14, .95), ("5", 1.14, -.95)],
         "SOT-23-6": [("1", -1.14, -.95), ("2", -1.14, 0), ("3", -1.14, .95), ("4", 1.14, .95), ("5", 1.14, 0), ("6", 1.14, -.95)],
         "SOT-23": [("1", -.94, -.95), ("2", -.94, .95), ("3", .94, 0)],
         "SOT-223": [("1", -3.15, -2.3), ("2", -3.15, 0), ("3", -3.15, 2.3), ("2", 3.15, 0)]}


def _rows(n, pitch, across, first_at_pin1=False):
    """Two rows of pins: down the left side, up the right side."""
    half = n // 2; y = lambda i: (i - (half - 1) / 2) * pitch
    return [(str(i + 1), -across, y(i)) for i in range(half)] + [(str(half + i + 1), across, y(half - 1 - i)) for i in range(half)]


def footprint(package):
    """Returns the possible pin layouts [(pin, x, y)] with y downwards, and whether pins go through the board. None = not known."""
    p = package.upper().replace("_", "-")
    for k in sorted(FIXED, key=len, reverse=True):
        if k in p and (k != "SOT-23" or not re.search(r"SOT-23-[58]", p)): return [FIXED[k]], False
    if m := re.search(r"(?:PINHEADER|PINSOCKET|HEADER|CONN|JST)\D*?-?(?:0?1X)?0*(\d+)", p):
        n = int(m[1]); q = re.search(r"P(\d\.\d+)", p); pitch = float(q[1]) if q else 2.54
        if 1 <= n <= 40 and "2X" not in p:
            # CAD programs measure a connector from pin 1 or from its middle; both are tried.
            return [[(str(i + 1), 0, (i - (n - 1) / 2) * pitch) for i in range(n)], [(str(i + 1), 0, i * pitch) for i in range(n)]], True
        return None, True
    if m := re.search(r"(TSSOP|MSOP|SSOP|SOIC|SOP|SO|DIP)-?(\d+)(W?)", p):
        kind, n = m[1], int(m[2])
        if n < 4 or n % 2: return None, False
        if kind == "DIP":
            f = _rows(n, 2.54, 3.81); return [f, [(a, x + 3.81, y + (n // 2 - 1) * 1.27) for a, x, y in f]], True
        pitch, across = {"TSSOP": (.65, 2.86), "SSOP": (.65, 3.6), "MSOP": (.65 if n == 8 else .5, 2.2)}.get(kind, (1.27, 4.65 if m[3] or "7.5X" in p or n > 16 else 2.6))
        return [_rows(n, pitch, across)], False
    for k, d in TWO.items():
        if re.search(rf"(?<!\d){k}(?!\d)", p): return [[("1", -d, 0), ("2", d, 0)]], False
    return None, False


def _place(part, layout, bottom):
    a = np.deg2rad(part.turn); c, s = np.cos(a), np.sin(a)
    out = []
    for pin, x, y in layout:
        x, y = x * c + y * s, -x * s + y * c                # counter-clockwise, with y downwards
        out.append((pin, part.x + (-x if bottom else x), part.y + y))
    return out


def _net_at(numbers, x, y, ppm, reach=.3):
    """The nets below a pin and how much of the area is copper: [(net, share)], largest first."""
    X, Y, r = int(round(x * ppm)), int(round(y * ppm)), max(2, int(reach * ppm))
    v = numbers[max(Y - r, 0):max(Y + r + 1, 0), max(X - r, 0):max(X + r + 1, 0)]
    if not v.size: return []
    n = np.bincount(v.ravel()); n[0] = 0
    return [(int(i), n[i] / v.size) for i in np.argsort(-n) if n[i] > .08 * v.size]


def _read_part(part, side, numbers, ppm):
    layouts, through = footprint(part.package)
    if layouts is None: return None
    sides = [s for s in ("top", "bottom") if s in numbers] if through else [side]
    best = None
    for layout in layouts:
        pins = []
        for pin, x, y in _place(part, layout, side == "bottom"):
            found = max((_net_at(numbers[s], x, y, ppm) for s in sides), key=lambda f: f[0][1] if f else 0)
            pins.append({"pin": pin, "x": round(float(x), 2), "y": round(float(y), 2), "nets": found})
        hit = sum(bool(p["nets"]) for p in pins)
        if best is None or hit > best[0]: best = (hit, pins)
    return best[1]


def build(result, numbers, parts, ppm):
    """parts: [(Part, side)]. Returns {"nets", "parts", "doubts", "turned"}; positions are board mm seen from the top."""
    W, H = result["width"], result["height"]
    parts = [(p, s) for p, s in parts if s in numbers]

    def read(turned):
        import copy
        out = []
        for p, s in parts:
            q = copy.copy(p)
            if turned: q.x, q.y, q.turn = W - p.x, H - p.y, (p.turn + 180) % 360
            out.append((q, s, _read_part(q, s, numbers, ppm)))
        pins = [k for *_, r in out for k in (r or [])]
        return out, sum(bool(k["nets"]) for k in pins) / max(len(pins), 1)

    (straight, a), (over, b) = read(False), read(True)
    read_parts, hit, turned = (over, b, True) if b > a + .1 else (straight, a, False)
    doubts, nets, table = [], {}, []
    say = lambda text, x, y, ref="": doubts.append({"text": text, "x": round(float(x), 1), "y": round(float(y), 1), "ref": ref})
    known = sum(r is not None for *_, r in read_parts)
    if known and hit < .8:
        say(f"Only {hit:.0%} of the pins lie on copper. The parts list may belong to another board or start at another corner; do not trust this list", 0, 0)
    elif known and abs(a - b) <= .1 and min(a, b) > .5:
        say("The board may lie turned by 180 degrees: both ways fit equally well", 0, 0)
    for p, side, pins in read_parts:
        table.append({"ref": p.ref, "package": p.package, "side": side, "x": round(p.x, 2), "y": round(p.y, 2), "pins": len(pins or []), "known": pins is not None})
        if pins is None:
            # The pads are there, but nobody knows which pin is which.
            w, h = max(p.w, 2) / 2 + .6, max(p.h, 2) / 2 + .6; seen = 0
            for n in result["nets"]:
                for q in n["points"]:
                    if q["side"] in (side, "both") and abs(q["x"] - p.x) < w and abs(q["y"] - p.y) < h:
                        seen += 1; nets.setdefault(n["id"], []).append({"ref": p.ref, "pin": f"?{seen}", "x": q["x"], "y": q["y"], "side": side, "sure": False})
            say(f"{p.ref}: the package {p.package or '(empty)'} is not known, so its pin numbers are unknown ({seen} points found)", p.x, p.y, p.ref)
            continue
        for k in pins:
            if not k["nets"]: say(f"{p.ref} pin {k['pin']}: no copper found here", k["x"], k["y"], p.ref); continue
            (net, share), rest = k["nets"][0], k["nets"][1:]
            sure = not rest or rest[0][1] < .35 * share
            if not sure: say(f"{p.ref} pin {k['pin']}: it touches two nets", k["x"], k["y"], p.ref)
            nets.setdefault(net, []).append({"ref": p.ref, "pin": k["pin"], "x": k["x"], "y": k["y"], "side": side, "sure": sure})
    if "bottom" not in numbers: say("Only the top side was scanned: connections through the other side are missing", 0, 0)
    areas = {n["id"] for n in result["nets"] if n["area"]}
    order = sorted(nets, key=lambda n: (-len(nets[n]), nets[n][0]["ref"]))
    out = [{"id": n, "area": n in areas, "pins": sorted(nets[n], key=lambda p: (p["ref"], p["pin"].zfill(4)))} for n in order]
    return {"nets": out, "parts": table, "doubts": doubts, "turned": turned}


def to_csv(netlist):
    """One line for each pin. Pins with the same net are connected."""
    f = io.StringIO(); w = csv.writer(f, lineterminator="\n")
    w.writerow(["net", "part", "pin", "connected_to", "side", "x_mm", "y_mm", "check"])
    safe = lambda t: "'" + t if t[:1] in "=+-@" else t                    # a part name must not run as a spreadsheet formula
    for n in netlist["nets"]:
        for p in n["pins"]:
            others = [f"{q['ref']}.{q['pin']}" for q in n["pins"] if q is not p]
            w.writerow([f"N{n['id']}", safe(p["ref"]), p["pin"], safe(" ".join(others) or "nothing"), p["side"], p["x"], p["y"], "" if p["sure"] else "check"])
    return f.getvalue()
