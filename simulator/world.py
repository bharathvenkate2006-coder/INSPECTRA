"""Simulated machine: a bed, a card, both cameras, GRBL, power supply and thermal camera.

It lets the whole program run and be tested without hardware. The card is invented;
it is not a model of any real card.
"""
import re
import cv2
import numpy as np
from inspectra.board import BoardPose

PPM = 20
W, H = 100.0, 70.0

# ref, package, x, y, w, h, rotation, normal temperature rise (C)
PARTS = [
    ("U1", "SOIC-16", 50, 35, 10, 10, 0, 14), ("U2", "SOIC-8", 24, 20, 5, 6, 0, 9),
    ("U3", "SOIC-8", 78, 48, 5, 6, 0, 8), ("Q1", "TO-252", 14, 48, 7, 7, 0, 22),
    ("C1", "CAP-8", 14, 33, 8, 8, 0, 3), ("C2", "CAP-8", 88, 20, 8, 8, 0, 3),
    ("D1", "SMA", 30, 57, 5, 3, 0, 11), ("J1", "CONN", 50, 63, 22, 7, 0, 1),
    ("R1", "1206", 38, 15, 3.2, 1.6, 0, 6), ("R2", "1206", 46, 15, 3.2, 1.6, 0, 6),
    ("R3", "1206", 54, 15, 3.2, 1.6, 0, 6), ("R4", "1206", 62, 15, 3.2, 1.6, 0, 6),
    ("R5", "1206", 70, 30, 3.2, 1.6, 0, 7), ("R6", "1206", 32, 40, 3.2, 1.6, 0, 7),
    ("C3", "1206", 66, 42, 3.2, 1.6, 0, 1), ("C4", "1206", 34, 30, 3.2, 1.6, 0, 1),
]
TRACES = [
    [(10, 10), (38, 10), (38, 15)], [(46, 15), (46, 8), (90, 8), (90, 20)], [(54, 15), (54, 28)],
    [(62, 15), (62, 24), (70, 24), (70, 30)], [(24, 23), (24, 40), (32, 40)], [(14, 48), (22, 48), (22, 57), (30, 57)],
    [(34, 30), (43, 30)], [(57, 38), (62, 38), (62, 42), (66, 42)], [(78, 45), (78, 36), (57, 36)],
    [(78, 51), (78, 60), (62, 60)], [(14, 33), (14, 26), (21, 26)], [(70, 30), (84, 30), (84, 22)],
]
HOLES = [(4, 4), (96, 4), (4, 66), (96, 66)]
VISUAL_FAULTS = {
    "missing_part": "R3 not fitted", "shifted_part": "R5 moved by 1.2 mm", "rotated_part": "C3 turned by 20 degrees",
    "reversed_ic": "U2 fitted the wrong way round", "solder_bridge": "Solder bridge on U1 pins",
    "scratch": "Scratch across the board", "open_track": "Track cut", "short": "Copper short between tracks",
}
THERMAL_FAULTS = {"overheating_part": "Q1 runs too hot", "dead_part": "U3 stays cold", "short_part": "C2 is shorted and heats up",
                  "hot_track": "Shorted track gets hot between the parts", "hot_connector": "Bad joint on connector J1 gets hot",
                  "broken_supply": "Broken supply track: Q1, D1, U2 and R6 stay cold", "no_supply": "Card gets no supply at all",
                  "loose_joint": "Loose joint: the current keeps dropping out", "wet_spot": "Moisture on the card"}
NO_SUPPLY = ("Q1", "D1", "U2", "R6")


def _pt(x, y):
    return int(round(x * PPM)), int(round(y * PPM))


def draw_copper(canvas, colour, stage="assembled", faults=()):
    for t in TRACES:
        cv2.polylines(canvas, [np.int32([_pt(*p) for p in t])], False, colour, int(0.6 * PPM))
        for end in (t[0], t[-1]):
            cv2.circle(canvas, _pt(*end), int(0.8 * PPM), colour, -1)


def pads(part):
    ref, pack, x, y, w, h, *_ = part
    if pack.startswith("SOIC"):
        n = int(pack.split("-")[1]) // 2
        pitch = 1.27
        return [(x + sx * (w / 2 - .4), y + (i - (n - 1) / 2) * pitch * (h / (n * pitch + .5)), 1.6, .6) for sx in (-1, 1) for i in range(n)]
    if pack == "CONN":
        return []
    return [(x - w / 2, y, 1.2, min(h, 2.4)), (x + w / 2, y, 1.2, min(h, 2.4))]


def render_card(faults=(), stage="assembled", seed=0):
    rng = np.random.default_rng(seed)
    img = np.empty((int(H * PPM), int(W * PPM), 3), np.uint8)
    copper = (62, 140, 205) if stage == "bare" else (52, 138, 44)
    img[:] = (36, 72, 26) if stage == "bare" else (36, 104, 28)
    draw_copper(img, copper)
    if "open_track" in faults:
        cv2.rectangle(img, _pt(65, 7), _pt(66, 9), (36, 72, 26) if stage == "bare" else (36, 104, 28), -1)
    if "short" in faults:
        cv2.line(img, _pt(38, 10), _pt(46, 10), copper, int(.6 * PPM))
    for h in HOLES:
        if stage != "bare":
            cv2.circle(img, _pt(*h), int(1.9 * PPM), (120, 190, 215), -1)
        cv2.circle(img, _pt(*h), int(1.4 * PPM), (14, 14, 14), -1)
    for i, p in enumerate(PARTS):
        for x, y, w, h in pads(p):
            cv2.rectangle(img, _pt(x - w / 2, y - h / 2), _pt(x + w / 2, y + h / 2), (190, 198, 200) if stage != "bare" else copper, -1)
        if stage == "bare" or (p[0] == "R3" and "missing_part" in faults):
            continue
        _draw_part(img, p, faults)
        if p[0][0] in "RCU":
            cv2.putText(img, p[0], _pt(p[2] - 1, p[3] - p[5] / 2 - .8), cv2.FONT_HERSHEY_SIMPLEX, .8, (225, 232, 228), 2, cv2.LINE_AA)
    if "solder_bridge" in faults:
        ps = pads(PARTS[0])
        cv2.ellipse(img, _pt(ps[2][0], (ps[2][1] + ps[3][1]) / 2), (12, 20), 0, 0, 360, (205, 212, 214), -1)
    if "scratch" in faults:
        cv2.line(img, _pt(82, 58), _pt(93, 50), (190, 215, 205), 6, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), .9)
    grain = rng.normal(0, 1.5, img.shape[:2])[..., None]
    return np.clip(img + grain, 0, 255).astype(np.uint8)


def _draw_part(img, part, faults):
    ref, pack, x, y, w, h, *_ = part
    turn = 20 if ref == "C3" and "rotated_part" in faults else 180 if ref == "U2" and "reversed_ic" in faults else 0
    if ref == "R5" and "shifted_part" in faults:
        x += 1.2
    m = int(max(w, h) * 1.6 * PPM) | 1
    tile, mask = np.zeros((m, m, 3), np.uint8), np.zeros((m, m), np.uint8)
    c = m // 2

    def box(x0, y0, x1, y1, col):
        a, b = (int(c + x0 * PPM), int(c + y0 * PPM)), (int(c + x1 * PPM), int(c + y1 * PPM))
        cv2.rectangle(tile, a, b, col, -1)
        cv2.rectangle(mask, a, b, 255, -1)

    if pack.startswith("SOIC"):
        box(-w / 2 + 1, -h / 2, w / 2 - 1, h / 2, (38, 36, 36))
        cv2.circle(tile, (int(c + (-w / 2 + 1.8) * PPM), int(c + (-h / 2 + .8) * PPM)), 8, (150, 150, 150), -1)
        cv2.putText(tile, ref + "A", (int(c - .9 * PPM), c + 6), cv2.FONT_HERSHEY_SIMPLEX, .6, (170, 170, 170), 2, cv2.LINE_AA)
    elif pack.startswith("CAP"):
        cv2.circle(mask, (c, c), int(w / 2 * PPM), 255, -1)
        cv2.circle(tile, (c, c), int(w / 2 * PPM), (165, 165, 168), -1)
        cv2.ellipse(tile, (c, c), (int(w / 2 * PPM),) * 2, 0, 120, 240, (40, 40, 45), -1)
    elif pack == "CONN":
        box(-w / 2, -h / 2, w / 2, h / 2, (205, 208, 210))
        for i in range(8):
            cv2.circle(tile, (int(c + (i - 3.5) * 2.5 * PPM), c), 14, (70, 150, 190), -1)
    elif ref[0] == "C":
        box(-w / 2, -h / 2, w / 2, h / 2, (105, 150, 185))
        box(-w / 2, -h / 2, -w / 2 + .5, h / 2, (200, 205, 208)); box(w / 2 - .5, -h / 2, w / 2, h / 2, (200, 205, 208))
    else:
        box(-w / 2, -h / 2, w / 2, h / 2, (34, 32, 34))
        if ref[0] == "R":
            box(-w / 2, -h / 2, -w / 2 + .5, h / 2, (200, 205, 208)); box(w / 2 - .5, -h / 2, w / 2, h / 2, (200, 205, 208))
            cv2.putText(tile, "103", (c - 17, c + 6), cv2.FONT_HERSHEY_SIMPLEX, .55, (220, 220, 220), 1, cv2.LINE_AA)
        elif ref[0] == "D":
            box(-w / 2 + .5, -h / 2, -w / 2 + 1.1, h / 2, (215, 215, 215))
    if turn:
        r = cv2.getRotationMatrix2D((c, c), turn, 1)
        tile, mask = cv2.warpAffine(tile, r, (m, m)), cv2.warpAffine(mask, r, (m, m))
    x0, y0 = int(x * PPM) - c, int(y * PPM) - c
    H_, W_ = img.shape[:2]
    a0, b0, a1, b1 = max(x0, 0), max(y0, 0), min(x0 + m, W_), min(y0 + m, H_)
    sel = mask[b0 - y0:b1 - y0, a0 - x0:a1 - x0] > 127
    img[b0:b1, a0:a1][sel] = tile[b0 - y0:b1 - y0, a0 - x0:a1 - x0][sel]


class SimWorld:
    def __init__(self, cfg, faults=(), stage="assembled", pose=None, bias=(0.7, -0.5), jitter=0.06, seed=0, blur=0.0, picture=None):
        unknown = set(faults) - set(VISUAL_FAULTS) - set(THERMAL_FAULTS)
        if unknown:
            raise ValueError(f"Unknown simulated fault: {sorted(unknown)}")
        self.cfg, self.faults, self.bias, self.jitter, self.blur = cfg, set(faults), np.array(bias), jitter, blur
        self.rng = np.random.default_rng(seed)
        w, h = (W, H) if picture is None else (picture.shape[1] / PPM, picture.shape[0] / PPM)
        self.pose = pose or BoardPose(95, 55, 3.0, w, h)
        self.card = render_card(self.faults, stage, seed) if picture is None else picture
        self.power_on, self.t = False, 0.0

    def _view(self, cx, cy, ppm, size, noise=2.0):
        m = self.pose.matrix()                       # board mm -> machine mm
        a = np.zeros((2, 3))
        a[:, :2] = m[:, :2] * ppm / PPM
        a[:, 2] = (m[:, 2] - [cx, cy]) * ppm + np.array(size) / 2
        out = cv2.warpAffine(self.card, a, tuple(size), flags=cv2.INTER_AREA if ppm < PPM else cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(20, 19, 20))
        return np.clip(out + self.rng.normal(0, noise, out.shape), 0, 255).astype(np.uint8)

    def overview(self):
        size = self.cfg["overview"]["size_px"]
        t = self.cfg["machine"]["travel_mm"]
        return self._view(t[0] / 2, t[1] / 2, size[0] / t[0], size)

    def closeup(self, pos):
        c = self.cfg["closeup"]
        real = np.array(pos[:2]) + self.bias + self.rng.normal(0, self.jitter, 2)
        img = self._view(real[0], real[1], c["size_px"][0] / c["fov_mm"][0], c["size_px"])
        return cv2.GaussianBlur(img, (0, 0), self.blur) if self.blur else img

    def rises(self):
        """Steady temperature rise for each part of the card."""
        out = {p[0]: float(p[7]) for p in PARTS}
        if "overheating_part" in self.faults: out["Q1"] = 48.0
        if "dead_part" in self.faults: out["U3"] = 0.3
        if "short_part" in self.faults: out["C2"] = 40.0
        if "broken_supply" in self.faults: out.update({r: 0.2 for r in NO_SUPPLY})
        if "no_supply" in self.faults: out = {r: 0.0 for r in out}
        return out

    def thermal_frame(self):
        fw, fh = self.cfg["thermal"]["fov_mm"]
        gx, gy = np.meshgrid((np.arange(32) + .5) / 32 * fw - fw / 2 + W / 2, (np.arange(24) + .5) / 24 * fh - fh / 2 + H / 2)
        img = np.full((24, 32), 26.0)
        grow = 1 - np.exp(-self.t / 18)
        rises = self.rises()
        for ref, _, x, y, w, h, *_ in PARTS:
            s = max(w, h) / 2 + 1.2
            img += rises[ref] * grow * np.exp(-(((gx - x) ** 2 + (gy - y) ** 2) / (2 * s ** 2)))
        spot = lambda x, y, s: np.exp(-(((gx - x) ** 2 + (gy - y) ** 2) / (2 * s ** 2)))
        if "hot_track" in self.faults: img += 28 * grow * spot(74, 8, 3.5)
        if "hot_connector" in self.faults: img += 25 * grow * spot(43, 64, 3.5)
        if "wet_spot" in self.faults: img -= 2.5 * spot(66, 54, 6)            # evaporating water cools the card
        return (img + self.rng.normal(0, .25, img.shape)).astype(np.float32)

    def current(self):
        if not self.power_on: return 0.0
        if "no_supply" in self.faults: return .002
        amps = .42 + (.35 if "short_part" in self.faults else 0) + (.15 if "overheating_part" in self.faults else 0) - (.05 if "dead_part" in self.faults else 0)
        amps += (.2 if "hot_track" in self.faults else 0) - (.17 if "broken_supply" in self.faults else 0)
        return amps * (.5 if "loose_joint" in self.faults and self.rng.random() < .25 else 1)


class SimLink:
    """Answers like GRBL 1.1 on a serial port."""
    def __init__(self):
        self.replies, self.pos, self.log = [], [0.0, 0.0, 0.0], []

    def write(self, data):
        text = data.decode(errors="replace")
        if text == "?":
            self.replies.append("<Idle|WPos:%.3f,%.3f,%.3f|FS:0,0>" % tuple(self.pos)); return
        if text in ("!", "\x18"): return
        for line in text.strip().splitlines():
            self.log.append(line)
            if line.startswith("G1"):
                for a, v in re.findall(r"([XYZ])(-?[\d.]+)", line):
                    self.pos["XYZ".index(a)] = float(v)
            self.replies.append("ok")

    def readline(self):
        return (self.replies.pop(0) + "\r\n").encode() if self.replies else b""

    def close(self): pass


def write_design_files(folder):
    """Exports the demo card as Gerber and pick-and-place, like a CAD program would."""
    from pathlib import Path
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    c = lambda v: str(int(round(v * 1e6)))
    g = ["%FSLAX46Y46*%", "%MOMM*%", "%ADD10C,0.600*%", "%ADD11C,1.600*%", "%LPD*%", "G01*"]
    fl = lambda x, y: f"X{c(x)}Y{c(H - y)}"         # Gerber counts Y upwards
    g.append("D10*")
    for t in TRACES:
        g.append(fl(*t[0]) + "D02*"); g += [fl(*p) + "D01*" for p in t[1:]]
    g.append("D11*"); g += [fl(*e) + "D03*" for t in TRACES for e in (t[0], t[-1])]
    sizes = {}
    for p in PARTS:
        for x, y, w, h in pads(p): sizes.setdefault((round(w, 3), round(h, 3)), []).append((x, y))
    for i, ((w, h), pts) in enumerate(sizes.items(), 12):
        g.append(f"%ADD{i}R,{w:.3f}X{h:.3f}*%"); g.append(f"D{i}*"); g += [fl(x, y) + "D03*" for x, y in pts]
    (folder / "demo_copper.gbr").write_text("\n".join(g + ["M02*"]) + "\n")
    rows = ["Designator,Package,Mid X,Mid Y,Rotation,Layer"] + [f"{r},{k},{x}mm,{H - y}mm,{rot},Top" for r, k, x, y, w, h, rot, _ in PARTS]
    (folder / "demo_parts.csv").write_text("\n".join(rows) + "\n")
    return folder / "demo_copper.gbr", folder / "demo_parts.csv"
