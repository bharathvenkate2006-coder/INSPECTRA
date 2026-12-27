"""What a correct card looks like: from a known-good card, Gerber and pick-and-place files."""
from dataclasses import dataclass, field, asdict
from pathlib import Path
import csv
import json
import re
import cv2
import numpy as np

PACKAGE_MM = {"0402": (1, .5), "0603": (1.6, .8), "0805": (2, 1.25), "1206": (3.2, 1.6), "SOT-23": (2.9, 2.4),
              "SOIC-8": (5, 6), "SOIC-14": (8.7, 6), "SOIC-16": (10, 10), "TO-252": (7, 7), "SMA": (5, 3), "CAP-8": (8, 8)}


@dataclass
class Part:
    ref: str
    x: float
    y: float
    w: float
    h: float
    package: str = ""
    turn: float = 0.0                     # degrees, counter-clockwise as in CAD

    def rect(self, margin=0.0):
        return self.x - self.w / 2 - margin, self.y - self.h / 2 - margin, self.x + self.w / 2 + margin, self.y + self.h / 2 + margin


@dataclass
class Design:
    """All positions are board mm from the top-left corner."""
    card_id: str
    stage: str
    width: float
    height: float
    ppm: int
    image: np.ndarray                     # picture of the good card
    parts: list = field(default_factory=list)
    copper: np.ndarray = None             # expected copper from Gerber, 0/255
    drawn: bool = False                   # True when image is drawn from Gerber, not photographed

    def rois(self):
        """Areas worth visiting: parts, copper and any visible detail of the good card."""
        if self.stage == "assembled" and self.parts:
            boxes = [p.rect(1.0) for p in self.parts]
        else:
            boxes = []
        g = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(g, (5, 5), 0), 30, 80)
        if self.copper is not None:
            edges |= self.copper
        cell = 5 * self.ppm
        for y in range(0, g.shape[0], cell):
            for x in range(0, g.shape[1], cell):
                if (edges[y:y + cell, x:x + cell] > 0).mean() > .004:
                    boxes.append((x / self.ppm, y / self.ppm, (x + cell) / self.ppm, (y + cell) / self.ppm))
        return boxes

    def save(self, root):
        d = Path(root) / self.card_id
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / "good.png"), self.image)
        if self.copper is not None:
            cv2.imwrite(str(d / "copper.png"), self.copper)
        meta = {k: getattr(self, k) for k in ("card_id", "stage", "width", "height", "ppm", "drawn")}
        meta["parts"] = [asdict(p) for p in self.parts]
        (d / "design.json").write_text(json.dumps(meta, indent=1))

    @classmethod
    def load(cls, root, card_id):
        d = Path(root) / card_id
        if not (d / "design.json").exists():
            return None
        m = json.loads((d / "design.json").read_text())
        parts = [Part(**p) for p in m.pop("parts")]
        cop = d / "copper.png"
        return cls(**m, image=cv2.imread(str(d / "good.png")), parts=parts,
                   copper=cv2.imread(str(cop), 0) if cop.exists() else None)


def read_pick_and_place(path, board_height, side="top"):
    """CSV with designator, package, X, Y columns. Y counts upwards in CAD, so it is flipped."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        text = f.read()
    rows = list(csv.reader(text.splitlines(), delimiter="\t" if "\t" in text.splitlines()[0] else ","))
    heads = [re.sub(r"[^a-z]", "", h.lower()) for h in rows[0]]

    def col(*names, need=True):
        for n in names:
            if n in heads: return heads.index(n)
        if need: raise ValueError(f"The pick-and-place file has no {names[0]} column")

    cr, cx, cy = col("designator", "ref", "refdes"), col("midx", "x", "posx", "centerx"), col("midy", "y", "posy", "centery")
    cp, cl, ca = col("package", "footprint", need=False), col("layer", "side", need=False), col("rotation", "rot", need=False)

    def mm(s):
        v = float(re.sub(r"[^\d.eE+-]", "", s.lower().replace("mm", "").replace("mil", "")))
        return v * .0254 if "mil" in s.lower() else v

    parts = []
    for r in rows[1:]:
        if len(r) <= max(cr, cx, cy) or not r[cr].strip(): continue
        if cl is not None and not r[cl].lower().startswith(side[0]): continue
        pack = r[cp].strip() if cp is not None else ""
        size = next((s for k, s in sorted(PACKAGE_MM.items(), key=lambda t: -len(t[0])) if k.lower() in pack.lower()), None)
        w, h = size or (0, 0)                     # 0 = unknown, measured on the good card
        turn = float(r[ca] or 0) if ca is not None else 0.0
        if round(turn / 90) % 2: w, h = h, w
        parts.append(Part(r[cr].strip(), mm(r[cx]), board_height - mm(r[cy]), w, h, pack, turn % 360))
    return parts


def part_mask(img, ppm):
    """Pixels that do not look like bare board, with thin tracks removed."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    base = np.median(lab.reshape(-1, 3), 0)
    d = np.linalg.norm((lab - base) * [.7, 1, 1], axis=2)
    m = (d > 28).astype(np.uint8) * 255
    k = max(3, int(.8 * ppm)) | 1
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def find_parts(img, ppm):
    """Without a pick-and-place file, propose parts from the picture; the operator can rename them."""
    m = part_mask(img, ppm)
    e = int(.8 * ppm)                             # slivers of the bed along the board edge
    m[:e] = 0; m[-e:] = 0; m[:, :e] = 0; m[:, -e:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((ppm, ppm), np.uint8))
    n, _, st, ce = cv2.connectedComponentsWithStats(m)
    board = img.shape[0] * img.shape[1]
    keep = [i for i in range(1, n) if 1.2 * ppm ** 2 < st[i, 4] < .25 * board]
    keep.sort(key=lambda i: (round(ce[i][1] / ppm / 8), ce[i][0]))
    return [Part(f"P{k}", (st[i, 0] + st[i, 2] / 2) / ppm, (st[i, 1] + st[i, 3] / 2) / ppm, st[i, 2] / ppm, st[i, 3] / ppm)
            for k, i in enumerate(keep, 1)]


def measure_unknown_sizes(parts, img, ppm):
    found = find_parts(img, ppm)
    for p in parts:
        if p.w: continue
        near = [f for f in found if abs(f.x - p.x) < f.w / 2 and abs(f.y - p.y) < f.h / 2]
        p.w, p.h = (near[0].w, near[0].h) if near else (3.0, 3.0)
    return parts


class GerberError(ValueError):
    pass


def render_gerber(path, width, height, ppm):
    """Draws an RS-274X copper layer. Refuses unsupported features rather than drawing them wrongly."""
    img = np.zeros((int(round(height * ppm)), int(round(width * ppm))), np.uint8)
    text = Path(path).read_text(errors="replace").replace("\n", "").replace("\r", "")
    scale, decimals, ap, cur, tone = 1.0, (6, 6), {}, None, 255
    x = y = 0.0
    region, contour, mode = False, [], 1
    pt = lambda px, py: (int(round(px * ppm * 16)), int(round((height - py) * ppm * 16)))   # 4 fractional bits

    def flash(shape, dims, px, py):
        if shape == "C":
            cv2.circle(img, pt(px, py), int(round(dims[0] / 2 * ppm * 16)), tone, -1, cv2.LINE_8, 4)
        elif shape == "R":
            w, h = dims[0], dims[1]
            cv2.fillPoly(img, [np.int32([pt(px + a * w / 2, py + b * h / 2) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])], tone, cv2.LINE_8, 4)
        elif shape == "O":
            w, h = dims[0], dims[1]; r = min(w, h) / 2
            dx, dy = max(w / 2 - r, 0), max(h / 2 - r, 0)
            stroke(px - dx, py - dy, px + dx, py + dy, 2 * r)
        else:
            raise GerberError(f"Aperture type {shape!r} is not supported")

    def stroke(x0, y0, x1, y1, dia):
        cv2.line(img, pt(x0, y0), pt(x1, y1), tone, max(1, int(round(dia * ppm))), cv2.LINE_8, 4)

    for block in re.findall(r"%[^%]*%|[^*%]+\*", text):
        if block.startswith("%"):
            for cmd in filter(None, block.strip("%").split("*")):
                if cmd.startswith("FS"):
                    m = re.match(r"FSLAX(\d)(\d)Y\d\d", cmd)
                    if not m: raise GerberError("Only absolute, leading-zero-omitted coordinates are supported")
                    decimals = (int(m[1]), int(m[2]))
                elif cmd.startswith("MO"): scale = 25.4 if cmd[2:4] == "IN" else 1.0
                elif cmd.startswith("ADD"):
                    m = re.match(r"ADD(\d+)([A-Za-z_.$][\w.$]*),?(.*)", cmd)
                    ap[int(m[1])] = (m[2], [float(v) * scale for v in m[3].split("X") if v])
                elif cmd.startswith("LP"): tone = 255 if cmd[2] == "D" else 0
                elif cmd[:2] in ("AM", "AB", "SR") and cmd not in ("SR", "SRX1Y1I0J0"):
                    raise GerberError(f"Gerber feature {cmd[:2]} is not supported; export without macros")
            continue
        cmd = block[:-1].strip()
        if cmd.startswith("G04") or cmd in ("M02", "M00", "G74", "G75", "G90", "G70", "G71"): continue
        for g in re.findall(r"G0*([123])(?!\d)", cmd): mode = int(g)
        if "G36" in cmd: region, contour = True, []; continue
        if "G37" in cmd:
            if len(contour) > 2: cv2.fillPoly(img, [np.int32([pt(*p) for p in contour])], tone, cv2.LINE_8, 4)
            region, contour = False, []; continue
        m = re.fullmatch(r"(?:G54)?D(\d+)", cmd)
        if m and int(m[1]) >= 10:
            cur = ap.get(int(m[1]))
            if cur is None: raise GerberError(f"Aperture D{m[1]} is not defined")
            continue
        d = re.search(r"D0?([123])$", cmd)
        if not d: continue
        nx = re.search(r"X([+-]?\d+)", cmd); ny = re.search(r"Y([+-]?\d+)", cmd)
        x1 = int(nx[1]) / 10 ** decimals[1] * scale if nx else x
        y1 = int(ny[1]) / 10 ** decimals[1] * scale if ny else y
        op = int(d[1])
        if op == 1:
            if mode != 1: raise GerberError("Curved tracks are not supported; export arcs as segments")
            if region: contour.append((x1, y1))
            else:
                if cur is None or cur[0] not in "CR": raise GerberError("Unsupported track aperture")
                stroke(x, y, x1, y1, cur[1][0])
        elif op == 2:
            if region:
                if len(contour) > 2: cv2.fillPoly(img, [np.int32([pt(*p) for p in contour])], tone, cv2.LINE_8, 4)
                contour = [(x1, y1)]
        else:
            if cur is None: raise GerberError("Flash without an aperture")
            flash(*cur, x1, y1)
        x, y = x1, y1
    return img


def design_from_gerber(card_id, path, width, height, ppm):
    """A bare board can be checked from its Gerber file alone, with no good board."""
    copper = render_gerber(path, width, height, ppm)
    img = np.empty((*copper.shape, 3), np.uint8)
    img[:] = (36, 72, 26)
    img[copper > 0] = (62, 140, 205)
    return Design(card_id, "bare", width, height, ppm, img, [], copper, True)
