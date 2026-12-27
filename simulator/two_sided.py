"""Invents two-sided boards. Every connection is known, so the program can be checked against the truth."""
from collections import deque
import cv2
import numpy as np

PPM = 20
SIZE = (80.0, 50.0)
STYLES = {"copper": {"board": (36, 72, 26), "track": (62, 140, 205), "pad": (62, 140, 205)},
          "green": {"board": (36, 104, 28), "track": (52, 138, 44), "pad": (70, 165, 215)}}


class Board:
    """nets: [{"pads": [(side, x, y)], "tracks": [(side, [(x, y), ...])], "vias": [(x, y)]}] in mm, seen from the top."""
    PAD = (.6, .5)

    def __init__(self, seed=0, nets=14, pitch=1.6, width=.5):
        self.width, self.nets = width, []
        rng = np.random.default_rng(seed)
        nx, ny = int((SIZE[0] - 6) / pitch), int((SIZE[1] - 6) / pitch)
        used = np.zeros((2, ny, nx), bool)
        at = lambda c: (3 + c[1] * pitch, 3 + c[0] * pitch)
        for y, x in ((0, 0), (0, nx - 1), (ny - 1, 0), (ny - 1, nx - 1)):          # room for mounting holes
            used[:, max(y - 2, 0):y + 3, max(x - 2, 0):x + 3] = True
        for _ in range(nets):
            cells, net, tree = [], {"pads": [], "tracks": [], "vias": []}, set()
            for _ in range(200):
                c = (int(rng.integers(ny)), int(rng.integers(nx)))
                near = used[:, max(c[0] - 1, 0):c[0] + 2, max(c[1] - 1, 0):c[1] + 2]
                if not near.any() and all(abs(c[0] - o[0]) + abs(c[1] - o[1]) > 4 for o in cells): cells.append(c)
                if len(cells) == rng.integers(2, 5): break
            if len(cells) < 2: continue
            through = [bool(rng.random() < .3) for _ in cells]
            home = [int(rng.random() < .35) for _ in cells]
            blocked = used.copy()
            start = [(s, *cells[0]) for s in ((0, 1) if through[0] else (home[0],))]
            tree.update(start); done = [0]
            for i in range(1, len(cells)):
                goal = {(s, *cells[i]) for s in ((0, 1) if through[i] else (home[i],))}
                path = self._route(blocked, tree, goal, through_ok=lambda c: self._free(used, c), pads={cells[j] for j in range(len(cells)) if not through[j]})
                if path is None: continue
                done.append(i); tree.update(path); tree.update(goal)
                run = [path[0]]
                for a, b in zip(path, path[1:]):
                    if a[0] != b[0]:
                        if len(run) > 1: net["tracks"].append((run[0][0], [at(p[1:]) for p in run]))
                        net["vias"].append(at(a[1:])); tree.update({(0, *a[1:]), (1, *a[1:])}); run = [b]
                    else: run.append(b)
                if len(run) > 1: net["tracks"].append((run[0][0], [at(p[1:]) for p in run]))
            if len(done) < 2: continue
            for i in done:
                if through[i]: net["vias"].append(at(cells[i]))
                else: net["pads"].append((home[i], *at(cells[i])))
            for s, y, x in tree: used[s, y, x] = True
            for x, y in net["vias"] + [p[1:] for p in net["pads"]]:              # keep neighbours off the wide spots
                r, c = round((y - 3) / pitch), round((x - 3) / pitch)
                used[:, max(r - 1, 0):r + 2, max(c - 1, 0):c + 2] = True
            net["vias"] = sorted(set(net["vias"])); self.nets.append(net)

    @staticmethod
    def _free(used, c): return not used[:, max(c[0] - 1, 0):c[0] + 2, max(c[1] - 1, 0):c[1] + 2].any()

    @staticmethod
    def _route(blocked, tree, goal, through_ok, pads):
        """Shortest way on two layers; other nets are walls."""
        came, q = {t: None for t in tree}, deque(sorted(tree))
        while q:
            c = q.popleft()
            if c in goal and c not in tree:
                path = [c]
                while came[path[-1]] is not None: path.append(came[path[-1]])
                return path[::-1]
            s, y, x = c
            steps = [(s, y, x + 1), (s, y, x - 1), (s, y + 1, x), (s, y - 1, x)]
            if (y, x) not in pads and through_ok((y, x)): steps.append((1 - s, y, x))
            for n in steps:
                if n in came or not (0 <= n[1] < blocked.shape[1] and 0 <= n[2] < blocked.shape[2]) or blocked[n]: continue
                if n[1:] in pads and n not in goal: continue
                came[n] = c; q.append(n)
        return None

    def _pour(self, s):
        """Large ground area on one side, kept away from the nets."""
        W, H = (int(v * PPM) for v in SIZE)
        m = np.zeros((H, W), np.uint8); m[PPM:-PPM, PPM:-PPM] = 1
        g, pt = int(.45 * PPM), lambda x, y: (int(round(x * PPM)), int(round(y * PPM)))
        for n in self.nets:
            for t, line in n["tracks"]:
                if t == s: cv2.polylines(m, [np.int32([pt(*p) for p in line])], False, 0, int(self.width * PPM) + 2 * g)
            for x, y in n["vias"]: cv2.circle(m, pt(x, y), int(.55 * PPM) + g, 0, -1)
            for t, x, y in n["pads"]:
                if t == s: cv2.rectangle(m, pt(x - 1.05, y - .95), pt(x + 1.05, y + .95), 0, -1)
        for x, y in ((3, 3), (SIZE[0] - 3, 3), (3, SIZE[1] - 3), (SIZE[0] - 3, SIZE[1] - 3)): cv2.circle(m, pt(x, y), int(2 * PPM), 0, -1)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        keep = st[:, 4] > PPM * PPM; keep[0] = False
        return keep[lab]

    def draw(self, side, style="copper", text=False, seed=0, pour=False):
        """The picture of one side as the camera sees it: the bottom is mirrored."""
        c, s = STYLES[style], int(side == "bottom")
        W, H = (int(v * PPM) for v in SIZE)
        img = np.empty((H, W, 3), np.uint8); img[:] = c["board"]
        pt = lambda x, y: (int(round(x * PPM)), int(round(y * PPM)))
        if pour: img[self._pour(s)] = c["track"]
        w = max(1, int(round(self.width * PPM)))
        for n in self.nets:
            for t, line in n["tracks"]:
                if t == s: cv2.polylines(img, [np.int32([pt(*p) for p in line])], False, c["track"], w)
        for n in self.nets:
            for x, y in n["vias"]: cv2.circle(img, pt(x, y), int(.55 * PPM), c["pad"], -1)
            for t, x, y in n["pads"]:
                if t == s: cv2.rectangle(img, pt(x - self.PAD[0], y - self.PAD[1]), pt(x + self.PAD[0], y + self.PAD[1]), c["pad"], -1)
        for n in self.nets:
            for x, y in n["vias"]: cv2.circle(img, pt(x, y), int(.25 * PPM), (14, 14, 14), -1)
        for x, y in ((3, 3), (SIZE[0] - 3, 3), (3, SIZE[1] - 3), (SIZE[0] - 3, SIZE[1] - 3)): cv2.circle(img, pt(x, y), int(1.4 * PPM), (14, 14, 14), -1)
        if s: img = cv2.flip(img, 1).copy()
        if text: cv2.putText(img, "INSPECTRA " + side.upper(), pt(24, 4), cv2.FONT_HERSHEY_SIMPLEX, 1, (232, 236, 234), 2, cv2.LINE_AA)
        rng = np.random.default_rng(seed + s)
        img = cv2.GaussianBlur(img, (0, 0), .9)
        return np.clip(img + rng.normal(0, 1.5, img.shape[:2])[..., None], 0, 255).astype(np.uint8)

    def truth(self):
        """[(net number, side, x, y)] for every pad and hole."""
        return [(i, *p) for i, n in enumerate(self.nets) for p in [("top" if s == 0 else "bottom", x, y) for s, x, y in n["pads"]] + [("both", x, y) for x, y in n["vias"]]]


# An invented circuit for the connection list. Pin positions are written out here on purpose, apart from the program's own table.
# ref, package, x, y, rotation, pins {pin: (x, y) seen from the top, y downwards}
def _two(x, y, dx, dy): return {"1": (x - dx, y - dy), "2": (x + dx, y + dy)}


CIRCUIT_PARTS = [
    ("U1", "SOIC-8", 30, 25, 0, {**{str(i + 1): (27.4, 23.095 + 1.27 * i) for i in range(4)}, **{str(8 - i): (32.6, 23.095 + 1.27 * i) for i in range(4)}}),
    ("U2", "SOIC-8", 55, 25, 90, {**{str(i + 1): (53.095 + 1.27 * i, 27.6) for i in range(4)}, **{str(8 - i): (53.095 + 1.27 * i, 22.4) for i in range(4)}}),
    ("R1", "R_0805_2012Metric", 18, 20, 0, _two(18, 20, .95, 0)), ("R2", "R_0805_2012Metric", 18, 32, 180, _two(18, 32, -.95, 0)),
    ("R3", "1206", 42, 14, 90, _two(42, 14, 0, -1.48)), ("C1", "C_0805_2012Metric", 42, 36, 270, _two(42, 36, 0, .95)),
    ("C2", "1206", 68, 38, 0, _two(68, 38, 1.48, 0)), ("Q1", "SOT-23", 68, 16, 0, {"1": (67.06, 15.05), "2": (67.06, 16.95), "3": (68.94, 16)}),
    ("J1", "PinHeader_1x04_P2.54mm", 8, 25, 0, {str(i + 1): (8, 21.19 + 2.54 * i) for i in range(4)})]
CIRCUIT = [["J1.1", "U1.8", "U2.8", "R3.1", "C2.1"], ["J1.4", "U1.4", "U2.4", "C1.2", "Q1.2", "C2.2"], ["J1.2", "R1.1"], ["R1.2", "U1.3", "R2.1"],
           ["R2.2", "U1.1", "U2.3"], ["J1.3", "U1.2"], ["U1.6", "C1.1"], ["U2.1", "Q1.1"], ["Q1.3", "R3.2", "U2.6"]]


class CircuitBoard(Board):
    """A bare board made for known parts, so the finished connection list can be compared with the circuit."""
    PITCH, PAD = .635, (.42, .42)

    def __init__(self, order=0):
        self.width = .25; q = self.PITCH
        nx, ny = int((SIZE[0] - 6) / q), int((SIZE[1] - 6) / q)
        cell = lambda x, y: (int(round((y - 3) / q)), int(round((x - 3) / q)))
        at = lambda c: (3 + c[1] * q, 3 + c[0] * q)
        self.pins = {f"{r}.{p}": (xy, r.startswith("J")) for r, *_, pins in CIRCUIT_PARTS for p, xy in pins.items()}
        used = {}                                              # net -> cells that others must not enter
        own = {k: i for i, n in enumerate(CIRCUIT) for k in n}
        keep = lambda c, r: {(y, x) for y in range(c[0] - r, c[0] + r + 1) for x in range(c[1] - r, c[1] + r + 1)}
        for k, (xy, hole) in self.pins.items():
            for s in (0, 1) if hole else (0,): used.setdefault(own.get(k, k), set()).update((s, *c) for c in keep(cell(*xy), 2 if hole else 1))
        for x, y in ((3, 3), (SIZE[0] - 3, 3), (3, SIZE[1] - 3), (SIZE[0] - 3, SIZE[1] - 3)):
            used.setdefault("holes", set()).update((s, *c) for s in (0, 1) for c in keep(cell(x, y), 3))
        self.nets, self.missing = [None] * len(CIRCUIT), []
        for i in np.random.default_rng(order).permutation(len(CIRCUIT)):
            net, blocked = {"pads": [], "tracks": [], "vias": []}, np.zeros((2, ny, nx), bool)
            for n, cells in used.items():
                if n != i:
                    for s, y, x in cells:
                        if 0 <= y < ny and 0 <= x < nx: blocked[s, y, x] = True
            wide = cv2.dilate(blocked.any(0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            ends = [(cell(*self.pins[k][0]), self.pins[k][1]) for k in CIRCUIT[i]]
            tree = {(s, *ends[0][0]) for s in ((0, 1) if ends[0][1] else (0,))}
            mine = {c for e, _ in ends for c in keep(e, 2)}
            for k, (c, hole) in list(zip(CIRCUIT[i], ends))[1:]:
                path = self._route(blocked, tree, {(s, *c) for s in ((0, 1) if hole else (0,))}, lambda v: 2 < v[0] < ny - 3 and 2 < v[1] < nx - 3 and not wide[v] and v not in mine, set())
                if path is None: self.missing.append(k); continue
                tree.update(path); tree.update((s, *c) for s in ((0, 1) if hole else (0,)))
                used[i].update((s, y + a, x + b) for s, y, x in path for a in (-1, 0, 1) for b in (-1, 0, 1) if abs(a) + abs(b) < 1)
                run = [path[0]]
                for a, b in zip(path, path[1:]):
                    if a[0] != b[0]:
                        if len(run) > 1: net["tracks"].append((run[0][0], [at(p[1:]) for p in run]))
                        net["vias"].append(at(a[1:])); tree.update({(0, *a[1:]), (1, *a[1:])}); run = [b]
                        used[i].update((s, *v) for s in (0, 1) for v in keep(a[1:], 1))
                    else: run.append(b)
                if len(run) > 1: net["tracks"].append((run[0][0], [at(p[1:]) for p in run]))
            for k, (c, hole) in zip(CIRCUIT[i], ends):
                xy = self.pins[k][0]
                net["tracks"].append((0, [xy, at(c)]))                      # from the pad to the grid
                if hole: net["vias"].append(xy)
                else: net["pads"].append((0, *xy))
            self.nets[i] = net
        for k, (xy, hole) in self.pins.items():
            if k not in own: self.nets.append({"pads": [] if hole else [(0, *xy)], "tracks": [], "vias": [xy] if hole else []})

    def draw(self, side, style="green", text=False, seed=0, pour=False):
        return super().draw(side, style, text, seed, pour)


def write_parts(path):
    """The parts list as a CAD program writes it: Y counts upwards."""
    rows = ["Ref,Package,PosX,PosY,Rot,Side"] + [f"{r},{p},{x},{SIZE[1] - y},{t},top" for r, p, x, y, t, _ in CIRCUIT_PARTS]
    from pathlib import Path
    Path(path).write_text("\n".join(rows) + "\n")


def errors(board, result, numbers, pours=()):
    """Compares the copper that was found with the truth. Returns a list of texts; empty means every connection is right."""
    bad, seen = [], {}
    for net, side, x, y in board.truth():
        for s in ("top", "bottom") if side == "both" else (side,):
            X, Y = int(x * PPM), int(y * PPM)
            v = numbers[s][max(Y - 9, 0):Y + 10, max(X - 9, 0):X + 10]; v = v[v > 0]
            if not len(v): bad.append(f"no copper found at {side} {x:.1f},{y:.1f}"); continue
            seen.setdefault(net, set()).add(int(np.bincount(v).argmax()))
    for net, ids in seen.items():
        if len(ids) > 1: bad.append(f"net {net} fell apart into {len(ids)}")
    numbers = {s: n[:int(SIZE[1] * PPM), :int(SIZE[0] * PPM)] for s, n in numbers.items()}     # a scan may be a pixel larger
    owner, islands = {}, 0
    for s in pours:                                       # each part of a ground area is a net of its own
        _, lab = cv2.connectedComponents(board._pour(int(s == "bottom")).astype(np.uint8), connectivity=4)
        for i in range(1, lab.max() + 1):
            inside = cv2.erode((lab == i).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            v = numbers[s][inside[:numbers[s].shape[0], :numbers[s].shape[1]]]
            islands += 1
            ids = set(np.unique(v)) if len(v) else {0}
            if 0 in ids or len(ids) > 1: bad.append(f"a ground area on the {s} has gaps")
            for k in ids - {0}: owner.setdefault(int(k), set()).add(f"ground {s} {i}")
    for net, ids in seen.items():
        for i in ids: owner.setdefault(i, set()).add(net)
    bad += [f"nets {sorted(map(str, n))} were joined" for n in owner.values() if len(n) > 1]
    real = len(board.nets) + islands
    if len(result["nets"]) != real: bad.append(f"{len(result['nets'])} nets found, {real} are real")
    for n in result["nets"]:                             # each listed point must lie on its own net
        for p in n["points"]:
            X, Y = int(p["x"] * PPM), int(p["y"] * PPM)
            for s in ("top", "bottom") if p["side"] == "both" else (p["side"],):
                v = numbers[s][max(Y - 9, 0):Y + 10, max(X - 9, 0):X + 10]
                if n["id"] not in v: bad.append(f"point {p['x']},{p['y']} is listed under the wrong net")
    for net, side, x, y in board.truth():
        if not any(np.hypot(p["x"] - x, p["y"] - y) < .7 for n in result["nets"] for p in n["points"]): bad.append(f"point {side} {x:.1f},{y:.1f} is not in the list")
    return bad
