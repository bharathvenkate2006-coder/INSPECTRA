"""Invents two-sided boards. Every connection is known, so the copper map can be checked against the truth."""
from collections import deque
import cv2
import numpy as np

PPM = 20
SIZE = (80.0, 50.0)
DEMO = 55                     # which random board the dashboard shows
STYLES = {"copper": {"board": (36, 72, 26), "track": (62, 140, 205), "pad": (62, 140, 205)},
          "green": {"board": (36, 104, 28), "track": (52, 138, 44), "pad": (70, 165, 215)}}


class Board:
    """nets: [{"pads": [(side, x, y)], "tracks": [(side, [(x, y), ...])], "vias": [(x, y)]}] in mm, seen from the top."""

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
                if t == s: cv2.rectangle(img, pt(x - .6, y - .5), pt(x + .6, y + .5), c["pad"], -1)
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


def errors(board, result, numbers, pours=()):
    """Compares a copper map with the truth. Returns a list of texts; empty means every connection is right."""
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
