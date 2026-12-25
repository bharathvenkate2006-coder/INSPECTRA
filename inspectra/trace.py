"""Copper map of a two-sided bare board: which points are connected to each other.

    1. Find the copper and the holes in the picture of each side.
    2. Turn the bottom picture over and lay it on the top one; the holes show how.
    3. Touching copper is one net. A hole with copper around it on both sides joins the two nets.

It sees only the two outer sides. Inner layers of a multilayer board stay invisible, and a hole with
copper on both sides is taken to be plated through. Uncertain places are listed, never hidden.
"""
import csv
import io
import json
from pathlib import Path
import cv2
import numpy as np

SIDES = ("top", "bottom")


class TraceError(RuntimeError):
    pass


# ---------- one side ----------
def _split(values):
    """Splits brightness into two groups. Returns the limit, or None when there is really only one group."""
    if len(values) < 100: return None
    t, _ = cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    lo, hi = values[values <= t], values[values > t]
    if len(lo) < 50 or len(hi) < 50: return None
    gap = float(hi.mean() - lo.mean())
    return t if gap > 12 and gap > 4 * (lo.std() + hi.std()) / 2 else None


def _even_light(shade, use, ppm):
    """Removes uneven light: a smooth curved surface is fitted together with the two shades, board and coated copper.

    A plain local average would not do: inside a large copper area it would take the copper for the board."""
    f = max(1, int(ppm / 4))
    v, u = np.log(shade[::f, ::f].astype(np.float32) + 1), use[::f, ::f]
    H, W = v.shape
    y, x = np.mgrid[0:H, 0:W]; x, y = x / W * 2 - 1, y / H * 2 - 1
    base = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y, x ** 3, x * x * y, x * y * y, y ** 3], -1)
    A, b = base[u], v[u]
    if len(b) < 200: return shade
    d = (v - cv2.blur(v, (9, 9)))[u]
    noise = 3 * 1.48 * float(np.median(np.abs(d))) + .02
    best = None
    # Three starting guesses: little copper, much copper, about half. The one that explains the picture best wins.
    for c in (d > noise, d > -noise, d > 0):
        c = c.astype(np.float64)
        for _ in range(25):
            if not 0 < c.mean() < 1: c = np.zeros_like(c)
            w = np.linalg.lstsq(np.c_[A, c], b, rcond=None)[0]
            left = b - A @ w[:-1]
            new = (np.abs(left - w[-1]) < np.abs(left)).astype(np.float64)
            if (new == c).all(): break
            c = new
        miss = float(np.minimum(np.abs(left - w[-1]), np.abs(left)).mean())
        if best is None or miss < best[0]: best = (miss, w)
    w = best[1]
    if w[-1] < 0: w[0] += w[-1]
    H0, W0 = shade.shape
    light = cv2.resize((base @ w[:-1]).astype(np.float32), (W0, H0), interpolation=cv2.INTER_LINEAR)
    return np.clip(shade / np.exp(light) * float(np.exp(np.median(base[u] @ w[:-1]))), 0, 255).astype(np.uint8)


def read_side(img, ppm, finish="gold"):
    """Returns copper mask, holes [(x, y, diameter) in mm] and the mask of printed text."""
    img = img.copy()
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_BGR2HSV)
    pale = ((hsv[..., 1] < 60) & (hsv[..., 2] > 150)).astype(np.uint8)
    text = np.zeros_like(pale)
    if finish != "silver" and pale.any():               # white print hides what is below it
        text = cv2.dilate(pale, np.ones((5, 5), np.uint8))
        img = cv2.inpaint(img, text, 3, cv2.INPAINT_TELEA)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    bright = img.max(2)
    dark = (bright < .45 * np.median(bright)).astype(np.uint8)
    n, _, st, mid = cv2.connectedComponentsWithStats(dark)
    H, W = dark.shape
    holes = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        d = 2 * np.sqrt(area / np.pi)
        if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1 or not .25 * ppm <= d <= 8 * ppm: continue
        if max(w, h) > 1.35 * min(w, h) or area < .65 * w * h: continue
        holes.append((mid[i][0] / ppm, mid[i][1] / ppm, d / ppm))
    warm = np.clip(img[..., 2].astype(np.int16) - img[..., 0], 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(warm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    copper = warm > max(t, 25)
    if finish == "silver": copper |= pale > 0
    # Copper under coloured coating is a lighter shade of the board.
    k = np.ones((7, 7), np.uint8)
    plain = (cv2.dilate(copper.astype(np.uint8), k) == 0) & (cv2.dilate(dark, k) == 0)
    shade = _even_light(img[..., 1], plain, ppm)
    t = _split(shade[plain])
    if t is not None: copper |= shade > t
    copper &= dark == 0
    copper = cv2.morphologyEx(copper.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(copper, connectivity=4)
    keep = st[:, 4] >= .04 * ppm ** 2; keep[0] = False
    copper = keep[lab].astype(np.uint8)
    if copper.mean() < .002: raise TraceError("No copper can be seen in the picture. Check the light")
    return copper, holes, text


# ---------- both sides together ----------
def _fit(a, b, reach):
    """Lays points b on points a. Returns 2x3 matrix, matched pairs, error in mm."""
    m = np.hstack([np.eye(2), np.zeros((2, 1))])
    for r in (reach, reach / 2, .4, .4):
        moved = b @ m[:, :2].T + m[:, 2]
        d = np.linalg.norm(a[:, None] - moved[None], axis=2)
        i, j = d.argmin(1), d.argmin(0)
        pairs = [(p, i[p]) for p in range(len(a)) if j[i[p]] == p and d[p, i[p]] < r]
        if len(pairs) < 3: return m, [], 9.0
        new, _ = cv2.estimateAffinePartial2D(b[[q for _, q in pairs]], a[[p for p, _ in pairs]], method=cv2.RANSAC, ransacReprojThreshold=.3)
        if new is None or abs(np.hypot(*new[:, 0]) - 1) > .03: return m, [], 9.0
        m = new
    d = np.linalg.norm(a[:, None] - (b @ m[:, :2].T + m[:, 2])[None], axis=2)
    i, j = d.argmin(1), d.argmin(0)
    pairs = [(p, int(i[p])) for p in range(len(a)) if j[i[p]] == p and d[p, i[p]] < .4]
    return m, pairs, float(np.sqrt(np.mean([d[p, q] ** 2 for p, q in pairs]))) if pairs else 9.0


def lay_together(top, bottom, size_top, size_bottom):
    """Finds how the bottom picture lies on the top one. Refuses when the holes do not prove it."""
    if abs(size_top[0] - size_bottom[0]) > 1.5 or abs(size_top[1] - size_bottom[1]) > 1.5:
        raise TraceError(f"The two sides differ in size: {size_top[0]:.1f} x {size_top[1]:.1f} and {size_bottom[0]:.1f} x {size_bottom[1]:.1f} mm. Is it the same board?")
    if len(top) < 4 or len(bottom) < 4:
        raise TraceError(f"Too few holes to join the sides: {len(top)} seen on top, {len(bottom)} on the bottom; at least 4 are needed")
    W, H = size_bottom
    ways = {"flipped": ((-1, W), (1, 0)), "flipped, half turn": ((1, 0), (-1, H)), "same": ((1, 0), (1, 0)), "same, half turn": ((-1, W), (-1, H))}
    a, tries = np.array(top)[:, :2], []
    for name, ((sx, ox), (sy, oy)) in ways.items():
        b = np.array(bottom)[:, :2] * [sx, sy] + [ox, oy]
        m, pairs, err = _fit(a, b, 2.0)
        full = m @ np.array([[sx, 0, ox], [0, sy, oy], [0, 0, 1.0]])
        tries.append((len(pairs), -err, name, full, pairs))
    tries.sort(key=lambda t: t[:2], reverse=True)
    n, err, name, m, pairs = tries[0]
    if n < 4 or n < .6 * min(len(top), len(bottom)):
        raise TraceError(f"The holes of the two sides do not match ({n} of {len(top)}). Is it the same board?")
    if n - tries[1][0] < max(2, .15 * n):
        raise TraceError("The holes look the same both ways round, so the sides cannot be joined safely")
    if name.startswith("same"): raise TraceError("This is the top side again. Turn the board over, then scan the bottom")
    return m, pairs, -err


def _thin(mask):
    """Reduces copper to centre lines (Zhang-Suen)."""
    a = np.pad((mask > 0).astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            p = [np.roll(a, s, (0, 1)) for s in ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))]
            total = sum(p)
            turns = sum(((p[i] == 0) & (p[(i + 1) % 8] == 1)).astype(np.uint8) for i in range(8))
            c = (p[0] * p[2] * p[4] == 0) & (p[2] * p[4] * p[6] == 0) if step == 0 else (p[0] * p[2] * p[6] == 0) & (p[0] * p[4] * p[6] == 0)
            drop = (a == 1) & (total >= 2) & (total <= 6) & (turns == 1) & c
            if drop.any(): a[drop] = 0; changed = True
        if not changed: return a[1:-1, 1:-1]


def _points(copper, lab, holes, ppm):
    """Places where something connects: holes, wide spots and track ends. Returns [(x, y, kind, label)] and the large areas' labels."""
    f = 2 if ppm >= 16 else 1
    small = cv2.resize(copper, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_NEAREST)
    q = ppm / f
    line = _thin(small)
    dist, sl = cv2.distanceTransform(small, cv2.DIST_L2, 5), cv2.connectedComponents(small, connectivity=4)[1]
    own, half = sl[line > 0], dist[line > 0]
    # The usual track width, without the large ground areas.
    each = {l: float(np.median(half[own == l])) for l in np.unique(own)}
    slim = 2.5 * np.percentile(list(each.values()), 20) if each else 0
    tracks = half[np.isin(own, [l for l, v in each.items() if v <= slim])]
    width = 2 * float(np.median(tracks)) if len(tracks) else .5 * q
    k = int(np.ceil(1.45 * width)) | 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    wide = cv2.morphologyEx(small, cv2.MORPH_OPEN, ker)
    for x, y, d in holes: cv2.circle(wide, (int(x * q), int(y * q)), int((d / 2 + .35) * q), 0, -1)     # a pad may sit beside its hole
    wide = cv2.morphologyEx(wide, cv2.MORPH_OPEN, ker)
    n, _, st, mid = cv2.connectedComponentsWithStats(wide)
    raw = [(*(mid[i] / q), "pad") for i in range(1, n) if max(st[i, 2:4]) < 8 * q]
    around = cv2.filter2D(line, -1, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT)
    broad = [l for l, v in each.items() if v > slim and v > .75 * q]        # a ground area has corners, not track ends
    raw += [(x / q, y / q, "end") for y, x in np.argwhere((line > 0) & (around == 2) & ~np.isin(sl, broad))]
    out = []
    H, W = lab.shape
    def label(x, y):
        X, Y = int(x * ppm), int(y * ppm); r = max(1, int(.15 * ppm))
        v = lab[max(Y - r, 0):Y + r + 1, max(X - r, 0):X + r + 1]; v = v[v > 0]
        return int(np.bincount(v).argmax()) if len(v) else 0
    for x, y, kind in raw:
        l = label(x, y)
        if not l or any(np.hypot(x - hx, y - hy) < d / 2 + (.5 if kind == "pad" else .9) for hx, hy, d in holes): continue
        if any(o[3] == l and np.hypot(x - o[0], y - o[1]) < 1.8 for o in out): continue
        out.append((x, y, kind, l))
    have = {o[3] for o in out}
    _, _, st, mid = cv2.connectedComponentsWithStats(copper, connectivity=4)
    base = int(lab[lab > 0].min()) - 1                   # the bottom's numbers continue after the top's
    for l in range(1, len(st)):                          # a round pad has no line and no ends
        if l + base not in have and max(st[l, 2:4]) < 4 * ppm and not any(np.hypot(*(mid[l] / ppm - [hx, hy])) < d / 2 + .9 for hx, hy, d in holes):
            out.append((*(mid[l] / ppm), "pad", l + base))
    areas = {int(np.bincount(v).argmax()) for b in broad if len(v := lab[cv2.resize((sl == b).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0]) and np.bincount(v).argmax()}
    return out, {a for a in areas if st[a - base, 4] > 25 * ppm ** 2}


def _doubts(lab, text, ppm, side):
    """Places where a person should look: very narrow gaps, very thin copper, copper below printed text."""
    out = []
    def spots(mask, words):
        n, _, _, mid = cv2.connectedComponentsWithStats(cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)))
        out.extend({"side": side, "x": round(float(m[0] / ppm), 1), "y": round(float(m[1] / ppm), 1), "text": words} for m in mid[1:n])
    k = np.ones((5, 5), np.uint8)
    f = lab.astype(np.float32)
    hi, lo = cv2.dilate(f, k), cv2.erode(np.where(f > 0, f, 1e9).astype(np.float32), k)
    spots((lo < 1e9) & (hi != lo) & (lab == 0), "Two tracks almost touch")
    m = (lab > 0).astype(np.uint8)
    core = cv2.erode(m, np.ones((3, 3), np.uint8))
    n, cl, st, mid = cv2.connectedComponentsWithStats(core, connectivity=4)
    big = [i for i in range(1, n) if st[i, 4] > .03 * ppm ** 2]
    owner = {}
    for i in big:
        x, y, w, h = st[i, :4]; own = lab[y:y + h, x:x + w][cl[y:y + h, x:x + w] == i]
        owner.setdefault(int(own[0]), []).append(i)
    split = [l for l, parts in owner.items() if len(parts) > 1]
    if split:
        neck = np.isin(lab, split) & (cv2.dilate(np.isin(cl, big).astype(np.uint8), k) == 0)
        spots(neck, "Very thin copper")
    if text.any():
        near = cv2.dilate(text, np.ones((3, 3), np.uint8)) > 0
        n, tl, _, _ = cv2.connectedComponentsWithStats(cv2.dilate(text, np.ones((9, 9), np.uint8)))
        hit = np.unique(tl[near & (lab > 0)]); hit = hit[hit > 0]
        if len(hit): spots(np.isin(tl, hit), "Printed text covers copper")
    return out


def connect(top_img, bottom_img, ppm, finish="gold"):
    """The whole job. Returns (result, net number picture of each side in top coordinates).

    bottom_img = None makes a map of the top alone. Then nobody knows where a hole leads, and the result says so."""
    one = bottom_img is None
    H, W = top_img.shape[:2]
    size = [(i.shape[1] / ppm, i.shape[0] / ppm) for i in (top_img, bottom_img) if i is not None]
    ct, ht, tt = read_side(top_img, ppm, finish)
    if one: cb, hb, tb, m, pairs, err = np.zeros_like(ct), [], np.zeros_like(tt), np.eye(2, 3), [], None
    else:
        cb, hb, tb = read_side(bottom_img, ppm, finish)
        m, pairs, err = lay_together(ht, hb, *size)
    px = m.copy(); px[:, 2] *= ppm
    lay = lambda i: cv2.warpAffine(i, px, (W, H), flags=cv2.INTER_NEAREST)
    cb, tb = lay(cb), lay(tb)
    hb = [(*(m[:, :2] @ [x, y] + m[:, 2]), d) for x, y, d in hb]
    lab = {"top": cv2.connectedComponents(ct, connectivity=4)[1], "bottom": cv2.connectedComponents(cb, connectivity=4)[1]}
    offset = int(lab["top"].max())
    lab["bottom"] = np.where(lab["bottom"] > 0, lab["bottom"] + offset, 0)
    parent = list(range(int(max(offset, lab["bottom"].max())) + 1))

    def root(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i

    def ring(side, x, y, d):
        """The copper that surrounds a hole on one side, or 0."""
        a = np.linspace(0, 2 * np.pi, 48, endpoint=False); r = d / 2 + .15
        X, Y = np.round((x + r * np.cos(a)) * ppm).astype(int), np.round((y + r * np.sin(a)) * ppm).astype(int)
        ok = (X >= 0) & (Y >= 0) & (X < W) & (Y < H)
        v = lab[side][Y[ok], X[ok]]; v = v[v > 0]
        if len(v) < .5 * len(a): return 0
        return int(np.bincount(v).argmax())

    points, doubts, areas = [], [], set()
    matched = {q for _, q in pairs}
    for p, q in pairs:
        t, b = ring("top", *ht[p]), ring("bottom", *hb[q])
        if t and b: parent[root(t)] = root(b)
        for side, l in (("top", t), ("bottom", b)):
            if l: points.append((ht[p][0], ht[p][1], "hole", l, "both" if t and b else side)); break
    for side, holes, seen in (("top", ht, {p for p, _ in pairs}), ("bottom", hb, matched)):
        for i, (x, y, d) in enumerate(holes):
            if i in seen: continue
            l, o = ring(side, x, y, d), ring("bottom" if side == "top" else "top", x, y, d)
            if l and o: parent[root(l)] = root(o)             # a hole goes through, also when print or dirt hides it
            if l: points.append((x, y, "hole", l, "both" if o else side))
            if not one: doubts.append({"side": side, "x": round(float(x), 1), "y": round(float(y), 1), "text": "This hole was seen on one side only"})
    for side, c, holes in (("top", ct, ht), ("bottom", cb, hb))[:1 if one else 2]:
        found, large = _points(c, lab[side], holes, ppm)
        points += [(x, y, k, l, side) for x, y, k, l in found]; areas |= large
    doubts += _doubts(lab["top"], tt, ppm, "top") + ([] if one else _doubts(lab["bottom"], tb, ppm, "bottom"))
    groups = {}
    for i in range(1, len(parent)): groups.setdefault(root(i), []).append(i)
    by = {}
    for p in points: by.setdefault(root(p[3]), []).append(p)
    order = sorted(groups, key=lambda g: (-len(by.get(g, [])), min(((p[1], p[0]) for p in by.get(g, [])), default=(9e9, 0))))
    number, nets = np.zeros(len(parent), np.int32), []
    for n, g in enumerate(order, 1):
        number[groups[g]] = n
        nets.append({"id": n, "area": any(root(a) == g for a in areas), "area_sides": sorted({"top" if a <= offset else "bottom" for a in areas if root(a) == g}),
                     "points": [{"side": s, "x": round(float(x), 1), "y": round(float(y), 1), "kind": k} for x, y, k, _, s in sorted(by.get(g, []), key=lambda p: (p[1], p[0]))]})
    result = {"width": W / ppm, "height": H / ppm, "nets": nets, "doubts": doubts,
              "holes": {"top": len(ht), "bottom": len(hb), "matched": len(pairs)}, "fit_mm": None if one else round(err, 2),
              "sides": ["top"] if one else list(SIDES), "drill": [[round(float(v), 2) for v in h] for h in ht + [h for i, h in enumerate(hb) if i not in matched]]}
    return result, {s: number[lab[s]] for s in result["sides"]}


# ---------- pictures and files ----------
def colour_map(numbers):
    n = int(numbers.max()) + 1
    hue = (np.arange(n) * 0.618034 * 180) % 180
    lut = cv2.cvtColor(np.dstack([hue, np.full(n, 170), np.where(np.arange(n) % 2, 245, 190)]).astype(np.uint8), cv2.COLOR_HSV2BGR)[0]
    lut[0] = (24, 27, 24)
    return lut[numbers]


def show_net(numbers, net):
    out = np.full((*numbers.shape, 3), (24, 27, 24), np.uint8)
    out[numbers > 0] = (70, 78, 70)
    out[numbers == net] = (80, 220, 255)
    return out


def one_diagram(result, numbers, ppm, net=0):
    """Both sides in one drawing, seen from the top: top copper red, bottom copper blue, holes white."""
    H, W = numbers["top"].shape
    out = np.full((H, W, 3), (24, 27, 24), np.float32)
    colours = {"bottom": (235, 150, 60), "top": (75, 85, 240)}
    for side in ("bottom", "top"):                       # the top lies above, slightly see-through
        if side not in numbers: continue
        n = numbers[side]
        large = np.isin(n, [k["id"] for k in result["nets"] if side in k["area_sides"]])
        strength = np.where(n == 0, 0, np.where(large, .22, .85)).astype(np.float32)
        colour = np.full((H, W, 3), colours[side], np.float32)
        if net:
            strength = np.where(n == 0, 0, np.where(n == net, np.where(large, .5, 1), .25)).astype(np.float32)
            colour[n != net] = (95, 100, 95)
        out += (colour - out) * strength[..., None]
    out = out.astype(np.uint8).copy()
    for x, y, d in result["drill"]:
        c, r = (int(x * ppm), int(y * ppm)), int(d / 2 * ppm)
        cv2.circle(out, c, r, (12, 12, 12), -1); cv2.circle(out, c, r + 2, (235, 235, 235), 2, cv2.LINE_AA)
    return out


def to_csv(result):
    f = io.StringIO(); w = csv.writer(f, lineterminator="\n")
    w.writerow(["net", "point", "side", "x_mm", "y_mm", "type"])
    for n in result["nets"]:
        for i, p in enumerate(n["points"], 1): w.writerow([f"N{n['id']}", i, p["side"], p["x"], p["y"], p["kind"]])
    return f.getvalue()


def save(folder, result, numbers):
    folder = Path(folder)
    np.savez_compressed(folder / "nets.npz", **{s: n.astype(np.uint16) for s, n in numbers.items()})
    for s, n in numbers.items(): cv2.imwrite(str(folder / f"map_{s}.png"), colour_map(n))
    ppm = numbers["top"].shape[1] / result["width"]
    cv2.imwrite(str(folder / "map_both.png"), one_diagram(result, numbers, ppm))
    (folder / "connections.csv").write_text(to_csv(result))
    (folder / "result.json").write_text(json.dumps(result))       # last: its presence means the map is complete
