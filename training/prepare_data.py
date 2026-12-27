"""Turns the downloaded public pictures and the operator's decisions into YOLO training folders.

Pictures of one physical board never appear in more than one split. The public set's own
split mixes them, which makes a model look much better than it is.

    python -m training.prepare_data bare
    python -m training.prepare_data assembly
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import re
import shutil
import sys
import zipfile
import cv2
import numpy as np
import yaml
from inspectra.config import load_config

BARE = ["mouse_bite", "spur", "missing_hole", "short", "open_circuit", "spurious_copper"]
VAL_BOARDS, TEST_BOARDS = {"10"}, {"11", "12"}


def board_of(name):
    """rotation_90_light_08_spur_03_1_600.jpg -> 08"""
    m = re.search(r"light_(\d\d)_", name)
    if not m: raise ValueError(f"No board number in {name!r}")
    return m[1]


def split_of(board): return "val" if board in VAL_BOARDS else "test" if board in TEST_BOARDS else "train"


def start(out):
    shutil.rmtree(out, ignore_errors=True)
    for s in ("train", "val", "test"):
        for k in ("images", "labels"): (out / k / s).mkdir(parents=True)


def finish(out, names):
    (out / "data.yaml").write_text(yaml.safe_dump({"path": str(out), "train": "images/train", "val": "images/val", "test": "images/test", "names": dict(enumerate(names))}))
    print({s: len(list((out / "images" / s).iterdir())) for s in ("train", "val", "test")})


def bare(raw, out):
    import pyarrow.parquet as pq
    start(out)
    for f in sorted(raw.glob("*.parquet")):
        for batch in pq.ParquetFile(f).iter_batches(64):
            for r in batch.to_pylist():
                name = Path(r["label"]["name"]).stem
                s = split_of(board_of(name))
                (out / "images" / s / f"{name}.jpg").write_bytes(r["image"]["bytes"])
                (out / "labels" / s / f"{name}.txt").write_text("".join(f"{b['object_class']} " + " ".join(f"{v:.5f}" for v in b["bbox"]) + "\n" for b in r["label"]["bboxes"]))
    finish(out, BARE)


def fingerprint(img):
    """64 bits that stay nearly the same when a picture is resized, compressed or slightly brightened."""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    return np.packbits(g[:, 1:] > g[:, :-1])


def fingerprints(img):
    """All eight ways the same picture can be turned or mirrored."""
    img = cv2.resize(img, (144, 144), interpolation=cv2.INTER_AREA)
    return [fingerprint(np.rot90(m, k).copy()) for m in (img, img[:, ::-1]) for k in range(4)]


# Sources of the public set that are not used:
#   zurab_bga   screenshots and collages with about twelve overlapping boxes per picture
#   vattipalli  stock photographs with watermarks and AI-made pictures; the right to use them is unclear
SKIP = ("zurab_bga", "vattipalli")
ASSEMBLY = ["insufficient_solder", "excess_solder", "solder_bridge", "solder_void", "missing_component", "shifted_component", "burn", "physical_damage", "oxidation"]
CHANGED = re.compile(r"__r\d+$|__(?:noise|changeLight|filp)_")      # turned, noisy, mirrored or brightened copies


def photo_group(name):
    """Pictures of one board, or taken within the same few minutes, share a group."""
    b = re.sub(r"__(r\d+|full|t\d+_\d+|part\d+)", "", name)
    b = re.sub(r"__(?:noise|changeLight|filp)_", "__", b)
    if m := re.match(r"sssssc_assembly__(\d+)_", b): return "line-" + m[1]
    if m := re.match(r"neazu_solder__(\w+?)__", b): return "xray-" + m[1]
    if m := re.search(r"(20\d{6})_(\d\d)_?(\d\d)", b): return f"time-{m[1]}-{int(m[2]) * 60 + int(m[3])}"
    return b


def _look(job):
    path, name = job
    with zipfile.ZipFile(path) as z: img = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
    return None if img is None else (fingerprints(img), float(img.std()))


def assembly(raw, out, near=4):
    """Public set "PCB Solder & Assembly Defect Detection", with a new split.

    The published split has copies of 86 photographs (with noise added) in more than one part, so it measures memory.
    Here all pictures of one board stay together, and only unchanged photographs are used for validation and test."""
    start(out)
    names = list(yaml.safe_load((raw / "data.yaml").read_text())["names"])
    bits = np.array([bin(i).count("1") for i in range(256)], np.uint8)
    pics, parent = [], {}

    def root(g):
        parent.setdefault(g, g)
        while parent[g] != g: g = parent[g]
        return g

    with zipfile.ZipFile(raw / "images_and_labels.zip") as z:
        files = set(z.namelist())
        wanted = sorted(f for f in files if "images/" in f and Path(f).suffix.lower() in (".jpg", ".jpeg", ".png") and not Path(f).name.startswith(SKIP))
        with ProcessPoolExecutor(6) as pool: looks = list(pool.map(_look, [(z.filename, n) for n in wanted], chunksize=32))
        for n, look in zip(wanted, looks):
            stem = Path(n).stem
            lab = str(Path(n.replace("images/", "labels/")).with_suffix(".txt"))
            if look is None or lab not in files: continue
            rows = [l.split() for l in z.read(lab).decode().splitlines() if l.strip()]
            rows = [(ASSEMBLY.index(names[int(r[0])]), *r[1:5]) for r in rows]
            pics.append((n, stem, photo_group(stem), rows, *look))
        # Minutes that follow each other are one session at the same table.
        times = sorted((g.rsplit("-", 1)[0], int(g.rsplit("-", 1)[1]), g) for g in {p[2] for p in pics} if g.startswith("time-"))
        for a, b in zip(times, times[1:]):
            if a[0] == b[0] and b[1] - a[1] <= 2: parent[root(b[2])] = root(a[2])
        # Pictures of one source that look the same join their groups, whatever they are called.
        # Not for neazu: its names hold the board's serial number, and its dark pictures all look alike.
        for source in sorted({p[1].split("__")[0] for p in pics} - {"neazu_solder"}):
            seen = [p for p in pics if p[1].startswith(source) and p[5] > 12]
            first = np.array([p[4][0] for p in seen])
            for k, p in enumerate(seen):
                for f in p[4]:
                    for m in np.flatnonzero(bits[first[:k] ^ f].sum(1) <= near): parent[root(p[2])] = root(seen[m][2])
        groups = {}
        for p in pics: groups.setdefault(root(p[2]), []).append(p)
        split = share(groups, len(ASSEMBLY))
        # Last safety net: a training picture that still looks like a validation or test picture is left out.
        held = np.array([f for p in pics if split[root(p[2])] != "train" and not p[1].startswith("neazu") and p[5] > 12 for f in p[4]])
        rng, used, twins = np.random.default_rng(1), {}, 0
        for g, members in groups.items():
            s = split[g]
            for n, stem, _, rows, prints, _ in members:
                if s != "train" and CHANGED.search(stem): continue
                if s == "train" and not stem.startswith("neazu") and len(held) and min(int(bits[held ^ f].sum(1).min()) for f in prints) <= near: twins += 1; continue
                if not rows and rng.random() > .25: continue            # most pictures without a defect are nearly black
                (out / "images" / s / Path(n).name).write_bytes(z.read(n))
                (out / "labels" / s / f"{stem}.txt").write_text("".join(" ".join(map(str, r)) + "\n" for r in rows))
                for r in rows: used.setdefault(ASSEMBLY[r[0]], {"train": 0, "val": 0, "test": 0})[s] += 1
        add_oxidation(raw, z, out)
    print("training pictures left out as look-alikes:", twins)
    print("groups of boards:", {s: sum(v == s for v in split.values()) for s in ("train", "val", "test")})
    for k, v in used.items(): print(f"  {k:20s}", v)
    finish(out, ASSEMBLY)


def add_oxidation(raw, z, out, pasted=300):
    """Few photographs of corroded boards exist. Every training photograph is used in all eight positions, and pieces of its
    corrosion are blended into other training pictures. Validation and test get real, unchanged photographs only."""
    k, rng = ASSEMBLY.index("oxidation"), np.random.default_rng(2)
    inside = {Path(n).stem: n for n in z.namelist() if "images/" in n}
    patches, count = [], {"train": 0, "val": 0, "test": 0}
    listed = yaml.safe_load(Path(__file__).with_name("oxidation.yaml").read_text())["photos"]

    def save(part, name, img, boxes, more=""):
        cv2.imwrite(str(out / "images" / part / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out / "labels" / part / f"{name}.txt").write_text(more + "".join(f"{k} {(a + c) / 2:.5f} {(b + d) / 2:.5f} {c - a:.5f} {d - b:.5f}\n" for a, b, c, d in boxes))

    for p in listed:
        own = raw / "oxidation" / f"{p['file']}.jpg"
        if own.exists(): data = own.read_bytes()
        elif p["file"] in inside: data = z.read(inside[p["file"]])
        else: print("oxidation photograph not found:", p["file"]); continue
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        img = cv2.resize(img, None, fx=(f := min(1, 1280 / max(img.shape[:2]))), fy=f, interpolation=cv2.INTER_AREA)
        count[p["part"]] += 1
        if p["part"] != "train": save(p["part"], "ox__" + p["file"], img, p["boxes"]); continue
        h, w = img.shape[:2]
        patches += [img[int(b * h):int(d * h), int(a * w):int(c * w)].copy() for a, b, c, d in p.get("crust", [])]
        for turn in range(8):
            m, boxes = (img[:, ::-1], [(1 - c, b, 1 - a, d) for a, b, c, d in p["boxes"]]) if turn > 3 else (img, p["boxes"])
            for _ in range(turn % 4): m, boxes = np.rot90(m), [(b, 1 - c, d, 1 - a) for a, b, c, d in boxes]
            save("train", f"ox__{p['file']}__{turn}", m.copy(), boxes)
    hosts = sorted(f for f in (out / "images/train").iterdir() if f.name.startswith(("sssssc", "numeric123", "cv_solder")))
    for i in range(pasted if hosts and patches else 0):
        f = hosts[rng.integers(len(hosts))]; host = cv2.imread(str(f)); more = (out / "labels/train" / f"{f.stem}.txt").read_text()
        H, W = host.shape[:2]; taken = [tuple(map(float, l.split()[1:5])) for l in more.splitlines()]; new = []
        for _ in range(rng.integers(1, 4)):
            q = np.rot90(patches[rng.integers(len(patches))], rng.integers(4))
            size = rng.uniform(.10, .40) * min(H, W) / max(q.shape[:2])
            q = cv2.resize(q, None, fx=size, fy=size, interpolation=cv2.INTER_AREA if size < 1 else cv2.INTER_LINEAR); ph, pw = q.shape[:2]
            if min(ph, pw) < 12: continue
            x, y = int(rng.integers(0, W - pw)), int(rng.integers(0, H - ph)); box = (x / W, y / H, (x + pw) / W, (y + ph) / H)
            # never over another defect: its label would be wrong afterwards
            if any(abs(cx - (box[0] + box[2]) / 2) < (bw + box[2] - box[0]) / 2 and abs(cy - (box[1] + box[3]) / 2) < (bh + box[3] - box[1]) / 2 for cx, cy, bw, bh in taken): continue
            yy, xx = np.mgrid[-1:1:ph * 1j, -1:1:pw * 1j]
            rough = cv2.resize(rng.random((6, 6)).astype(np.float32), (pw, ph), interpolation=cv2.INTER_CUBIC)
            mask = np.clip((1.25 - np.hypot(xx, yy) - .9 * rough) * 3, 0, 1)[..., None] * rng.uniform(.75, 1)      # an uneven edge, not a square one
            part = host[y:y + ph, x:x + pw]
            part[:] = (part * (1 - mask) + np.clip(q * rng.uniform(.8, 1.2), 0, 255) * mask).astype(np.uint8)
            new.append(box); taken.append(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1]))
        if new: save("train", f"ox__pasted_{i:03d}", host, new, more)
    print("oxidation photographs:", count, " blended pictures:", len(list((out / "images/train").glob("ox__pasted_*"))))


def share(groups, classes, want=(.7, .1, .2), tries=3000):
    """Deals whole groups to train, val and test so that every defect comes close to the wanted shares."""
    keys = sorted(groups)
    n = np.zeros((len(keys), classes))
    for i, k in enumerate(keys):
        for p in groups[k]:
            if not CHANGED.search(p[1]):
                for r in p[3]: n[i, r[0]] += 1
    total, rng, best = np.maximum(n.sum(0), 1), np.random.default_rng(0), (np.inf, None)
    for _ in range(tries):
        s = rng.choice(3, len(keys), p=want)
        got = np.array([n[s == v].sum(0) for v in range(3)]) / total
        bad = float((np.abs(got - np.array(want)[:, None]) ** 2 / np.array(want)[:, None]).sum())
        if bad < best[0]: best = (bad, s)
    return {k: ("train", "val", "test")[v] for k, v in zip(keys, best[1])}


def add_feedback(feedback, out):
    """Adds pictures the operator has decided on. Each card serial stays in one split."""
    names = list(yaml.safe_load((out / "data.yaml").read_text())["names"].values())
    n = 0
    for f in sorted(Path(feedback).glob("*.json")):
        r = json.loads(f.read_text())
        s = "val" if sum(r["serial"].encode()) % 5 == 0 else "train"
        rows = [f"{names.index(b['label'])} " + " ".join(f"{v:.5f}" for v in b["xywh"]) + "\n" for b in r["boxes"] if b["label"] in names]
        if len(rows) != len(r["boxes"]): continue          # a label this model does not know
        shutil.copy(f.with_suffix(".png"), out / "images" / s / f"fb_{f.stem}.png")
        (out / "labels" / s / f"fb_{f.stem}.txt").write_text("".join(rows)); n += 1
    return n


if __name__ == "__main__":
    kind = sys.argv[1]
    data = Path(load_config()["data_dir"])
    {"bare": bare, "assembly": assembly}[kind](data / "raw" / kind, data / "sets" / kind)
    print("operator pictures added:", add_feedback(data / "feedback" / kind, data / "sets" / kind))
