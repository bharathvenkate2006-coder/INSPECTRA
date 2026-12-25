"""Turns the downloaded public pictures and the operator's decisions into YOLO training folders.

Pictures of one physical board never appear in more than one split. The public set's own
split mixes them, which makes a model look much better than it is.

    python -m training.prepare_data bare
    python -m training.prepare_data assembly
"""
from pathlib import Path
import json
import re
import shutil
import sys
import zipfile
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


def assembly(raw, out):
    start(out)
    names = None
    for zipname, s in (("train", "train"), ("valid", "val"), ("test", "test")):
        with zipfile.ZipFile(raw / f"{zipname}.zip") as z:
            members = {Path(n).name: n for n in z.namelist()}
            j = json.loads(z.read(next(n for n in z.namelist() if n.endswith(".json"))))
            used = {a["category_id"] for a in j["annotations"]}
            cats = [c for c in sorted(j["categories"], key=lambda c: c["id"]) if c["id"] in used or c.get("supercategory") != "none"]
            if names is None: names = [c["name"] for c in cats]
            idx = {c["id"]: names.index(c["name"]) for c in cats if c["name"] in names}
            boxes = {}
            for a in j["annotations"]: boxes.setdefault(a["image_id"], []).append(a)
            for im in j["images"]:
                n = Path(im["file_name"]).name
                (out / "images" / s / n).write_bytes(z.read(members[n]))
                rows = []
                for a in boxes.get(im["id"], []):
                    x, y, w, h = a["bbox"]
                    rows.append(f"{idx[a['category_id']]} {(x + w / 2) / im['width']:.5f} {(y + h / 2) / im['height']:.5f} {w / im['width']:.5f} {h / im['height']:.5f}\n")
                (out / "labels" / s / f"{Path(n).stem}.txt").write_text("".join(rows))
    finish(out, names)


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
