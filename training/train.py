"""Trains the model for one kind of computer, tests it on unseen boards, stores it as a candidate.

    python -m training.train bare pi          (or jetson; or: assembly pi)

The candidate is not used until somebody approves it on the dashboard's Models page.
"""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from inspectra.config import load_config
from inspectra.registry import DEVICES, KINDS, Registry

# Ultralytics must not install packages by itself: a second ONNX Runtime can break the first.
os.environ["YOLO_AUTOINSTALL"] = "false"


def score(model, data, size, split="test"):
    onnx = str(model.ckpt_path or model.model or "").endswith("onnx")     # tested on the processor
    r = model.val(data=str(data), split=split, imgsz=size, plots=False, verbose=False, workers=2, batch=1 if onnx else 8, **({"device": "cpu"} if onnx else {}))
    p, rec, m50, m = (round(float(v), 4) for v in r.box.mean_results())
    return {"precision": p, "recall": rec, "map50": m50, "map50_95": m,
            "per_class_ap50": {r.names[int(c)]: round(float(v), 4) for c, v in zip(r.box.ap_class_index, r.box.ap50)}}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("kind", choices=KINDS); a.add_argument("device", choices=DEVICES)
    a.add_argument("--epochs", type=int); a.add_argument("--fraction", type=float, default=1.0)
    a = a.parse_args()
    from ultralytics import YOLO
    import torch
    cfg = load_config(); t = cfg["training"][a.device]
    data = Path(cfg["data_dir"]) / "sets" / a.kind / "data.yaml"
    counts = {s: len(list((data.parent / "images" / s).iterdir())) for s in ("train", "val", "test")}
    epochs = a.epochs or (cfg["training"]["small_set_epochs"] if counts["train"] < 500 else t["epochs"])
    weights = Path(cfg["data_dir"]) / "weights"; weights.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights / t["base"]))
    # flipud/degrees: a board can lie any way round. Little colour change: colour matters here.
    model.train(data=str(data), epochs=epochs, imgsz=t["imgsz"], batch=t["batch"], fraction=a.fraction,
                device=0 if torch.cuda.is_available() else "cpu", project=str(Path(cfg["data_dir"]) / "runs"), name=f"{a.kind}-{a.device}", exist_ok=True,
                flipud=.5, degrees=5, hsv_h=.01, hsv_s=.3, workers=4, patience=25 if counts["train"] < 500 else 15, plots=False, seed=1)
    store(cfg, a.kind, a.device, str(model.trainer.best), model.trainer.epoch + 1, counts)


def _forget_path(onnx):
    """Ultralytics writes this computer's folder names into the model; a shared model should not carry them."""
    import onnx as ox
    m = ox.load(str(onnx))
    for p in m.metadata_props:
        if p.key == "description": p.value = p.value.split(" trained on ")[0]
    ox.save(m, str(onnx))


def store(cfg, kind, device, weights, epochs, counts):
    from ultralytics import YOLO
    size = cfg["training"][device]["imgsz"]
    data = Path(cfg["data_dir"]) / "sets" / kind / "data.yaml"
    best = YOLO(weights)
    onnx = Path(best.export(format="onnx", imgsz=size, opset=17, simplify=True, dynamic=False))
    _forget_path(onnx)
    # The exported file is tested, not the training file: that is what the machine runs, and what the current model is tested as.
    test = score(YOLO(str(onnx), task="detect"), data, size)
    extra, formats = [], {}
    if device == "pi":
        from .compress import make_int8, make_ncnn
        extra = [make_int8(onnx, data.parent, size), *make_ncnn(weights, size)]
        formats["int8"] = score(YOLO(str(extra[0]), task="detect"), data, size)
    reg = Registry(cfg, kind, device)
    old = reg.root / "current" / "model.onnx"
    same = score(YOLO(str(old), task="detect"), data, reg.current()["imgsz"]) if old.exists() else None
    cid = reg.add(onnx, {"kind": kind, "device": device, "base": cfg["training"][device]["base"], "names": [best.names[i] for i in range(len(best.names))], "imgsz": size,
                         "test": test, "other_formats": formats, "current_on_same_test": same, "compared_with": (reg.current() or {}).get("trained_at"),
                         "cards": sorted({json.loads(f.read_text())["card"] for f in (Path(cfg["data_dir"]) / "feedback" / kind).glob("*.json")}), "trained_at": datetime.now().isoformat(timespec="seconds"),
                         "epochs_run": epochs, "pictures": counts}, extra)
    print("candidate", device, cid, test, formats, "\n", reg.check(cid)[1])


if __name__ == "__main__":
    main()
