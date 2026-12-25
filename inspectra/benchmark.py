"""Run this ON the Raspberry Pi or Jetson. It times every engine and keeps the fastest one.

    .venv/bin/python -m inspectra.benchmark            (models in use)
    .venv/bin/python -m inspectra.benchmark --candidate   (newest model not approved yet)
"""
import json
import sys
import time
import numpy as np
from .anomaly import AnomalyModel
from .config import load_config
from .detector import Detector, engines
from .device import device_of, settings
from .registry import KINDS, Registry


def clock(f, runs=20):
    f(); f()                                      # first runs load and prepare
    t = []
    for _ in range(runs):
        a = time.perf_counter(); f(); t.append(time.perf_counter() - a)
    return float(np.median(t) * 1000)


def main():
    cfg = load_config(); device, s = device_of(cfg), settings(cfg)
    print(f"computer: {device}, AI threads: {s['threads']}")
    img = np.random.default_rng(0).integers(0, 255, (470, 640, 3)).astype(np.uint8)
    for kind in KINDS:
        r = Registry(cfg, kind, device)
        d = r.root / "current"
        if "--candidate" in sys.argv and r.candidates(): d = r.root / "candidates" / r.candidates()[0]["id"]
        if not (d / "model.onnx").exists(): print(f"{kind}: no model for this computer"); continue
        times = {}
        for name in engines(d):
            try:
                net = Detector(d, s["threads"], name)
                times[name] = clock(lambda: net(img))
                print(f"{kind}: {name} ({net.engine.name}) {times[name]:.0f} ms per grid")
            except Exception as e: print(f"{kind}: {name} does not work here: {e}")
        if times:
            best = min(times, key=times.get)
            (d / "engine.json").write_text(json.dumps({"engine": best, "ms": {k: round(v, 1) for k, v in times.items()}}))
            print(f"{kind}: will use {best}")
    f = r.root.parent.parent / "features.onnx"
    if f.exists():
        m = AnomalyModel(f, s["threads"])
        print(f"anomaly AI: {clock(lambda: m.features(img)):.0f} ms per grid")


if __name__ == "__main__":
    main()
