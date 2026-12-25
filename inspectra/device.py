"""Finds out which computer this is and sets the matching limits.

There are two kinds: Raspberry Pi and Jetson. Any other computer (a PC running the simulator) works like a Jetson.
"""
import os
from pathlib import Path

# threads: for the AI. One core stays free on small computers, so the CNC is never kept waiting.
SETTINGS = {"pi": {"threads": 3, "cv_threads": 2}, "jetson": {"threads": 4, "cv_threads": 4}}


def detect(tree="/proc/device-tree"):
    try: text = (Path(tree) / "model").read_text(errors="ignore") + (Path(tree) / "compatible").read_text(errors="ignore")
    except OSError: return "jetson"
    return "pi" if "raspberry" in text.lower() else "jetson"


def device_of(cfg):
    name = cfg.get("device", "auto")
    if name == "auto": return detect()
    if name not in SETTINGS: raise ValueError(f"Unknown device {name!r}; use auto, pi or jetson")
    return name


def settings(cfg):
    s = dict(SETTINGS[device_of(cfg)])
    s["threads"] = max(1, min(s["threads"], (os.cpu_count() or 2) - 1))
    return s
