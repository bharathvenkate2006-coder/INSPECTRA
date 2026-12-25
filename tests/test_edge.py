import shutil
import time
import numpy as np
import pytest
from simulator import sim_config
from inspectra.config import ROOT
from inspectra.design import Design
from inspectra.compare import overlap
from inspectra.device import detect, device_of, settings
from simulator.machine import SimHardware
from inspectra.pipeline import Inspector
from simulator.world import SimWorld


@pytest.mark.parametrize("model,compatible,want", [("Raspberry Pi 4 Model B Rev 1.4", "raspberrypi,4-model-b brcm,bcm2711", "pi"),
                                                   ("NVIDIA Jetson Orin Nano Developer Kit", "nvidia,p3768 nvidia,tegra234", "jetson"), (None, None, "jetson")])
def test_the_computer_is_recognised(tmp_path, model, compatible, want):
    if model:
        (tmp_path / "model").write_text(model + "\0"); (tmp_path / "compatible").write_text(compatible)
    assert detect(tmp_path) == want


def test_jetson_lights_use_its_own_library(monkeypatch):
    import sys, types
    log = []
    class PWM:
        def __init__(self, pin, hz): self.pin = pin
        def start(self, v): log.append((self.pin, v))
        def ChangeDutyCycle(self, v): log.append((self.pin, v))
    gpio = types.SimpleNamespace(BCM=1, OUT=0, LOW=0, setmode=lambda m: None, setup=lambda *a, **k: None, PWM=PWM)
    pkg = types.ModuleType("Jetson"); pkg.GPIO = gpio
    monkeypatch.setitem(sys.modules, "Jetson", pkg); monkeypatch.setitem(sys.modules, "Jetson.GPIO", gpio)
    from inspectra.hardware import _Lights
    _Lights(sim_config()["lights"], "jetson").set(.6, 0)
    assert log[-2:] == [(12, 60), (13, 0)]


def test_device_setting():
    assert device_of(sim_config(device="pi")) == "pi" and settings(sim_config(device="pi"))["threads"] <= 3
    with pytest.raises(ValueError): device_of(sim_config(device="toaster"))


class SlowAI:
    """Counts the grids it sees; stands in for YOLO."""
    def __init__(self, fail=False): self.seen, self.fail, self.engine = 0, fail, type("E", (), {"name": "test"})
    def __call__(self, img, conf):
        assert img.dtype == np.uint8
        time.sleep(.02); self.seen += 1
        if self.fail: raise RuntimeError("AI broke")
        return []


def test_every_grid_reaches_the_ai(rig):
    i = rig(seed=31); ai = SlowAI(); i._yolo["assembled"] = ai
    verdict, _, info, _ = i.inspect(rig.card)
    assert verdict == "PASS" and ai.seen == len([t for t in info["tiles"] if t["state"] == "ok"]) and info["ai_s"] > 0


def test_a_broken_ai_never_gives_a_pass(rig):
    i = rig(seed=32); i._yolo["assembled"] = SlowAI(fail=True)
    with pytest.raises(RuntimeError, match="AI broke"): i.inspect(rig.card)


def test_pi_formats_agree():
    """NCNN and 8-bit ONNX must find what the full model finds."""
    import cv2
    from inspectra.detector import Detector, engines
    found = sorted((ROOT / "models/bare/pi/candidates").glob("*/model.onnx"))
    pics = sorted((ROOT / "data/sets/bare/images/test").glob("*.jpg"))[::97]
    if not found or not pics: pytest.skip("no Pi model or test pictures here")
    d = found[-1].parent
    count = {e: sum(len(Detector(d, 2, e)(cv2.imread(str(p)))) for p in pics) for e in engines(d)}
    assert count["onnx"] > 0 and all(abs(n - count["onnx"]) <= max(2, .25 * count["onnx"]) for n in count.values()), count


def test_alarms_the_good_card_also_gives_are_ignored_but_new_ones_count(rig):
    i = rig(seed=33); i.inspect(rig.card); d = Design.load(i.refs, rig.card["id"])
    class AI(SlowAI):
        extra = False
        def __call__(self, img, conf):
            box = (10, 10, 90, 90)
            real = conf >= i.cfg["checks"]["yolo_conf"]                  # the good card is read with half the limit
            return [("dry_joint", .9, box)] + ([("short_circuit", .9, box)] if self.extra and real else [])
    ai = i._yolo["assembled"] = AI()
    verdict, found, info, _ = i.inspect(rig.card)
    assert verdict == "PASS" and not found and info["same_on_good_card"] > 0
    ai.extra = True                                                      # another kind of defect at the same place
    verdict, found, _, _ = i.inspect(rig.card)
    assert verdict != "PASS" and {f.kind for f in found} == {"short_circuit"}


def test_overlap():
    assert overlap((0, 0, 2, 2), (0, 0, 2, 2)) == 1 and overlap((0, 0, 2, 2), (3, 0, 4, 2)) == 0 and abs(overlap((0, 0, 2, 2), (1, 0, 3, 2)) - 1 / 3) < 1e-9
