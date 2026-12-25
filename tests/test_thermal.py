import pytest
from simulator import sim_config
from inspectra.config import load_card
from inspectra.thermal import PowerNotAllowed


def test_good_card_passes(rig):
    verdict, found, *_ = rig(seed=11).heat_test(rig.card)
    assert verdict == "PASS", found


@pytest.mark.parametrize("fault,kind,x,y", [("overheating_part", "overheating_part", 14, 48), ("short_part", "overheating_part", 88, 20)])
def test_faulty_part_is_named_at_the_right_place(rig, fault, kind, x, y):
    verdict, found, *_ = rig((fault,), seed=12).heat_test(rig.card)
    firm = [f for f in found if f.certain]
    assert verdict == "FAIL" and [f.kind for f in firm] == [kind], found
    x0, y0, x1, y1 = firm[0].box
    assert x0 < x < x1 and y0 < y < y1


def test_part_smaller_than_the_camera_can_resolve_goes_to_review(rig):
    verdict, found, run, _ = rig(("dead_part",), seed=12).heat_test(rig.card)
    assert verdict == "REVIEW" and [f.kind for f in found] == ["cold_part"] and found[0].ref in run.small


def test_power_is_always_switched_off(rig):
    i = rig(("overheating_part",), seed=13)
    i.cfg = {**i.cfg, "thermal": {**i.cfg["thermal"], "abort_c": 45}}
    verdict, found, run, _ = i.heat_test(rig.card)
    assert run.aborted and verdict == "FAIL" and i.hw.world.power_on is False
    i = rig(seed=14)
    i.hw.thermal_ok = i.hw.thermal; calls = [0]
    def broken():
        calls[0] += 1
        if calls[0] > 9: raise RuntimeError("sensor lost")
        return i.hw.thermal_ok()
    i.hw.thermal = broken
    with pytest.raises(RuntimeError): i.heat_test(rig.card)
    assert i.hw.world.power_on is False


def test_unknown_card_cannot_be_powered(rig):
    unknown = {**load_card("protected_card"), "id": "demo"}
    i = rig(seed=15)
    with pytest.raises(PowerNotAllowed): i.heat_test(unknown)
    assert i.hw.world.power_on is False
