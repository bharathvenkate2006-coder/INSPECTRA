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


@pytest.mark.parametrize("fault,kind,want", [("hot_track", "hot_spot", "FAIL"), ("broken_supply", "cold_area", "FAIL"), ("no_supply", "no_supply", "FAIL"),
                                             ("loose_joint", "unsteady_current", "REVIEW"), ("wet_spot", "cool_spot", "REVIEW"), ("hot_connector", "overheating_part", "FAIL")])
def test_faults_that_are_not_one_single_part(rig, fault, kind, want):
    verdict, found, *_ = rig((fault,), seed=21).heat_test(rig.card)
    assert verdict == want and kind in [f.kind for f in found], found
    where = {"hot_track": (74, 8), "wet_spot": (66, 54)}.get(fault)
    if where:
        x0, y0, x1, y1 = next(f.box for f in found if f.kind == kind)
        assert x0 - 2 < where[0] < x1 + 2 and y0 - 2 < where[1] < y1 + 2


def test_hot_track_is_found_without_a_change_in_current(rig):
    i = rig(("hot_track",), seed=22); i.hw.current = lambda: .42
    verdict, found, *_ = i.heat_test(rig.card)
    assert verdict == "FAIL" and [f.kind for f in found] == ["hot_spot"]


def test_short_that_trips_the_limit_still_gets_a_place(rig):
    i = rig(("short_part",), seed=23); limit = rig.card["power"]["current_limit_a"]
    i.hw.current = lambda: limit
    verdict, found, run, _ = i.heat_test(rig.card)
    first = [f for f in found if f.kind == "first_heat"]
    assert run.aborted and len(run.times) == 1 and i.hw.world.power_on is False and verdict == "FAIL"       # it does not wait longer to see more
    assert len(first) == 1 and first[0].box[0] - 2 < 88 < first[0].box[2] + 2 and first[0].box[1] - 2 < 20 < first[0].box[3] + 2


def test_heat_pattern_of_an_older_version_still_works(rig):
    from inspectra import thermal
    _, _, run, good = rig(("overheating_part",), seed=24).heat_test(rig.card)
    old = {k: v for k, v in good.items() if k in ("times", "current", "parts")}
    d, run = rig(("overheating_part",), seed=24).heat_run(rig.card)
    assert "overheating_part" in [f.kind for f in thermal.compare(run, old, d.parts, rig.cfg)]


def test_moving_heat_sensor_is_driven_over_the_card_before_power_on(rig, monkeypatch):
    i = rig(seed=11)
    i.cfg = {**i.cfg, "thermal": {**i.cfg["thermal"], "sensor_at": [120, 80]}}
    log, move, power = [], i.hw.cnc.move, i.hw.power
    monkeypatch.setattr(i.hw.cnc, "move", lambda *a, **k: (log.append(a[:2]), move(*a, **k)))
    monkeypatch.setattr(i.hw, "power", lambda on, *a: (log.append(on), power(on, *a)))
    assert i.heat_test(rig.card)[0] == "PASS" and log[:2] == [(120, 80), True]


def test_head_is_parked_before_an_overview_picture(rig, monkeypatch):
    i, log = rig(seed=11), []
    i.cfg = {**i.cfg, "overview": {**i.cfg["overview"], "park_at": [0, 5]}}
    monkeypatch.setattr(i.hw.cnc, "move", lambda *a, **k: log.append(a[:2]))
    i.look()
    assert log == [(0, 5)]
