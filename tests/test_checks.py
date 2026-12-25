import pytest
from inspectra.board import BoardPose
from inspectra.compare import Finding
from simulator import sim_config
from inspectra.config import load_card
from inspectra.design import GerberError, read_pick_and_place, render_gerber
from simulator.machine import SimHardware
from inspectra.pipeline import Inspector
from simulator.world import PARTS, SimWorld, write_design_files
from inspectra.verdict import fuse


@pytest.mark.parametrize("seed,pose", [(1, None), (2, BoardPose(80, 70, -7.5, 100, 70)), (3, BoardPose(200, 140, 180, 100, 70))])
def test_good_card_passes(rig, seed, pose):
    verdict, found, info, _ = rig(seed=seed, pose=pose).inspect(rig.card)
    assert verdict == "PASS", found


@pytest.mark.parametrize("fault,kind", [("missing_part", "missing_part"), ("shifted_part", "shifted_part"), ("rotated_part", "rotated_part"), ("reversed_ic", "reversed_part")])
def test_part_faults_fail(rig, fault, kind):
    verdict, found, *_ = rig((fault,), seed=4).inspect(rig.card)
    ref = {"missing_part": "R3", "shifted_part": "R5", "rotated_part": "C3", "reversed_part": "U2"}[kind]
    assert verdict == "FAIL" and [(f.kind, f.ref) for f in found if f.certain] == [(kind, ref)]


@pytest.mark.parametrize("fault", ["solder_bridge", "scratch", "open_track", "short"])
def test_other_faults_never_pass(rig, fault):
    assert rig((fault,), seed=5).inspect(rig.card)[0] != "PASS"


@pytest.mark.parametrize("angle", [-7.5, 0, 7.5, 187])
def test_every_part_of_a_crooked_card_is_seen(rig, angle):
    import numpy as np
    p = BoardPose(0, 0, angle, 100, 70)
    p.x, p.y = np.array([150, 100]) - p.to_machine([[50, 35]])[0]
    _, found, info, _ = rig(seed=8, pose=p, bias=(.9, -.9)).inspect(rig.card)
    assert not [f for f in found if f.kind == "not_seen"], found


def test_too_crooked_card_is_refused(rig):
    with pytest.raises(RuntimeError, match="straight"):
        rig(pose=BoardPose(110, 50, 20, 100, 70)).inspect(rig.card)


def test_blurred_pictures_go_to_review(rig):
    verdict, found, *_ = rig(seed=6, blur=6).inspect(rig.card)
    assert verdict == "REVIEW" and any(f.kind == "blurred" for f in found)


@pytest.fixture(scope="module")
def bare(rig):
    card = load_card("demo_bare")

    def go(faults=(), **k):
        i = Inspector(rig.cfg, SimHardware(rig.cfg, SimWorld(rig.cfg, faults, stage="bare", **k)))
        i.teach(card)
        return i.inspect(card)
    return go


@pytest.mark.parametrize("fault,kind", [(None, None), ("open_track", "open_circuit"), ("short", "short")])
def test_bare_board_from_gerber_alone(bare, fault, kind):
    verdict, found, *_ = bare((fault,) if fault else (), seed=7)
    assert verdict == ("FAIL" if fault else "PASS"), found
    if fault: assert {f.kind for f in found} == {kind}


def test_pick_and_place_positions(tmp_path):
    _, csv = write_design_files(tmp_path)
    parts = {p.ref: p for p in read_pick_and_place(csv, 70)}
    for ref, _, x, y, *_ in PARTS:
        assert (parts[ref].x, parts[ref].y) == pytest.approx((x, y))


def test_unsupported_gerber_is_refused(tmp_path):
    f = tmp_path / "a.gbr"; f.write_text("%FSLAX46Y46*%\n%MOMM*%\n%AMX*1,1,1,0,0*%\nM02*\n")
    with pytest.raises(GerberError): render_gerber(f, 10, 10, 20)


def f(source, kind="x", score=.5, box=(10, 10, 12, 12), certain=False): return Finding(kind, source, box, score, "", certain=certain)


def test_result_rules(rig):
    c = rig.cfg
    assert fuse([], c)[0] == "PASS"
    assert fuse([f("difference")], c)[0] == "REVIEW"
    assert fuse([f("difference"), f("anomaly")], c)[0] == "FAIL"
    v, r = fuse([f("difference", "difference"), f("yolo", "short", .4)], c)
    assert v == "FAIL" and r[0].kind == "short"
    assert fuse([f("yolo", "short", .4)], c)[0] == "PASS"
    assert fuse([f("yolo", "short", .9)], c)[0] == "REVIEW"
    assert fuse([f("scan", "blurred")], c)[0] == "REVIEW"
