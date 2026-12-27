import cv2
import numpy as np
import pytest
from inspectra import netlist
from inspectra.board import BoardPose
from inspectra.config import load_card
from inspectra.design import read_pick_and_place
from inspectra.pipeline import Inspector
from inspectra.trace import TraceError, connect, read_side, to_csv
from simulator import sim_config
from simulator.machine import SimHardware
from simulator.two_sided import CIRCUIT, CIRCUIT_PARTS, PPM, SIZE, Board, CircuitBoard, errors, write_parts
from simulator.world import SimWorld


WANT = {frozenset(n) for n in CIRCUIT}


def named(n): return {frozenset(f"{p['ref']}.{p['pin']}" for p in k["pins"]) for k in n["nets"] if len(k["pins"]) > 1}


@pytest.fixture(scope="module")
def circuit(tmp_path_factory):
    f = tmp_path_factory.mktemp("parts") / "parts.csv"; write_parts(f)
    b = CircuitBoard()
    return b, b.draw("top"), b.draw("bottom"), [(p, "top") for p in read_pick_and_place(f, SIZE[1])]


@pytest.mark.parametrize("style,light,pours,pitch,width", [("copper", 0, (), 1.6, .5), ("green", 0, (), 1.2, .25), ("green", .5, (), 1.6, .5),
                                                           ("green", .4, ("top", "bottom"), 1.6, .5), ("copper", .4, ("bottom",), 1.6, .5)])
def test_every_connection_is_right(style, light, pours, pitch, width):
    slope = (1 + light * (np.linspace(0, 1, 1600) - .65))[None, :, None]
    for seed in (0, 20, 25):
        b = Board(seed, pitch=pitch, width=width)
        sides = [np.clip(b.draw(s, style, seed=seed, pour=s in pours) * slope, 0, 255).astype(np.uint8) for s in ("top", "bottom")]
        r, n = connect(*sides, PPM)
        assert errors(b, r, n, pours) == []


def test_wrong_handling_is_refused():
    b = Board(0); top, bottom = b.draw("top"), b.draw("bottom")
    r, n = connect(top, cv2.rotate(bottom, cv2.ROTATE_180), PPM); assert errors(b, r, n) == []       # turned round is fine
    for other, words in ((top, "Turn the board over"), (cv2.rotate(top, cv2.ROTATE_180), "Turn the board over"), (Board(1).draw("bottom"), "same board"),
                         (np.full_like(top, 60), "No copper"), (bottom[:, :1500], "differ in size")):
        with pytest.raises(TraceError, match=words): connect(top, other, PPM)


def test_symmetric_holes_are_refused():
    img = np.full((1000, 1600, 3), (36, 72, 26), np.uint8)
    cv2.line(img, (300, 500), (1300, 500), (62, 140, 205), 10)
    for x, y in ((60, 60), (1540, 60), (60, 940), (1540, 940)): cv2.circle(img, (x, y), 28, (14, 14, 14), -1)
    with pytest.raises(TraceError, match="both ways round"): connect(img, cv2.flip(img, 1), PPM)


def test_doubtful_places_are_listed():
    b = Board(0); top = b.draw("top")
    cv2.line(top, (1100, 300), (1100, 420), (62, 140, 205), 8); cv2.line(top, (1111, 300), (1111, 420), (62, 140, 205), 8)
    r, _ = connect(top, b.draw("bottom"), PPM)
    assert any(d["text"] == "Two tracks almost touch" and abs(d["x"] - 55.3) < 1 for d in r["doubts"])
    x, y = b.nets[0]["vias"][0] if b.nets[0]["vias"] else next(n["vias"][0] for n in b.nets if n["vias"])
    top = b.draw("top"); cv2.circle(top, (int(x * PPM), int(y * PPM)), 7, (62, 140, 205), -1)        # solder fills the hole on top
    r, n = connect(top, b.draw("bottom"), PPM)
    assert errors(b, r, n) == [] and any("one side only" in d["text"] for d in r["doubts"])


def test_silver_pads_are_copper_only_when_the_profile_says_so():
    img = np.full((600, 800, 3), (36, 104, 28), np.uint8)
    cv2.line(img, (100, 300), (400, 300), (52, 138, 44), 10); cv2.rectangle(img, (400, 280), (440, 320), (200, 203, 205), -1)
    assert read_side(img, PPM, "silver")[0][300, 420] == 1


def machine(tmp, side, seed, board=None, pose=None):
    cfg = sim_config(data_dir=str(tmp), models__dir=str(tmp / "none"))
    pic = (board or CircuitBoard()).draw(side, "green", text=True, seed=seed, pour=side == "bottom")
    return Inspector(cfg, SimHardware(cfg, SimWorld(cfg, stage="bare", seed=seed, picture=pic, pose=pose)))


def test_both_sides_through_the_whole_machine(tmp_path):
    sim_config(); card = load_card("demo_two_sided")
    with pytest.raises(ValueError, match="top side first"): machine(tmp_path, "bottom", 1).trace_side(card, "bottom")
    assert machine(tmp_path, "top", 1).trace_side(card, "top") is None
    r = machine(tmp_path, "bottom", 2, pose=BoardPose(110, 70, -4.0, 80, 50)).trace_side(card, "bottom")
    f = tmp_path / "trace/demo_two_sided"
    with np.load(f / "nets.npz") as z: numbers = {s: z[s] for s in ("top", "bottom")}
    assert errors(CircuitBoard(), r, numbers, ("bottom",)) == [] and r["fit_mm"] < .25
    assert named(r["netlist"]) == WANT and r["netlist"]["doubts"] == []
    assert (f / "connections.csv").read_text() == netlist.to_csv(r["netlist"]) and not list(f.glob("map_*.png"))
    machine(tmp_path, "top", 3).trace_side(card, "top")
    assert not (f / "result.json").exists()                     # the old map is gone once a new board starts


def test_the_owner_must_allow_it(tmp_path):
    locked = {**load_card("protected_card"), "stage": "bare"}
    with pytest.raises(PermissionError, match="owner"): machine(tmp_path, "top", 1).trace_side(locked, "top")
    assert not (tmp_path / "trace").exists()


def test_dashboard_routes(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from inspectra.server import make_app
    import time
    cfg = sim_config(data_dir=str(tmp_path), models__dir=str(tmp_path / "none"))
    with TestClient(make_app(cfg, SimHardware)) as c:
        assert c.post("/api/trace/top", json={"card": "protected_card"}).status_code == 403
        assert c.get("/api/trace/demo_two_sided").status_code == 404
        for side in ("top", "bottom"):
            assert c.post("/api/trace/" + side, json={"card": "demo_two_sided"}).status_code == 200
            for _ in range(200):
                time.sleep(.1)
                if not c.get("/api/state").json()["busy"]: break
        r = c.get("/api/trace/demo_two_sided").json()
        assert named(r["netlist"]) == WANT
        assert sum(n["area"] for n in r["nets"]) == 1                 # the ground area on the bottom
        assert c.get("/api/trace/demo_two_sided/both.png").status_code == 404                  # the coloured map is gone
        assert c.get("/api/trace/demo_two_sided/connections.csv").text.startswith("net,part,pin,connected_to")
        assert c.post("/api/trace/top-only", json={"card": "protected_card"}).status_code == 403
        c.post("/api/trace/top-only", json={"card": "demo_two_sided"})
        for _ in range(200):
            time.sleep(.1)
            if not c.get("/api/state").json()["busy"]: break
        r = c.get("/api/trace/demo_two_sided").json()
        assert r["sides"] == ["top"] and any("Only the top side" in d["text"] for d in r["netlist"]["doubts"])


def test_lone_pads_on_the_bottom_get_their_own_net():
    b = Board(0); bottom = b.draw("bottom")
    free = next((x, y) for y in range(6, 44) for x in range(8, 72) if not (bottom[int((y - 2) * PPM):int((y + 2) * PPM), int((x - 2) * PPM):int((x + 2) * PPM), 2] > 60).any())
    cv2.circle(bottom, (free[0] * PPM, free[1] * PPM), 12, (62, 140, 205), -1)
    r, n = connect(b.draw("top"), bottom, PPM)
    x = 80 - free[0]                                              # seen from the top
    own = [k for k in r["nets"] if any(abs(p["x"] - x) < .3 and abs(p["y"] - free[1]) < .3 for p in k["points"])]
    assert len(own) == 1 and len(own[0]["points"]) == 1 and own[0]["points"][0]["side"] == "bottom"


def test_one_side_never_joins_wrongly_and_says_what_is_missing():
    for seed in (0, 1, 25):
        b = Board(seed); r, n = connect(b.draw("top", "green"), None, PPM)
        assert r["sides"] == ["top"] and list(n) == ["top"] and r["fit_mm"] is None
        owner = {}                                                # a net may fall apart, but two nets must never be joined
        for net, side, x, y in b.truth():
            if side == "bottom": continue
            v = n["top"][int(y * PPM) - 9:int(y * PPM) + 10, int(x * PPM) - 9:int(x * PPM) + 10]; v = v[v > 0]
            owner.setdefault(int(np.bincount(v).argmax()), set()).add(net)
        assert all(len(o) == 1 for o in owner.values()) and all(p["side"] == "top" for k in r["nets"] for p in k["points"])


# ---------- parts and pins ----------
def test_every_pin_is_connected_as_in_the_circuit(circuit):
    b, top, bottom, parts = circuit
    r, n = connect(top, bottom, PPM); k = netlist.build(r, n, parts, PPM)
    assert b.missing == [] and named(k) == WANT and k["doubts"] == [] and not k["turned"]
    pins = {f"{p['ref']}.{p['pin']}": (p["x"], p["y"]) for q in k["nets"] for p in q["pins"]}
    for ref, *_, at in CIRCUIT_PARTS:                          # the program's pin table against positions written by hand
        for pin, (x, y) in at.items(): assert np.hypot(pins[f"{ref}.{pin}"][0] - x, pins[f"{ref}.{pin}"][1] - y) < .3, (ref, pin)
    lines = netlist.to_csv(k).splitlines()
    assert len(lines) == 1 + len(pins) and any(l.startswith("N") and ",R1,2,R2.1 U1.3," in l for l in lines)


def test_a_board_scanned_upside_down_gives_the_same_list(circuit):
    _, top, bottom, parts = circuit
    r, n = connect(cv2.rotate(top, cv2.ROTATE_180), cv2.rotate(bottom, cv2.ROTATE_180), PPM); k = netlist.build(r, n, parts, PPM)
    assert k["turned"] and named(k) == WANT


def test_a_cut_track_and_a_short_change_the_list(circuit):
    _, top, bottom, parts = circuit
    bad = top.copy(); cv2.line(bad, (int(27.4 * PPM), int(23.095 * PPM)), (int(27.4 * PPM), int(24.365 * PPM)), (70, 165, 215), 6)       # U1.1 to U1.2
    r, n = connect(bad, bottom, PPM); nets = named(netlist.build(r, n, parts, PPM))
    assert any({"U1.1", "U1.2", "J1.3", "U2.3", "R2.2"} <= k for k in nets) and len(WANT - nets) == 2


def test_doubts_are_said_aloud(circuit):
    _, top, bottom, parts = circuit
    r, n = connect(top, bottom, PPM)
    import copy
    wrong = [(copy.copy(p), s) for p, s in parts]
    for i, (p, _) in enumerate(wrong): p.x, p.y = 12 + 7 * i, 44 - 4 * (i % 3)
    assert "do not trust" in netlist.build(r, n, wrong, PPM)["doubts"][0]["text"]
    odd = [(copy.copy(p), s) for p, s in parts]; odd[0][0].package = "MYSTERY"
    k = netlist.build(r, n, odd, PPM); pins = [p for q in k["nets"] for p in q["pins"] if p["ref"] == "U1"]
    assert any("not known" in d["text"] and d["ref"] == "U1" for d in k["doubts"]) and all(p["pin"].startswith("?") and not p["sure"] for p in pins)
    bare, m = connect(np.where(np.indices(top.shape[:2])[1][..., None] < 17.5 * PPM, top, np.uint8([36, 104, 28])).astype(np.uint8), None, PPM)
    k = netlist.build(bare, m, parts, PPM)
    assert any("Only the top side" in d["text"] for d in k["doubts"]) and any("no copper" in d["text"] for d in k["doubts"])


@pytest.mark.parametrize("name,count", [("R_0805_2012Metric", 2), ("SOIC-8_3.9x4.9mm_P1.27mm", 8), ("TSSOP-16_4.4x5mm_P0.65mm", 16), ("SOT-23-5", 5), ("SOT-23", 3), ("DIP-14_W7.62mm", 14),
                                        ("PinHeader_1x06_P2.54mm_Vertical", 6), ("PinHeader_2x05_P2.54mm", None), ("QFN-32", None), ("", None)])
def test_package_names(name, count):
    layouts, _ = netlist.footprint(name)
    assert (layouts is None) == (count is None) and (count is None or all(len({p for p, *_ in f}) == count for f in layouts))
