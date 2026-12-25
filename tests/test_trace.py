import cv2
import numpy as np
import pytest
from inspectra.board import BoardPose
from inspectra.config import load_card
from inspectra.pipeline import Inspector
from inspectra.trace import TraceError, connect, read_side, to_csv
from simulator import sim_config
from simulator.machine import SimHardware
from simulator.two_sided import DEMO, PPM, Board, errors
from simulator.world import SimWorld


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
    pic = (board or Board(DEMO)).draw(side, "green", text=True, seed=seed, pour=side == "bottom")
    return Inspector(cfg, SimHardware(cfg, SimWorld(cfg, stage="bare", seed=seed, picture=pic, pose=pose)))


def test_both_sides_through_the_whole_machine(tmp_path):
    sim_config(); card = load_card("demo_two_sided")
    with pytest.raises(ValueError, match="top side first"): machine(tmp_path, "bottom", 1).trace_side(card, "bottom")
    assert machine(tmp_path, "top", 1).trace_side(card, "top") is None
    r = machine(tmp_path, "bottom", 2, pose=BoardPose(110, 70, -4.0, 80, 50)).trace_side(card, "bottom")
    f = tmp_path / "trace/demo_two_sided"
    with np.load(f / "nets.npz") as z: numbers = {s: z[s] for s in ("top", "bottom")}
    assert errors(Board(DEMO), r, numbers, ("bottom",)) == [] and r["fit_mm"] < .25
    assert (f / "connections.csv").read_text() == to_csv(r) and len(to_csv(r).splitlines()) == 1 + sum(len(n["points"]) for n in r["nets"])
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
        assert len([n for n in r["nets"] if len(n["points"]) > 1]) == len(Board(DEMO).nets)
        assert sum(n["area"] for n in r["nets"]) == 1                 # the ground area on the bottom
        assert c.get("/api/trace/demo_two_sided/both.png").status_code == c.get("/api/trace/demo_two_sided/both.png?net=1").status_code == 200
        assert c.get("/api/trace/demo_two_sided/top.png?net=1").headers["content-type"] == "image/png"
        assert c.get("/api/trace/demo_two_sided/connections.csv").text.startswith("net,point,side")
        assert c.post("/api/trace/top-only", json={"card": "protected_card"}).status_code == 403
        c.post("/api/trace/top-only", json={"card": "demo_two_sided"})
        for _ in range(200):
            time.sleep(.1)
            if not c.get("/api/state").json()["busy"]: break
        assert c.get("/api/trace/demo_two_sided").json()["sides"] == ["top"]
        assert c.get("/api/trace/demo_two_sided/bottom.png").status_code == 404 and c.get("/api/trace/demo_two_sided/both.png").status_code == 200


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


def test_one_diagram_shows_both_sides_and_a_chosen_net():
    from inspectra.trace import one_diagram
    b = Board(0); r, n = connect(b.draw("top"), b.draw("bottom"), PPM); img = one_diagram(r, n, PPM).astype(int)
    drill = np.zeros(img.shape[:2], np.uint8)
    for x, y, d in r["drill"]: cv2.circle(drill, (int(x * PPM), int(y * PPM)), int((d / 2 + .3) * PPM), 1, -1)
    top, bottom = ((n[s] > 0) & (n[o] == 0) & (drill == 0) for s, o in (("top", "bottom"), ("bottom", "top")))
    assert (img[top][:, 2] > img[top][:, 0] + 80).all() and (img[bottom][:, 0] > img[bottom][:, 2] + 80).all()
    alone = one_diagram(r, n, PPM, 1).astype(int); other = top & (n["top"] != 1)
    assert (np.ptp(alone[other], axis=1) < 15).all() and (alone[top & (n["top"] == 1)][:, 2] > 200).all()
