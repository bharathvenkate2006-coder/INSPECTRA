import json
import time
from pathlib import Path
import cv2
import numpy as np
import pytest
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from inspectra import cloud
from simulator import sim_config
from inspectra.config import load_config

from inspectra.registry import Registry
from simulator.machine import SimHardware
from inspectra.server import make_app, save_feedback


@pytest.fixture(scope="module")
def web(tmp_path_factory):
    d = tmp_path_factory.mktemp("web")
    cfg = sim_config(data_dir=str(d), models__dir=str(d / "models"))
    with TestClient(make_app(cfg, SimHardware)) as c:
        c.cfg = cfg
        run(c, "teach", card="demo")
        yield c


def run(c, what, **job):
    assert c.post(f"/api/{what}", json=job).status_code == 200
    for _ in range(600):
        if not c.get("/api/state").json()["busy"]: break
        time.sleep(.05)
    return c.get("/api/scans").json()


def test_scan_review_and_report(web):
    s = run(web, "inspect", card="demo", serial="A1", faults=["scratch"])[0]
    assert s["verdict"] == "REVIEW" and s["final"] is None
    r = web.get(f"/api/scans/{s['id']}/report.pdf")
    assert r.content.startswith(b"%PDF")
    for i in range(len(s["findings"])):
        s = web.post(f"/api/scans/{s['id']}/decide", json={"finding": i, "decision": "ok"}).json()
    assert s["final"] == "PASS"
    assert web.get("/api/stats").json()["false_alarms"] >= 1


def test_heat_test(web):
    run(web, "heat/teach", card="demo")
    s = run(web, "heat/test", card="demo", faults=["overheating_part"])[0]
    assert s["verdict"] == "FAIL" and s["info"]["test"] == "thermal"


def test_other_websites_cannot_move_the_machine(web):
    assert web.post("/api/move", json={"x": 1}, headers={"origin": "https://evil.example"}).status_code == 403


def test_bad_requests(web):
    assert web.post("/api/inspect", json={"card": "../x"}).status_code == 404
    assert web.get("/api/scans/..%2f..%2fetc/image").status_code == 404
    assert web.post("/api/move", json={"x": 9999}).status_code == 409


def test_stop_then_reset(web):
    web.post("/api/stop")
    assert web.post("/api/move", json={"x": 1}).status_code == 409
    web.post("/api/reset")
    assert web.post("/api/move", json={"x": 1}).status_code == 200


def test_missing_machine_gives_a_clear_message(tmp_path):
    cfg = sim_config(mode="real", data_dir=str(tmp_path), machine__port="/dev/no-such-port")
    with TestClient(make_app(cfg), raise_server_exceptions=False) as c:
        r = c.post("/api/move", json={"x": 1})
        assert r.status_code == 503 and "Machine problem" in r.json()["detail"]


def test_the_real_program_does_not_need_the_simulator(tmp_path):
    """Copies only what the real machine needs and starts it there."""
    import shutil, subprocess, sys
    from inspectra.config import ROOT
    for d in ("inspectra", "config"): shutil.copytree(ROOT / d, tmp_path / d, ignore=shutil.ignore_patterns("__pycache__"))
    code = ("from fastapi.testclient import TestClient; from inspectra.server import make_app; import json\n"
            "with TestClient(make_app()) as c: print(json.dumps(c.get('/api/state').json()))")
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    state = json.loads(r.stdout)
    assert state["mode"] == "real" and state["faults"] == {} and "protected_card" in [c["id"] for c in state["cards"]] and "demo" not in [c["id"] for c in state["cards"]]


def info(m, base=None): return {"names": ["a"], "imgsz": 640, "test": {"map50": m}, "current_on_same_test": base and {"map50": base}, "trained_at": "x"}


def test_a_worse_model_cannot_replace_a_better_one(tmp_path):
    cfg = sim_config(models__dir=str(tmp_path)); r = Registry(cfg, "bare", "pi")
    f = tmp_path / "m.onnx"; f.write_bytes(b"1")
    first = r.add(f, info(.8)); r.approve(first, "Test")
    time.sleep(1.1); worse = r.add(f, info(.7, .8))
    with pytest.raises(ValueError): r.approve(worse, "Test")
    time.sleep(1.1); better = r.add(f, info(.9, .8))
    with pytest.raises(ValueError): r.approve(better, " ")
    r.approve(better, "Test"); assert r.current()["test"]["map50"] == .9
    r.roll_back(); assert r.current()["test"]["map50"] == .8


class FakeS3:
    def __init__(self): self.sent, self.files = [], {}
    def upload_file(self, path, bucket, key): self.sent.append(key); self.files[key] = open(path, "rb").read()
    def download_file(self, bucket, key, path):
        from botocore.exceptions import ClientError
        if key not in self.files: raise ClientError({"Error": {"Code": "404"}}, "GetObject")
        open(path, "wb").write(self.files[key])


CODE = "test-owner-code"


@pytest.fixture
def cloud_rig(tmp_path):
    """A training computer (a), a station (b), and the storage between them."""
    from inspectra import owner
    from training.cloud_job import push
    owner._wrong.update(count=0, until=0.0)
    a, b = (sim_config(models__dir=str(tmp_path / n / "models"), data_dir=str(tmp_path / n), owner_file=str(tmp_path / n / "owner.json")) for n in "ab")
    b["cloud"]["enabled"] = True; owner.set_code(b, CODE); s3 = FakeS3()

    def make(device, m, when="t1", **more):
        f = tmp_path / "m.onnx"; f.write_bytes(f"{device}{when}".encode()); x = tmp_path / "model.ncnn.bin"; x.write_bytes(b"ncnn")
        r = Registry(a, "bare", device)
        for old in r.candidates(): (r.root / "candidates" / old["id"]).rename(tmp_path / f"old-{device}-{old['trained_at']}")
        r.add(f, {**info(m), "kind": "bare", "device": device, "trained_at": when, **more}, [x] if device == "pi" else [])
        push(s3, a, "bare", device)
    return a, b, s3, make


def test_nothing_is_downloaded_until_the_owner_approves(cloud_rig):
    from inspectra.owner import NotOwner
    from inspectra.server import Station
    _, b, s3, make = cloud_rig; make("pi", .8); make("jetson", .8); b["device"] = "pi"
    st = Station(b, SimHardware); st.sync(s3)
    r = Registry(b, "bare", "pi")
    assert st.waiting["bare"]["trained_at"] == "t1" and "problem" not in st.cloud_note
    assert not r.root.exists()                                          # seen, but not downloaded
    for code in ("", "wrong-code"):
        with pytest.raises(NotOwner): cloud.download_approved(b, "bare", "pi", "Owner", code, "t1", s3)
    with pytest.raises(ValueError): cloud.download_approved(b, "bare", "pi", " ", CODE, "t1", s3)
    assert not r.root.exists()
    assert cloud.download_approved(b, "bare", "pi", "Owner", CODE, "t1", s3)["in_use"]
    assert (r.root / "current/model.onnx").read_bytes() == b"pit1" and (r.root / "current/model.ncnn.bin").exists()
    assert r.current()["approved_by"] == "Owner"
    st.sync(s3); assert st.waiting["bare"] is None                      # not offered twice


def test_changed_or_swapped_models_are_refused(cloud_rig):
    _, b, s3, make = cloud_rig; make("pi", .8)
    with pytest.raises(ValueError, match="different model"): cloud.download_approved(b, "bare", "pi", "Owner", CODE, "t0", s3)
    s3.files[next(k for k in s3.files if k.endswith("pi/new/model.onnx"))] = b"tampered"
    with pytest.raises(ValueError, match="does not match"): cloud.download_approved(b, "bare", "pi", "Owner", CODE, "t1", s3)
    assert Registry(b, "bare", "pi").current() is None and not Registry(b, "bare", "pi").candidates()


def test_a_worse_model_is_not_used_even_when_approved(cloud_rig):
    _, b, s3, make = cloud_rig; make("pi", .8); cloud.download_approved(b, "bare", "pi", "Owner", CODE, "t1", s3)
    time.sleep(1.1); make("pi", .7, "t2", compared_with="t1", current_on_same_test={"map50": .8})
    assert not cloud.download_approved(b, "bare", "pi", "Owner", CODE, "t2", s3)["in_use"]
    time.sleep(1.1); make("pi", .9, "t3", compared_with="t0", current_on_same_test={"map50": .1})
    assert not cloud.download_approved(b, "bare", "pi", "Owner", CODE, "t3", s3)["in_use"]
    assert Registry(b, "bare", "pi").current()["trained_at"] == "t1"


def test_wrong_codes_cause_a_pause(cloud_rig):
    from inspectra import owner
    b = cloud_rig[1]
    for _ in range(5):
        with pytest.raises(owner.NotOwner, match="Wrong"): owner.verify(b, "Owner", "guess")
    with pytest.raises(owner.NotOwner, match="Wait"): owner.verify(b, "Owner", CODE)
    owner._wrong.update(count=0, until=0.0); owner.verify(b, "Owner", CODE)
    text = open(b["owner_file"]).read(); assert CODE not in text and Path(b["owner_file"]).stat().st_mode & 0o77 == 0


def test_a_model_that_learned_from_a_protected_card_stays_here(cloud_rig):
    _, b, s3, make = cloud_rig; make("pi", .8, cards=["protected_card"]); cloud.download_approved(b, "bare", "pi", "Owner", CODE, "t1", s3)
    n = len(s3.sent); cloud.upload_feedback(b, "bare", s3); assert len(s3.sent) == n


def test_cloud_retrains_only_after_enough_new_pictures(cloud_rig, monkeypatch):
    from training import cloud_job
    a = cloud_rig[0]; a["cloud"]["auto"]["retrain_after"] = 3; runs = []; d = Path(a["data_dir"]) / "feedback/bare"; d.mkdir(parents=True)
    monkeypatch.setattr(cloud_job, "pull", lambda *k: 0)
    add = lambda n: [(d / f"{len(list(d.iterdir()))}.json").write_text("{}") for _ in range(n)]
    look = lambda train=lambda *k: runs.append(1): cloud_job.look_once(None, a, "bare", ["pi"], train)
    def fails(*k): raise RuntimeError("out of memory")
    add(2); assert not look()
    add(1)
    with pytest.raises(RuntimeError): look(fails)
    assert look() and not look() and len(runs) == 1                     # tried again after the failure, then not repeated
    add(3); assert look()


def test_dashboard_needs_the_owner_code(web, tmp_path):
    from inspectra import owner
    owner._wrong.update(count=0, until=0.0); web.cfg["owner_file"] = str(tmp_path / "o.json")
    f = tmp_path / "m.onnx"; f.write_bytes(b"x"); cid = Registry(web.cfg, "bare", "pi").add(f, info(.8))
    go = lambda code: web.post(f"/api/models/bare/pi/{cid}/approve", json={"person": "Owner", "code": code})
    assert go("x").status_code == 403 and "No owner code" in go("x").json()["detail"]
    owner.set_code(web.cfg, CODE)
    assert go("wrong").status_code == 403 and go(CODE).status_code == 200
    assert web.post(f"/api/models/bare/pi/{cid}/approve", json={"person": "Owner"}).status_code == 422
    assert web.post("/api/cloud/sync").status_code == 403 and web.post("/api/cloud/bare/fetch").status_code in (404, 405)


def test_cloud_holds_back_pictures_without_permission(tmp_path, monkeypatch):
    cfg = sim_config(data_dir=str(tmp_path)); d = tmp_path / "feedback/bare"; d.mkdir(parents=True)
    for n, c in (("a", "protected_card"), ("b", "open_card"), ("c", "unknown")):
        (d / f"{n}.json").write_text(json.dumps({"card": c})); (d / f"{n}.png").write_bytes(b"x")
    with pytest.raises(cloud.CloudBlocked): cloud.upload_feedback(cfg, "bare")
    with pytest.raises(cloud.CloudBlocked): cloud.upload_feedback(cfg, "bare", FakeS3())
    real = cloud.load_card
    monkeypatch.setattr(cloud, "load_card", lambda c: {"allow_cloud": True} if c == "open_card" else real(c))
    cfg["cloud"]["enabled"] = True; s3 = FakeS3()
    assert cloud.upload_feedback(cfg, "bare", s3) == {"sent": 1, "held_back": 2}
    assert all("/b." in k for k in s3.sent)


def test_feedback_waits_until_every_finding_is_decided(tmp_path):
    from inspectra.store import Store
    cfg = sim_config(data_dir=str(tmp_path)); st = Store(tmp_path); f = tmp_path / "scans/x"; f.mkdir()
    cv2.imwrite(str(f / "card.png"), np.zeros((200, 200, 3), np.uint8))
    s = {"id": "x", "card": "c", "serial": "1", "stage": "bare", "simulated": 0, "info": {}, "findings": [{"box": [1, 1, 3, 3], "kind": "short"}] * 2, "decisions": {0: {"decision": "defect", "label": "short"}}}
    save_feedback(cfg, st, s); assert not (tmp_path / "feedback").exists()
    s["decisions"][1] = {"decision": "ok", "label": ""}
    save_feedback(cfg, st, s)
    assert json.loads((tmp_path / "feedback/bare/x.json").read_text())["boxes"] == [{"label": "short", "xywh": [.2, .2, .2, .2]}]
