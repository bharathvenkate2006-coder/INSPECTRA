"""The local web server behind the dashboard.   python -m inspectra"""
import asyncio
import base64
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import Counter
from contextlib import asynccontextmanager
from importlib.util import find_spec
from pathlib import Path
import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from . import cloud, owner, report, thermal, trace
from .cnc import CncError
from .config import ROOT, list_cards, load_card, load_config, missing_power_values
from .design import Design
from .device import device_of
from .hardware import RealHardware
from .pipeline import Inspector, Stopped, usable_fov
from .registry import DEVICES, KINDS, Registry
from .store import Store


class Job(BaseModel):
    card: str
    serial: str = ""
    faults: list[str] = []


class Decision(BaseModel):
    finding: int
    decision: str
    label: str = ""


class Jog(BaseModel):
    x: float | None = None
    y: float | None = None
    z: float | None = None


class Approval(BaseModel):
    person: str
    code: str


class Download(Approval):
    trained_at: str


class Station:
    def __init__(self, cfg, hardware):
        self.cfg, self.hardware, self.store = cfg, hardware, Store(cfg["data_dir"])
        self.hw = None
        self.clients, self.loop = set(), None
        self.busy, self.lock = "", threading.Lock()
        self.last = {}                      # the running job, so a reopened page catches up
        self.inspector = None
        self.training = None
        self.waiting, self.cloud_note = {}, ""          # new models in the cloud, last cloud result
        self.cloud_lock, self.closing = threading.Lock(), threading.Event()

    def connect(self):
        if self.hw is None:
            self.hw = self.hardware(self.cfg)
            self.inspector = Inspector(self.cfg, self.hw, self.event)
        return self.inspector

    def event(self, kind, **d):
        if d.get("jpg"): d["jpg"] = base64.b64encode(d["jpg"]).decode()
        d["kind"] = kind
        if kind == "job": self.last = {"job": d, "tiles": {}}
        elif kind == "tile": self.last.setdefault("tiles", {})[d["index"]] = d
        elif kind != "heat": self.last[kind] = d
        if self.loop:
            for q in list(self.clients): self.loop.call_soon_threadsafe(q.put_nowait, d)

    def start(self, name, card, work):
        with self.lock:
            if self.busy: raise HTTPException(409, f"The machine is busy: {self.busy}")
            self.busy = name

        def run():
            self.event("job", name=name, card=card["id"], state="running")
            try:
                self.event("done", name=name, scan=work(self.connect()))
            except Stopped as e: self.event("failed", name=name, text=str(e), stopped=True)
            except Exception as e:
                import traceback; traceback.print_exc()
                self.event("failed", name=name, text=str(e) or type(e).__name__)
            finally: self.busy = ""
        threading.Thread(target=run, daemon=True).start()
        return {"started": name}

    def sync(self, s3=None):
        """Sends checked pictures and looks for new models. It never downloads a model."""
        with self.cloud_lock:
            try:
                s3, sent, held = s3 or cloud.client(self.cfg), 0, 0
                for kind in KINDS:
                    if self.cfg["cloud"]["auto"]["send"]:
                        r = cloud.upload_feedback(self.cfg, kind, s3); sent += r["sent"]; held += r["held_back"]
                    self.waiting[kind] = cloud.waiting_model(self.cfg, kind, device_of(self.cfg), s3)
                self.cloud_note = f"{time.strftime('%H:%M')}: {sent} pictures sent, {held} held back because the card has no permission"
            except Exception as e: self.cloud_note = f"{time.strftime('%H:%M')}: cloud problem: {e}"      # inspection must go on without it

    def sync_forever(self):
        wait = 5
        while not self.closing.wait(wait):
            wait = 60 * self.cfg["cloud"]["auto"]["check_min"]
            if self.busy: wait = 30
            else: self.sync()

    def place(self, card, faults, side="top"):
        """Simulator only: puts the chosen card on the bed. On the real machine the operator does that."""
        if self.hardware.simulated: self.connect().hw.place(card, faults, side=side)
        elif faults: raise ValueError("Simulated faults are only for the simulator")


def find_card(card_id):
    try: return load_card(card_id)
    except KeyError as e: raise HTTPException(404, str(e))


def make_app(cfg=None, hardware=RealHardware):
    cfg = cfg or load_config()
    st = Station(cfg, hardware)

    @asynccontextmanager
    async def life(app):
        st.loop = asyncio.get_running_loop()
        if cfg["cloud"]["enabled"]: threading.Thread(target=st.sync_forever, daemon=True).start()
        yield
        st.closing.set()
        st.loop = None
        if st.inspector: st.inspector.stop_flag.set()
        if st.hw: st.hw.close()

    app = FastAPI(title="INSPECTRA", lifespan=life)
    app.state.station = st

    @app.middleware("http")
    async def same_site(req: Request, call_next):
        """Another website open in the browser must not be able to move the machine."""
        origin = req.headers.get("origin")
        if req.method != "GET" and origin and origin.split("://")[-1] != req.headers.get("host"):
            return JSONResponse({"detail": "Request from another site refused"}, 403)
        return await call_next(req)

    @app.exception_handler(cloud.CloudBlocked)
    async def blocked(_, e): return JSONResponse({"detail": str(e)}, 403)

    @app.exception_handler(ValueError)
    async def bad(_, e): return JSONResponse({"detail": str(e)}, 400)

    @app.exception_handler(KeyError)
    async def missing(_, e): return JSONResponse({"detail": f"Not found: {e}"}, 404)

    @app.exception_handler(CncError)
    async def cnc(_, e): return JSONResponse({"detail": str(e)}, 409)

    @app.exception_handler(owner.NotOwner)
    async def not_owner(_, e): return JSONResponse({"detail": str(e)}, 403)

    async def machine_fault(_, e): return JSONResponse({"detail": f"Machine problem: {e}"}, 503)
    for kind in (RuntimeError, OSError, ImportError): app.add_exception_handler(kind, machine_fault)

    @app.get("/")
    def page(): return FileResponse(ROOT / "inspectra/static/index.html", headers={"Cache-Control": "no-cache"})

    def traces(cid): return Path(cfg["data_dir"]) / "trace" / cid

    @app.get("/api/state")
    def state():
        refs, cards = Path(cfg["data_dir"]) / "designs", []
        def trace_state(c):
            if not c.get("two_sided"): return None
            f = traces(c["id"])
            return {"allowed": c["stage"] == "bare" and c.get("allow_copy") is True, "top": (f / "top.png").exists(), "done": (f / "result.json").exists()}
        for c in list_cards():
            d = refs / c["id"]
            cards.append({"id": c["id"], "name": c["name"], "stage": c["stage"], "taught": (d / "design.json").exists(), "heat_taught": (d / "heat.json").exists(),
                          "anomaly": (d / "anomaly.npz").exists(), "from_file": bool(c["stage"] == "bare" and (c.get("design") or {}).get("gerber") and c.get("size_mm")), "power_missing": missing_power_values(c), "trace": trace_state(c), "allow_cloud": bool(c.get("allow_cloud"))})
        return {"mode": "sim" if hardware.simulated else "real", "device": device_of(cfg), "busy": st.busy, "cards": cards, "axes": cfg["machine"]["axes"], "travel": cfg["machine"]["travel_mm"], "cloud": cfg["cloud"]["enabled"],
                "position": st.hw.cnc.pos if st.hw else None, "stopped": st.hw.cnc.stopped if st.hw else False, "fov": usable_fov(cfg),
                "faults": hardware.faults, "ppm": cfg["scan"]["px_per_mm"]}

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        origin = sock.headers.get("origin")
        if origin and origin.split("://")[-1] != sock.headers.get("host"): await sock.close(1008); return
        await sock.accept()
        q = asyncio.Queue(); st.clients.add(q)
        if st.busy:
            for k in ("job", "board", "grid"):
                if k in st.last: await sock.send_json(st.last[k])
            for t in list(st.last.get("tiles", {}).values()): await sock.send_json(t)
        try:
            while True:
                get, gone = asyncio.create_task(q.get()), asyncio.create_task(sock.receive_text())
                ready, waiting = await asyncio.wait({get, gone}, return_when=asyncio.FIRST_COMPLETED)
                for w in waiting: w.cancel()
                if gone in ready: gone.result()
                if get in ready: await sock.send_json(get.result())
        except (WebSocketDisconnect, RuntimeError): pass
        finally: st.clients.discard(q)

    # ---------- jobs ----------
    @app.post("/api/teach")
    def teach(j: Job, extra: bool = False):
        card = find_card(j.card)
        def work(i): st.place(card, []); i.teach(card, extra)
        return st.start("Teaching a good card", card, work)

    @app.post("/api/inspect")
    def inspect(j: Job):
        card = find_card(j.card)
        def work(i):
            st.place(card, j.faults)
            v, f, info, img = i.inspect(card)
            info["test"] = "visual"
            return st.store.save(card, j.serial.strip()[:60], v, f, info, {"card": img}, i.hw.simulated)["id"]
        return st.start("Inspecting", card, work)

    def heat_event(seconds, frame, amps):
        ok, jpg = cv2.imencode(".jpg", thermal.heat_picture(frame))
        st.event("heat", t=seconds, amps=round(amps, 3), peak=round(float(frame.max()), 1), jpg=jpg.tobytes())

    @app.post("/api/heat/teach")
    def heat_teach(j: Job):
        card = find_card(j.card)
        def work(i): st.place(card, []); i.heat_teach(card, heat_event)
        return st.start("Recording the good heat pattern", card, work)

    @app.post("/api/heat/test")
    def heat_test(j: Job):
        card = find_card(j.card)
        def work(i):
            st.place(card, j.faults)
            v, f, run, good = i.heat_test(card, heat_event)
            curves = {r: {"card": [round(x, 1) for x in c], "good": [round(x, 1) for x in good["parts"][r]["rise"]]} for r, c in run.rises.items() if r in good["parts"]}
            info = {"test": "thermal", "checks": ["thermal"], "times": run.times, "curves": curves, "currents": [round(a, 3) for a in run.currents], "good_current": good["current"],
                    "peak_c": round(run.peak_c, 1), "aborted": run.aborted, "too_small": run.small}
            return st.store.save(card, j.serial.strip()[:60], v, f, info, {"card": thermal.heat_picture(run.last_frame)}, i.hw.simulated)["id"]
        return st.start("Power-up heat test", card, work)

    # ---------- copper map ----------
    @app.post("/api/trace/{side}")
    def scan_side(side: str, j: Job):
        card = find_card(j.card)
        if side not in (*trace.SIDES, "top-only"): raise HTTPException(404, "The sides are top and bottom")
        if card.get("allow_copy") is not True: raise HTTPException(403, "Locked: the card's owner has not allowed a copper map")
        if side == "top-only": return st.start("Copper map: one side only", card, lambda i: i.trace_map(card) and None)
        def work(i): st.place(card, [], side); i.trace_side(card, side)
        return st.start(f"Copper map: scanning the {side}", card, work)

    @app.get("/api/trace/{cid}")
    def trace_result(cid: str):
        f = traces(find_card(cid)["id"]) / "result.json"
        if not f.exists(): raise HTTPException(404, "There is no copper map of this board yet")
        return json.loads(f.read_text())

    @app.get("/api/trace/{cid}/connections.csv")
    def trace_csv(cid: str):
        cid = find_card(cid)["id"]; trace_result(cid)
        return FileResponse(traces(cid) / "connections.csv", filename=f"{cid}-connections.csv", headers={"Cache-Control": "no-cache"})

    @app.get("/api/trace/{cid}/{side}.png")
    def trace_picture(cid: str, side: str, net: int = 0):
        cid = find_card(cid)["id"]; result = trace_result(cid)
        if side != "both" and side not in result["sides"]: raise HTTPException(404, "This side was not scanned")
        f, head = traces(cid), {"Cache-Control": "no-cache"}
        if not net: return FileResponse(f / f"map_{side}.png", headers=head)
        with np.load(f / "nets.npz") as z: numbers = {s: z[s] for s in result["sides"]}
        img = trace.show_net(numbers[side], net) if side != "both" else trace.one_diagram(result, numbers, numbers["top"].shape[1] / result["width"], net)
        return Response(cv2.imencode(".png", img)[1].tobytes(), media_type="image/png", headers=head)

    # ---------- machine ----------
    @app.post("/api/stop")
    def stop():
        """Always allowed, also while busy."""
        if st.inspector:
            st.inspector.stop_flag.set(); st.hw.cnc.stop()
            try: st.hw.power(False)
            except Exception as e: return {"stopped": True, "warning": f"Check the power supply by hand: {e}"}
        return {"stopped": True}

    def idle():
        if st.busy: raise HTTPException(409, f"The machine is busy: {st.busy}")
        return st.connect()

    @app.post("/api/reset")
    def reset():
        i = idle(); i.hw.cnc.reset(); i.stop_flag.clear(); return {"position": i.hw.cnc.pos}

    @app.post("/api/move")
    def move(j: Jog):
        i = idle(); i.hw.cnc.move(j.x, j.y, j.z); return {"position": i.hw.cnc.pos}

    @app.get("/api/camera/{which}")
    def camera(which: str):
        i = idle()
        if which not in ("overview", "closeup"): raise HTTPException(404)
        img = i.hw.overview() if which == "overview" else i.hw.closeup()
        from .filters import sharpness
        return Response(cv2.imencode(".jpg", img)[1].tobytes(), media_type="image/jpeg", headers={"X-Sharpness": f"{sharpness(img):.0f}", "Cache-Control": "no-store"})

    # ---------- results ----------
    @app.get("/api/scans")
    def scans(limit: int = 200): return st.store.list(max(1, min(limit, 1000)))

    @app.get("/api/scans/{sid}")
    def scan(sid: str): return st.store.get(sid)

    @app.get("/api/scans/{sid}/image")
    def image(sid: str):
        f = st.store.folder(sid) / "card.png"
        if not f.exists(): raise HTTPException(404)
        return FileResponse(f)

    @app.get("/api/designs/{cid}/image")
    def good(cid: str):
        f = Path(cfg["data_dir"]) / "designs" / find_card(cid)["id"] / "good.png"
        if not f.exists(): raise HTTPException(404)
        return FileResponse(f, headers={"Cache-Control": "no-cache"})

    @app.get("/api/designs/{cid}")
    def design(cid: str):
        d = Design.load(Path(cfg["data_dir"]) / "designs", find_card(cid)["id"])
        if d is None: raise HTTPException(404, "This card is not taught yet")
        return {"width": d.width, "height": d.height, "parts": [vars(p) for p in d.parts]}

    @app.post("/api/scans/{sid}/decide")
    def decide(sid: str, d: Decision):
        s = st.store.decide(sid, d.finding, d.decision, d.label)
        save_feedback(cfg, st.store, s)
        return s

    @app.get("/api/scans/{sid}/report.pdf")
    def pdf(sid: str):
        s = st.store.get(sid)
        try: name = load_card(s["card"])["name"]
        except KeyError: name = s["card"]
        return Response(report.build(s, name, cv2.imread(str(st.store.folder(sid) / "card.png")), cfg["scan"]["px_per_mm"]), media_type="application/pdf",
                        headers={"Content-Disposition": f'inline; filename="inspectra-{sid}.pdf"'})

    @app.get("/api/stats")
    def stats():
        rows, days, kinds = st.store.list(1000), {}, Counter()
        for r in rows:
            d = days.setdefault(r["time"][:10], {"PASS": 0, "FAIL": 0, "REVIEW": 0}); d[r["final"] or "REVIEW"] += 1
            for i, f in enumerate(r["findings"]):
                dec = r["decisions"].get(i, {})
                if dec.get("decision") == "defect" or (f["certain"] and dec.get("decision") != "ok"): kinds[dec.get("label") or f["kind"]] += 1
        total = Counter(r["final"] or "REVIEW" for r in rows)
        alarms = [r["decisions"][i]["decision"] for r in rows for i in r["decisions"]]
        return {"total": dict(total), "days": dict(sorted(days.items())[-30:]), "kinds": kinds.most_common(12), "decided": len(alarms), "false_alarms": alarms.count("ok")}

    # ---------- models ----------
    @app.get("/api/models")
    def models():
        rows = []
        for kind in KINDS:
            for device in DEVICES:
                r = Registry(cfg, kind, device)
                rows.append({"kind": kind, "device": device, "current": r.current(), "candidates": [{**c, "check": r.check(c["id"])} for c in r.candidates()]})
        feedback = {k: len(list((Path(cfg["data_dir"]) / "feedback" / k).glob("*.json"))) for k in KINDS}
        return {"rows": rows, "feedback": feedback, "device": device_of(cfg), "can_train": find_spec("ultralytics") is not None,
                "training": st.training is not None and st.training.poll() is None, "cloud": cfg["cloud"]["enabled"],
                "waiting": st.waiting, "cloud_note": st.cloud_note, "owner_set": owner.is_set(cfg)}

    @app.post("/api/models/{kind}/{device}/train")
    def train(kind: str, device: str):
        Registry(cfg, kind, device)                          # refuses unknown names
        if find_spec("ultralytics") is None: raise HTTPException(409, "Train on the training computer or in the cloud; this computer only inspects")
        if st.training and st.training.poll() is None: raise HTTPException(409, "Training is already running")
        with open(Path(cfg["data_dir"]) / f"train-{kind}-{device}.log", "w") as f:
            st.training = subprocess.Popen([sys.executable, "-c", "import subprocess,sys\nk,d=sys.argv[1:]\nfor m in (['training.prepare_data',k],['training.train',k,d]): subprocess.run([sys.executable,'-m',*m],check=True)", kind, device],
                                           cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        return {"started": True}

    @app.post("/api/models/{kind}/{device}/rollback")
    def rollback(kind: str, device: str, a: Approval):
        owner.verify(cfg, a.person, a.code)
        Registry(cfg, kind, device).roll_back()
        if st.inspector: st.inspector.reload_models()
        return {"ok": True}

    @app.post("/api/models/{kind}/{device}/{cid}/approve")
    def approve(kind: str, device: str, cid: str, a: Approval):
        owner.verify(cfg, a.person, a.code)
        why = Registry(cfg, kind, device).approve(cid, a.person)
        if st.inspector: st.inspector.reload_models()
        return {"approved": why}

    @app.post("/api/cloud/sync")
    def sync():
        if not cfg["cloud"]["enabled"]: raise cloud.CloudBlocked("Cloud is switched off in config/default.yaml")
        st.sync()
        return {"note": st.cloud_note}

    @app.post("/api/cloud/{kind}/download")
    def download(kind: str, a: Download):
        with st.cloud_lock:
            r = cloud.download_approved(cfg, kind, device_of(cfg), a.person, a.code, a.trained_at)
            st.waiting.pop(kind, None)
        if st.inspector: st.inspector.reload_models()
        return r

    return app


def save_feedback(cfg, store, s):
    """When every finding is decided, the card's picture becomes training data."""
    if s["simulated"] or s["info"].get("test") == "thermal" or len(s["decisions"]) < len(s["findings"]): return
    out = Path(cfg["data_dir"]) / "feedback" / ("bare" if s["stage"] == "bare" else "assembly")
    out.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(store.folder(s["id"]) / "card.png"))
    h, w = img.shape[:2]; ppm = cfg["scan"]["px_per_mm"]
    boxes = []
    for i, f in enumerate(s["findings"]):
        if s["decisions"][i]["decision"] != "defect": continue
        x0, y0, x1, y1 = (v * ppm for v in f["box"])
        boxes.append({"label": s["decisions"][i]["label"] or f["kind"], "xywh": [(x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h]})
    cv2.imwrite(str(out / f"{s['id']}.png"), img)
    (out / f"{s['id']}.json").write_text(json.dumps({"card": s["card"], "serial": s["serial"], "boxes": boxes}))
