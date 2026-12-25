"""Saves scans, operator decisions and pictures."""
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import json
import sqlite3
import threading
import cv2


class Store:
    def __init__(self, data_dir):
        self.root = Path(data_dir)
        (self.root / "scans").mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "inspectra.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.lock, self.db:
            self.db.execute("""CREATE TABLE IF NOT EXISTS scans(id TEXT PRIMARY KEY, card TEXT, serial TEXT, stage TEXT,
                time TEXT, verdict TEXT, final TEXT, simulated INTEGER, findings TEXT, info TEXT)""")
            self.db.execute("""CREATE TABLE IF NOT EXISTS decisions(scan TEXT, finding INTEGER, decision TEXT, label TEXT,
                time TEXT, PRIMARY KEY(scan, finding))""")

    def folder(self, scan_id):
        if not scan_id.replace("-", "").isalnum(): raise KeyError(scan_id)
        return self.root / "scans" / scan_id

    def save(self, card, serial, verdict, findings, info, images, simulated):
        now = datetime.now()
        scan_id = now.strftime("%Y%m%d-%H%M%S-%f")
        d = self.folder(scan_id); d.mkdir(parents=True)
        for name, img in images.items():
            if img is not None: cv2.imwrite(str(d / f"{name}.png"), img)
        rows = [{**asdict(f), "box": [round(float(v), 2) for v in f.box], "score": round(float(f.score), 3)} for f in findings]
        with self.lock, self.db:
            self.db.execute("INSERT INTO scans VALUES(?,?,?,?,?,?,?,?,?,?)", (scan_id, card["id"], serial, card["stage"], now.isoformat(timespec="seconds"),
                            verdict, None if verdict == "REVIEW" else verdict, int(simulated), json.dumps(rows), json.dumps(info)))
        return self.get(scan_id)

    def _row(self, r):
        d = dict(r); d["findings"] = json.loads(d["findings"]); d["info"] = json.loads(d["info"])
        d["decisions"] = {x["finding"]: {"decision": x["decision"], "label": x["label"]} for x in
                          self.db.execute("SELECT * FROM decisions WHERE scan=?", (d["id"],))}
        return d

    def get(self, scan_id):
        with self.lock:
            r = self.db.execute("SELECT * FROM scans WHERE id=?", (scan_id,)).fetchone()
            if r is None: raise KeyError(scan_id)
            return self._row(r)

    def list(self, limit=200, card=None):
        with self.lock:
            q = "SELECT * FROM scans" + (" WHERE card=?" if card else "") + " ORDER BY id DESC LIMIT ?"
            return [self._row(r) for r in self.db.execute(q, ((card, limit) if card else (limit,)))]

    def decide(self, scan_id, finding, decision, label=""):
        """decision: defect or ok. The scan gets its final result when nothing is left to decide."""
        if decision not in ("defect", "ok"): raise ValueError("decision must be 'defect' or 'ok'")
        with self.lock:
            s = self.get(scan_id)
            if not 0 <= finding < len(s["findings"]): raise KeyError(finding)
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO decisions VALUES(?,?,?,?,?)", (scan_id, finding, decision, label, datetime.now().isoformat(timespec="seconds")))
            s = self.get(scan_id); dec = s["decisions"]
            state = [dec[i]["decision"] == "defect" if i in dec else (True if f["certain"] else None) for i, f in enumerate(s["findings"])]
            final = "FAIL" if any(x is True for x in state) else None if None in state else "PASS"
            with self.db: self.db.execute("UPDATE scans SET final=? WHERE id=?", (final, scan_id))
            return self.get(scan_id)
