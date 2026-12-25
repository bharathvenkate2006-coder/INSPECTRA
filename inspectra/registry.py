"""Keeps every trained model. A new one is used only after a test and a person's approval."""
from datetime import datetime
from pathlib import Path
import hashlib
import json
import shutil


def sha256(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


KINDS = ("bare", "assembly")
DEVICES = ("pi", "jetson")


class Registry:
    def __init__(self, cfg, kind, device):
        if kind not in KINDS or device not in DEVICES: raise KeyError(f"{kind}/{device}")
        self.root = Path(cfg["models"]["dir"]) / cfg["models"][kind] / device
        self.gain = cfg["training"]["min_gain"]

    def _info(self, d):
        f = d / "info.json"
        return {**json.loads(f.read_text()), "id": d.name} if f.exists() else None

    def current(self): return self._info(self.root / "current")

    def candidates(self):
        return [i for d in sorted((self.root / "candidates").glob("*"), reverse=True) if (i := self._info(d))]

    def add(self, onnx, info, extra=()):
        """extra: other formats of the same model, copied next to model.onnx."""
        d = self.root / "candidates" / datetime.now().strftime("%Y%m%d-%H%M%S")
        d.mkdir(parents=True)
        shutil.copy(onnx, d / "model.onnx")
        for f in extra: shutil.copy(f, d / Path(f).name)
        info = {**info, "files": [Path(f).name for f in extra],
                "sha256": {f.name: sha256(f) for f in sorted(d.iterdir())}}
        (d / "info.json").write_text(json.dumps(info, indent=1))
        return d.name

    def check(self, cid):
        """Returns (allowed, reason). Scores count only when both used the same test pictures."""
        new, old = self._info(self.root / "candidates" / Path(cid).name), self.current()
        if new is None: raise KeyError(cid)
        if old is None: return True, "This is the first model"
        base = new.get("current_on_same_test")
        if new.get("compared_with", old.get("trained_at")) != old.get("trained_at"):
            return False, "It was compared with a different model than the one in use now"
        if base is None: return False, "The current model was not tested on the same pictures"
        if new["test"]["map50"] <= base["map50"] + self.gain:
            return False, f"Not better: {new['test']['map50']:.3f} against {base['map50']:.3f} for the current model"
        return True, f"Better: {new['test']['map50']:.3f} against {base['map50']:.3f}"

    def approve(self, cid, person):
        if not person.strip(): raise ValueError("Enter the name of the person approving the model")
        ok, why = self.check(cid)
        if not ok: raise ValueError(why)
        src, cur = self.root / "candidates" / Path(cid).name, self.root / "current"
        if cur.exists(): cur.rename(self.root / f"previous-{datetime.now():%Y%m%d-%H%M%S-%f}")
        shutil.copytree(src, cur)
        info = json.loads((cur / "info.json").read_text())
        info.update(approved_by=person.strip(), approved_at=datetime.now().isoformat(timespec="seconds"))
        (cur / "info.json").write_text(json.dumps(info, indent=1))
        return why

    def roll_back(self):
        old = sorted(self.root.glob("previous-*"))
        if not old: raise ValueError("There is no earlier model")
        cur = self.root / "current"
        cur.rename(self.root / f"rejected-{datetime.now():%Y%m%d-%H%M%S-%f}")
        old[-1].rename(cur)
