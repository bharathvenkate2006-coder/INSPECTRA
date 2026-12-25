"""Sends training pictures to, and gets models from, S3-compatible storage.

Off by default. Three separate things must allow an upload: cloud.enabled, the card's
own allow_cloud, and keys in the environment. No model is downloaded without the owner's code. Works with Amazon S3 or your own MinIO server.
"""
from pathlib import Path
import json
import os
import tempfile
from . import owner
from .config import load_card
from .registry import DEVICES, Registry, sha256

FORMATS = ("model_int8.onnx", "model.ncnn.param", "model.ncnn.bin")


class CloudBlocked(RuntimeError):
    pass


def client(cfg):
    if not cfg["cloud"]["enabled"]:
        raise CloudBlocked("Cloud is switched off in config/default.yaml")
    key, secret = os.environ.get("INSPECTRA_S3_KEY"), os.environ.get("INSPECTRA_S3_SECRET")
    if not key or not secret:
        raise CloudBlocked("Set INSPECTRA_S3_KEY and INSPECTRA_S3_SECRET first")
    url = cfg["cloud"]["endpoint_url"]
    if url and not url.startswith("https://") and "://localhost" not in url and "://127.0.0.1" not in url:
        raise CloudBlocked("The cloud address must start with https://")
    import boto3
    return boto3.client("s3", endpoint_url=url, aws_access_key_id=key, aws_secret_access_key=secret)


def upload_feedback(cfg, kind, s3=None):
    """Uploads operator-checked pictures, only for cards whose owner allows it."""
    s3, c, sent, held = s3 or client(cfg), cfg["cloud"], 0, 0
    if not c["enabled"]: raise CloudBlocked("Cloud is switched off in config/default.yaml")
    for f in sorted((Path(cfg["data_dir"]) / "feedback" / kind).glob("*.json")):
        mark = f.with_suffix(".sent")
        if mark.exists(): continue
        if not _allowed(json.loads(f.read_text())["card"]): held += 1; continue
        for p in (f.with_suffix(".png"), f):            # .json last: then the picture is complete
            s3.upload_file(str(p), c["bucket"], f"{c['prefix']}/feedback/{kind}/{p.name}")
        mark.touch(); sent += 1
    _send_current(cfg, kind, s3)
    return {"sent": sent, "held_back": held}


def _allowed(card_id):
    try: return load_card(card_id).get("allow_cloud") is True
    except KeyError: return False


def _send_current(cfg, kind, s3):
    """A new model must be tested against the one in use, so the cloud needs that one too."""
    c, note = cfg["cloud"], Path(cfg["data_dir"]) / "cloud_models.json"
    known = json.loads(note.read_text()) if note.exists() else {}
    for device in DEVICES:
        r = Registry(cfg, kind, device); cur, f = r.current(), r.root / "current" / "model.onnx"
        if not cur or known.get(f"{kind}/{device}") == cur.get("trained_at"): continue
        # A model that learned from a protected card is as protected as its pictures.
        if not all(_allowed(x) for x in cur.get("cards", [])): continue
        for n in (f, f.with_name("info.json")): s3.upload_file(str(n), c["bucket"], f"{c['prefix']}/models/{kind}/{device}/current/{n.name}")
        known[f"{kind}/{device}"] = cur.get("trained_at")
        note.write_text(json.dumps(known))


def _report(cfg, kind, device, s3):
    from botocore.exceptions import ClientError
    c = cfg["cloud"]
    with tempfile.TemporaryDirectory() as d:
        try: s3.download_file(c["bucket"], f"{c['prefix']}/models/{kind}/{device}/new/info.json", f"{d}/info.json")
        except ClientError as e:
            if e.response["Error"]["Code"] in ("404", "NoSuchKey"): return None
            raise
        return json.loads(Path(d, "info.json").read_text())


def waiting_model(cfg, kind, device, s3=None):
    """Reads only the test report of a new model. The model itself stays in the cloud."""
    info, r = _report(cfg, kind, device, s3 or client(cfg)), Registry(cfg, kind, device)
    have = {m.get("trained_at") for m in [*r.candidates(), r.current() or {}]}
    return None if info is None or info["trained_at"] in have else info


def download_approved(cfg, kind, device, person, code, trained_at, s3=None):
    """Downloads one model after the owner's approval, and puts it into use if it tested better."""
    owner.verify(cfg, person, code)
    s3, c = s3 or client(cfg), cfg["cloud"]
    info = _report(cfg, kind, device, s3)
    if info is None or info["trained_at"] != trained_at: raise ValueError("The cloud now has a different model. Look at its results and approve again")
    if info.get("kind") != kind or info.get("device") != device: raise ValueError("This model was made for another computer")
    with tempfile.TemporaryDirectory() as d:
        names = ["model.onnx"] + [n for n in info.get("files", []) if n in FORMATS]
        for n in names:
            s3.download_file(c["bucket"], f"{c['prefix']}/models/{kind}/{device}/new/{n}", f"{d}/{n}")
            if sha256(f"{d}/{n}") != info.get("sha256", {}).get(n): raise ValueError(f"{n} does not match its report. It was not installed")
        r = Registry(cfg, kind, device)
        cid = r.add(f"{d}/model.onnx", {**info, "download_approved_by": person.strip()}, [f"{d}/{n}" for n in names[1:]])
    ok, why = r.check(cid)
    if ok: r.approve(cid, person)
    return {"in_use": ok, "why": why}
