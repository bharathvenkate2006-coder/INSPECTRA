"""Runs on the training computer: get pictures, train, send the new model back.

    python -m training.cloud_job bare [pi jetson]     trains once
    python -m training.cloud_job bare --watch                keeps looking, trains when enough new pictures came in

Needs cloud.enabled and the two S3 keys. The models wait in the cloud until each station's owner approves them.
"""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import time
from inspectra.cloud import client
from inspectra.config import load_config
from inspectra.registry import DEVICES, KINDS, Registry


def pull(s3, cfg, kind):
    c, data, n = cfg["cloud"], Path(cfg["data_dir"]), 0
    out = data / "feedback" / kind; out.mkdir(parents=True, exist_ok=True)
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=c["bucket"], Prefix=f"{c['prefix']}/feedback/{kind}/"):
        for o in page.get("Contents", []):
            f = out / Path(o["Key"]).name
            if not f.exists(): s3.download_file(c["bucket"], o["Key"], str(f)); n += 1
    from botocore.exceptions import ClientError
    for device in DEVICES:
        cur = Registry(cfg, kind, device).root / "current"
        cur.mkdir(parents=True, exist_ok=True)
        try:
            for name in ("info.json", "model.onnx"): s3.download_file(c["bucket"], f"{c['prefix']}/models/{kind}/{device}/current/{name}", str(cur / name))
        except ClientError as e:
            if e.response["Error"]["Code"] not in ("404", "NoSuchKey"): raise
    return n


def push(s3, cfg, kind, device):
    c, r = cfg["cloud"], Registry(cfg, kind, device)
    d = r.root / "candidates" / r.candidates()[0]["id"]
    # info.json goes last: a station that sees it finds the other files complete.
    for f in sorted(d.iterdir(), key=lambda f: f.name == "info.json"):
        if f.is_file(): s3.upload_file(str(f), c["bucket"], f"{c['prefix']}/models/{kind}/{device}/new/{f.name}")


def train_all(s3, cfg, kind, devices):
    subprocess.run([sys.executable, "-m", "training.prepare_data", kind], check=True)
    for d in devices:
        subprocess.run([sys.executable, "-m", "training.train", kind, d], check=True)
        push(s3, cfg, kind, d)


def look_once(s3, cfg, kind, devices, train=train_all):
    """Gets new pictures. Trains when enough have come in since the last training. Returns True if it trained."""
    pull(s3, cfg, kind)
    f = Path(cfg["data_dir"]) / "cloud_job.json"
    done = json.loads(f.read_text()) if f.exists() else {}
    have = len(list((Path(cfg["data_dir"]) / "feedback" / kind).glob("*.json")))
    new, need = have - done.get(kind, 0), cfg["cloud"]["auto"]["retrain_after"]
    print(f"{new} new checked pictures of {need} needed", flush=True)
    if new < need: return False
    train(s3, cfg, kind, devices)
    f.write_text(json.dumps({**done, kind: have}))          # only after success
    return True


def main():
    from botocore.exceptions import BotoCoreError, ClientError
    a = argparse.ArgumentParser()
    a.add_argument("kind", choices=KINDS); a.add_argument("devices", nargs="*", metavar="device", help="pi, jetson; default: both")
    a.add_argument("--watch", action="store_true")
    a = a.parse_args(); cfg = load_config(); devices = a.devices or DEVICES
    if set(devices) - set(DEVICES): raise SystemExit("Devices are: " + ", ".join(DEVICES))
    s3 = client(cfg)
    if not a.watch:
        print("new files:", pull(s3, cfg, a.kind))
        return train_all(s3, cfg, a.kind, devices)
    while True:                       # a failed training stops the program, so that it is noticed
        try: look_once(s3, cfg, a.kind, devices)
        except (BotoCoreError, ClientError) as e: print("The cloud storage did not answer, trying again later:", e, flush=True)
        time.sleep(60 * cfg["cloud"]["auto"]["check_min"])


if __name__ == "__main__":
    main()
