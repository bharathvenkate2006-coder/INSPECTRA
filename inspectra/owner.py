"""The authority owner's code. Without it, no model can be downloaded, put into use or changed back.

    .venv/bin/python -m inspectra.owner      asks for a new code; only a scrambled form of it is stored
"""
import hashlib
import hmac
import json
import os
import threading
import time
from pathlib import Path

_lock, _wrong = threading.Lock(), {"count": 0, "until": 0.0}


class NotOwner(RuntimeError):
    pass


def _hash(code, salt): return hashlib.scrypt(code.encode(), salt=salt, n=2 ** 14, r=8, p=1).hex()


def is_set(cfg): return Path(cfg["owner_file"]).exists()


def set_code(cfg, code):
    if len(code) < 8: raise ValueError("Use at least 8 characters")
    f, salt = Path(cfg["owner_file"]), os.urandom(16)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.unlink(missing_ok=True)
    with os.fdopen(os.open(f, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
        json.dump({"salt": salt.hex(), "hash": _hash(code, salt)}, out)


def verify(cfg, person, code):
    """Raises NotOwner unless the code is right. Five wrong codes cause a one-minute pause."""
    if not person.strip(): raise ValueError("Enter the owner's name")
    if not is_set(cfg): raise NotOwner("No owner code is set. On this computer, run: .venv/bin/python -m inspectra.owner")
    with _lock:
        if time.monotonic() < _wrong["until"]: raise NotOwner("Too many wrong codes. Wait one minute")
        d = json.loads(Path(cfg["owner_file"]).read_text())
        if hmac.compare_digest(_hash(code, bytes.fromhex(d["salt"])), d["hash"]):
            _wrong["count"] = 0
            return
        _wrong["count"] += 1
        if _wrong["count"] >= 5: _wrong.update(count=0, until=time.monotonic() + 60)
        raise NotOwner("Wrong owner code. Nothing was changed")


if __name__ == "__main__":
    from getpass import getpass
    from .config import load_config
    cfg = load_config()
    if is_set(cfg):
        try: verify(cfg, "owner", getpass("Present owner code: "))
        except NotOwner as e: raise SystemExit(str(e))
    code = getpass("New owner code (8 or more characters): ")
    if code != getpass("Repeat it: "): raise SystemExit("The two codes differ. Nothing was changed")
    try: set_code(cfg, code)
    except ValueError as e: raise SystemExit(str(e))
    print("Owner code saved.")
