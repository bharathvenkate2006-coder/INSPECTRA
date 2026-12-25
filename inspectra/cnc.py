"""Moves the machine through GRBL on the Arduino."""
import re
import time


class CncError(RuntimeError):
    pass


class Grbl:
    def __init__(self, link, cfg):
        """link needs write(bytes), readline() -> bytes and close()."""
        self.link, self.m = link, cfg["machine"]
        self.pos = [0.0, 0.0, 0.0]
        self.stopped = False

    @classmethod
    def open(cls, cfg):
        import serial
        s = serial.Serial(cfg["machine"]["port"], cfg["machine"]["baud"], timeout=2)
        time.sleep(2)                 # the Arduino restarts when the port opens
        s.reset_input_buffer()
        g = cls(s, cfg)
        g.command("G21")              # millimetres
        g.command("G90")              # absolute positions
        if g.m["homing"]:
            g.home()
        else:
            g.command("G92 X0 Y0")    # the operator parks the camera at the bed corner first
        return g

    def command(self, line, timeout=10):
        self.link.write((line + "\n").encode())
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            reply = self.link.readline().decode(errors="replace").strip()
            if reply == "ok":
                return
            if reply.startswith(("error", "ALARM")):
                raise CncError(f"GRBL refused {line!r}: {reply}")
        raise CncError(f"No answer from the CNC to {line!r}")

    def status(self):
        self.link.write(b"?")
        for _ in range(20):
            reply = self.link.readline().decode(errors="replace").strip()
            m = re.match(r"<(\w+)", reply)
            if m:
                return m.group(1)
        raise CncError("The CNC does not report its status")

    def home(self):
        self.command("$H", timeout=90)
        self.command("G92 X0 Y0" + (" Z0" if "Z" in self.m["axes"] else ""))
        self.pos = [0.0, 0.0, 0.0]

    def move(self, x=None, y=None, z=None, timeout=60):
        if self.stopped:
            raise CncError("The CNC was stopped; press Reset before moving again")
        words, target = [], list(self.pos)
        for i, (axis, v) in enumerate(zip("XYZ", (x, y, z))):
            if v is None:
                continue
            if axis not in self.m["axes"]:
                raise CncError(f"The {axis} axis is not fitted")
            if not -0.01 <= v <= self.m["travel_mm"][i] + 0.01:
                raise CncError(f"{axis}{v:.2f} is outside the machine travel")
            words.append(f"{axis}{v:.3f}")
            target[i] = float(v)
        if not words:
            return
        self.command(f"G1 {' '.join(words)} F{self.m['feed_mm_min']}")
        end = time.monotonic() + timeout
        while True:                    # 'ok' only means accepted; wait until it has arrived
            state = self.status()
            if state == "Idle":
                break
            if state == "Alarm":
                raise CncError("The CNC is in alarm")
            if self.stopped or time.monotonic() > end:
                raise CncError("The move was stopped" if self.stopped else "The move took too long")
            time.sleep(0.03)
        self.pos = target
        time.sleep(self.m["settle_s"])

    def stop(self):
        self.stopped = True
        self.link.write(b"!")          # feed hold: decelerates at once

    def reset(self):
        self.link.write(b"\x18")
        time.sleep(1)
        self.stopped = False
        self.command("$X")
        self.command("G21")
        self.command("G90")
        # A reset loses the zero point, so the camera must be at the bed corner here.
        if self.m["homing"]:
            self.home()
        else:
            self.command("G92 X0 Y0")
            self.pos = [0.0, 0.0, 0.0]

    def close(self):
        self.link.close()
