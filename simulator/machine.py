"""The simulated machine. It has the same functions as inspectra.hardware.RealHardware."""
import time
from inspectra.cnc import Grbl
from .two_sided import CircuitBoard
from .world import THERMAL_FAULTS, VISUAL_FAULTS, SimLink, SimWorld


class SimHardware:
    simulated = True
    faults = {**VISUAL_FAULTS, **THERMAL_FAULTS}

    def __init__(self, cfg, world=None):
        self.cfg = cfg
        self.world = world or SimWorld(cfg)
        self.cnc = Grbl(SimLink(), cfg)

    def place(self, card, faults=(), seed=None, side="top"):
        """Puts another simulated card on the bed."""
        seed, picture = int(time.time()) % 100000 if seed is None else seed, None
        if card.get("two_sided"): picture = CircuitBoard().draw(side, "green", text=True, seed=seed, pour=side == "bottom")
        self.world = SimWorld(self.cfg, faults, stage=card["stage"], seed=seed, picture=picture)

    def overview(self): return self.world.overview()
    def closeup(self): return self.world.closeup(self.cnc.pos)

    # power supply and thermal camera; time runs faster than real
    def power(self, on, voltage=None, limit=None):
        self.world.power_on = on
        if on: self.world.t = 0.0
    def current(self): return self.world.current()
    def thermal(self): return self.world.thermal_frame()
    def wait(self, s):
        if self.world.power_on: self.world.t += s
    def close(self): pass
