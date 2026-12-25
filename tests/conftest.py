import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from simulator import sim_config
from inspectra.config import load_card
from simulator.machine import SimHardware
from inspectra.pipeline import Inspector
from simulator.world import SimWorld


@pytest.fixture(scope="session")
def rig(tmp_path_factory):
    """A machine that has been taught the demo card. The YOLO and anomaly AI are off here."""
    data = tmp_path_factory.mktemp("data")
    cfg = sim_config(data_dir=str(data), models__dir=str(data / "none"))
    card = load_card("demo")

    def machine(faults=(), **k):
        return Inspector(cfg, SimHardware(cfg, SimWorld(cfg, faults, **k)))
    machine().teach(card)
    machine().heat_teach(card)
    machine.cfg, machine.card = cfg, card
    return machine
