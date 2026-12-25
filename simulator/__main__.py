"""python -m simulator"""
from inspectra.__main__ import run
from . import sim_config
from .machine import SimHardware

run(sim_config(), SimHardware)
