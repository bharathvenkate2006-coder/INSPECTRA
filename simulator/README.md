# Simulator

For demonstrations and tests without hardware: `./start-simulator.sh`

- `world.py` draws the invented card, its faults, both cameras and the heat.
- `machine.py` behaves like the CNC, lights, power supply and thermal camera.
- `cards/` holds the demo cards and their design files.
- `settings.yaml` holds the simulated machine's settings.

The real program in `inspectra/` never uses this folder. Only the tests do.
