#!/bin/sh
# REAL machine. PYTHONPATH is cleared so that ROS packages do not interfere.
cd "$(dirname "$0")" && exec env -u PYTHONPATH .venv/bin/python -m inspectra
