#!/bin/sh
# SIMULATOR: demonstration without hardware.
cd "$(dirname "$0")" && exec env -u PYTHONPATH .venv/bin/python -m simulator
