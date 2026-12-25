"""python -m inspectra : starts the real machine's dashboard."""
import uvicorn
from .config import load_config
from .hardware import RealHardware
from .server import make_app


def run(cfg, hardware):
    host, port = cfg["server"]["host"], cfg["server"]["port"]
    print(f"INSPECTRA ({'SIMULATOR' if hardware.simulated else 'real machine'}): http://{host}:{port}", flush=True)
    uvicorn.run(make_app(cfg, hardware), host=host, port=port, log_level="warning")


if __name__ == "__main__":
    run(load_config(), RealHardware)
