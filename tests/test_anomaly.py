"""The anomaly AI in the full flow. Needs models/features.onnx."""
import pytest
from simulator import sim_config
from inspectra.config import ROOT, load_card
from simulator.machine import SimHardware
from inspectra.pipeline import Inspector
from simulator.world import SimWorld

pytestmark = pytest.mark.skipif(not (ROOT / "models/features.onnx").exists(), reason="feature network not exported")


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    cfg = sim_config(data_dir=str(tmp_path_factory.mktemp("a")), models__bare="none", models__assembly="none")
    card = load_card("demo")
    go = lambda f=(), s=0: Inspector(cfg, SimHardware(cfg, SimWorld(cfg, f, seed=s)))
    go().teach(card)
    return lambda f=(), s=0: go(f, s).inspect(card)


@pytest.mark.parametrize("seed", [21, 22])
def test_good_card_passes(scan, seed):
    verdict, found, info, _ = scan((), seed)
    assert "anomaly" in info["checks"] and verdict == "PASS", found


@pytest.mark.parametrize("fault", ["solder_bridge", "scratch", "open_track", "short"])
def test_anomaly_confirms_a_difference(scan, fault):
    verdict, found, *_ = scan((fault,), 23)
    assert verdict == "FAIL" and "anomaly" in found[0].support
