"""Everything that is only for demonstrations and tests. The real machine does not need this folder."""
from pathlib import Path
import yaml
from inspectra import config

HERE = Path(__file__).resolve().parent


def sim_config(**overrides):
    """Settings for the simulator, with its own cards and its own results folder."""
    config.add_cards(HERE / "cards")
    return config.load_config(extra=HERE / "settings.yaml", **overrides)
