"""Loads the machine settings and the card profiles."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent


def _merge(base, new):
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict): _merge(base[k], v)
        else: base[k] = v


def load_config(extra=None, **overrides):
    """extra: a second settings file whose values replace the default ones."""
    cfg = yaml.safe_load((ROOT / "config/default.yaml").read_text())
    if extra: _merge(cfg, yaml.safe_load(Path(extra).read_text()))
    for dotted, value in overrides.items():
        node = cfg
        *parents, last = dotted.split("__")
        for p in parents:
            node = node[p]
        node[last] = value
    data = Path(cfg["data_dir"])
    cfg["data_dir"] = str(data if data.is_absolute() else ROOT / data)
    cfg["owner_file"] = str(ROOT / cfg["owner_file"])          # an absolute path stays as it is
    models = Path(cfg["models"]["dir"])
    cfg["models"]["dir"] = str(models if models.is_absolute() else ROOT / models)
    return cfg


CARD_DIRS = [ROOT / "config/cards"]


def add_cards(folder):
    if Path(folder) not in CARD_DIRS: CARD_DIRS.insert(0, Path(folder))


def list_cards():
    """Every profile, with the folder that its design files are relative to."""
    return [{**yaml.safe_load(p.read_text()), "folder": str(d)} for d in CARD_DIRS for p in sorted(d.glob("*.yaml"))]


def load_card(card_id):
    for card in list_cards():
        if card["id"] == card_id: return card
    raise KeyError(f"No card profile called {card_id!r}")


def missing_power_values(card):
    return [k for k, v in (card.get("power") or {"power": None}).items() if v is None]
