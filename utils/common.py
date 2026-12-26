"""Config loading, seeding, logging, CSV/JSON helpers."""
import copy, csv, json, logging, random
from pathlib import Path
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(override=None, sets=()) -> dict:
    """config.yaml, then optional override file(s), then 'a.b=value' strings."""
    cfg = yaml.safe_load((ROOT / "config/config.yaml").read_text())
    if isinstance(override, (str, Path)):
        override = [override]
    for f in override or []:                    # several files are merged left to right
        cfg = deep_merge(cfg, yaml.safe_load(Path(f).read_text()))
    for item in sets:
        key, value = item.split("=", 1)
        node, parts = cfg, key.split(".")
        for p in parts[:-1]:
            node = node[p]
        if parts[-1] not in node:
            raise KeyError(f"Unknown config key: {key}")
        node[parts[-1]] = yaml.safe_load(value)
    return cfg


def path_of(cfg: dict, key: str) -> Path:
    p = Path(cfg["paths"][key])
    p = p if p.is_absolute() else ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_csv(path, rows: list) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def get_logger(log_file) -> logging.Logger:
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger(str(log_file))
    if not log.handlers:
        log.setLevel(logging.INFO)
        for h in (logging.StreamHandler(), logging.FileHandler(log_file, encoding="utf-8")):
            h.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
            log.addHandler(h)
    return log
