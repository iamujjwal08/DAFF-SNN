import pytest
from tests import synth
from utils.common import load_config


@pytest.fixture(scope="session")
def cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    c = load_config(sets=["train.batch_size=4", "train.epochs=2", "split.val_subjects=1"])
    c["paths"] = {k: str(root / k) for k in c["paths"]}
    return c


@pytest.fixture(scope="session")
def store(cfg):
    from preprocessing.prepare_dataset import prepare
    from preprocessing.store import WindowStore
    from utils.common import path_of
    synth.make(path_of(cfg, "raw_dir"), cfg["data"]["channels"])
    prepare(cfg)
    return WindowStore(path_of(cfg, "processed_dir"))
