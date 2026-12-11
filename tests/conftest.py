from pathlib import Path

import pytest
import torch


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "ml2: writes artifacts that the Iris path policy only admits under /ml2 (GPU box volume)"
    )


def pytest_sessionstart(session):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)


def pytest_runtest_setup(item):
    # The /ml2 output policy is product behaviour; these tests need a --basetemp on that volume.
    if item.get_closest_marker("ml2") is None:
        return
    basetemp = item.config.option.basetemp
    root = Path("/ml2")
    if not basetemp or (Path(basetemp).resolve() != root and root not in Path(basetemp).resolve().parents):
        pytest.skip("needs --basetemp under /ml2, the GPU box volume the Iris path policy requires")
