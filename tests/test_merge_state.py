"""Tests for pool subtraction (no GPU)."""

import pandas as pd

from compound_al.merge import merge_validated_iteration
from compound_al.pool_io import subtract_from_pool
from compound_al.state import ALState


def test_subtract_from_pool():
    pool = pd.DataFrame({
        "Catalog Number": ["A", "B", "C", "D"],
        "Smiles": ["CCO", "CC", "CCC", "CCCC"],
    })
    selected = pd.DataFrame({
        "Catalog Number": ["B", "D"],
        "Smiles": ["CC", "CCCC"],
    })
    out = subtract_from_pool(pool, selected)
    assert list(out["Catalog Number"]) == ["A", "C"]
    assert len(out) == 2


def test_merge_removes_from_pool():
    train = pd.DataFrame({
        "Catalog Number": ["A"],
        "Smiles": ["CCO"],
        "Inhibition Rate": [120.0],
    })
    pool = pd.DataFrame({"Catalog Number": ["B", "C"], "Smiles": ["CC", "CCC"]})
    validated = pd.DataFrame({
        "Catalog Number": ["B"],
        "Smiles": ["CC"],
        "Inhibition Rate": [150.0],
    })
    new_train, new_pool = merge_validated_iteration(train, pool, validated)
    assert len(new_train) == 2
    assert list(new_pool["Catalog Number"]) == ["C"]


def test_state_checkpoint_field(tmp_path):
    s = ALState(last_checkpoint="/path/model_iter_1.pth")
    p = tmp_path / "state.json"
    s.save(p)
    assert ALState.load(p).last_checkpoint == "/path/model_iter_1.pth"
