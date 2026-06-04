"""Tests for triple-model config and feature fusion."""

import numpy as np

from compound_al.config import Config
from compound_al.paths import CHEMBERTA_HF_ID, default_chemberta_model
from compound_al.triple_embeddings import fuse_cb_rf_gnn, l2norm_rows


def test_config_triple_defaults():
    cfg = Config.from_dict({})
    assert cfg.triple.enabled is True
    assert cfg.gneprop.supervised_pretrain_fold == 0


def test_default_chemberta_fallback():
    name = default_chemberta_model()
    assert name == CHEMBERTA_HF_ID or "ChemBERTa" in name


def test_fuse_triple_shapes():
    n, d = 5, 4
    cb = np.random.randn(n, d)
    rf = np.random.randn(n, 8)
    gn = np.random.randn(n, 384)
    out = fuse_cb_rf_gnn(cb, rf, gn)
    assert out.shape == (n, d + 8 + 384)
    norms = np.linalg.norm(l2norm_rows(cb), axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)
