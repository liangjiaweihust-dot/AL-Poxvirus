"""Triple-model cold start: fused ChemBERTa + RF + GNEprop geometry."""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np
import pandas as pd

from compound_al.cold_start import ColdStart
from compound_al.config import Config
from compound_al.gneprop.runner import run_gneprop_phase0_pool_embed
from compound_al.paths import apply_gneprop_env
from compound_al.triple_embeddings import (
    PretrainedChemBERTaEncoder,
    build_triple_fusion_matrix,
    export_gneprop_pool_csv,
)


def run_triple_cold_start(
    pool: pd.DataFrame,
    *,
    config: Config,
    device,
    output_dir: str,
    stage0a_n: int,
    stage0b_n: int,
    stage0c_n: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Cold-start on tri-modal fused feature matrix (same geometry as parent repo)."""
    apply_gneprop_env(config.gneprop)
    gcfg = config.gneprop

    cache_dir = os.path.join(output_dir, "phase_0_cold_start", "triple_embed_cache")
    os.makedirs(cache_dir, exist_ok=True)
    pool_csv = os.path.join(cache_dir, "phase0_pool_smiles.csv")
    gnn_npy = os.path.join(cache_dir, "phase0_pool_gnn_embeddings.npy")
    gnn_log = os.path.join(cache_dir, "gneprop_embed_logs")

    export_gneprop_pool_csv(pool, pool_csv)
    print("Triple cold-start: GNEprop pretrained pool embeddings …")
    run_gneprop_phase0_pool_embed(
        pool_csv,
        gnn_npy,
        gnn_log,
        gcfg.gneprop_root,
        gcfg.conda_env,
        gpus=gcfg.gpus,
    )
    gnn = np.load(gnn_npy)

    cb_enc = PretrainedChemBERTaEncoder(
        config.model.chemberta_model_name, device, config.model.max_length
    )
    fusion = build_triple_fusion_matrix(pool["Smiles"].tolist(), gnn, cb_encoder=cb_enc)
    print(f"Triple cold-start fusion matrix: {fusion.shape} (ChemBERTa+RF+GNEprop L2)")

    cs = ColdStart(
        model_name=config.model.chemberta_model_name,
        device=device,
        max_length=config.model.max_length,
    )
    to_assay, remaining = cs.run(
        pool,
        output_dir=output_dir,
        stage0a_n=stage0a_n,
        stage0b_n=stage0b_n,
        stage0c_n=stage0c_n,
        feature_matrix=fusion,
        fusion_parts=["ChemBERTa_L2", "RF_L2", "GNN_L2_pretrained"],
    )
    return to_assay, remaining
