"""Tri-modal feature builders: ChemBERTa + RF + GNEprop."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

from compound_al.dataset import SMILESDataset, custom_collate_fn
from compound_al.rf_runner import batch_smiles_to_rf_features


def l2norm_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def fuse_cb_rf_gnn(cb: np.ndarray, rf: np.ndarray, gnn: np.ndarray) -> np.ndarray:
    return np.hstack([l2norm_rows(cb), l2norm_rows(rf), l2norm_rows(gnn)])


class PretrainedChemBERTaEncoder:
    def __init__(self, model_name: str, device: torch.device, max_length: int = 256):
        self.device = device
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()
        self._hidden = int(self.model.config.hidden_size)

    def encode(self, smiles_list: List[str], batch_size: int = 32) -> np.ndarray:
        if not smiles_list:
            return np.zeros((0, self._hidden), dtype=np.float64)
        ds = SMILESDataset(smiles_list, [0] * len(smiles_list), self.tokenizer, self.max_length)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=custom_collate_fn)
        rows = []
        with torch.no_grad():
            for batch in loader:
                ids = batch["input_ids"].to(self.device)
                mask = batch["attention_mask"].to(self.device)
                out = self.model(input_ids=ids, attention_mask=mask)
                hidden = out.last_hidden_state
                emb = (hidden * mask.unsqueeze(-1).float()).sum(1) / mask.sum(1, keepdim=True).clamp(min=1e-9)
                rows.append(emb.cpu().numpy())
        return np.vstack(rows).astype(np.float64)


def build_triple_fusion_matrix(
    smiles_list: List[str],
    gnn_embeddings: np.ndarray,
    *,
    cb_encoder: PretrainedChemBERTaEncoder,
) -> np.ndarray:
    cb = cb_encoder.encode(smiles_list)
    rf = batch_smiles_to_rf_features(smiles_list)
    gnn = np.asarray(gnn_embeddings, dtype=np.float64)
    if gnn.shape[0] != len(smiles_list):
        raise ValueError(f"GNN rows {gnn.shape[0]} != smiles {len(smiles_list)}")
    return fuse_cb_rf_gnn(cb, rf, gnn)


def export_gneprop_pool_csv(pool_df: pd.DataFrame, path: str) -> None:
    out = pool_df[["Smiles"]].copy().rename(columns={"Smiles": "SMILES"})
    out["Activity"] = 0.0
    out.to_csv(path, index=False)
