"""Resolve bundled vendor paths relative to repo root."""

from __future__ import annotations

import os
from pathlib import Path

CHEMBERTA_HF_ID = "DeepChem/ChemBERTa-77M-MLM"
GNEPROP_RELEASE_ID = "20250801-182534"
CHEMBERTA_VENDOR_REL = "vendor/chemberta/DeepChem-ChemBERTa-77M-MLM"
GNEPROP_VENDOR_REL = f"vendor/gneprop/models/{GNEPROP_RELEASE_ID}"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_path(path: str) -> str:
    p = Path(path)
    if p.is_absolute():
        return str(p)
    return str((repo_root() / p).resolve())


def _has_chemberta_weights(path: Path) -> bool:
    if not (path / "config.json").is_file():
        return False
    return (path / "pytorch_model.bin").is_file() or (path / "model.safetensors").is_file()


def default_chemberta_model() -> str:
    """Local vendor snapshot if present, else HuggingFace model id."""
    vendor = repo_root() / CHEMBERTA_VENDOR_REL
    if _has_chemberta_weights(vendor):
        return str(vendor)
    return CHEMBERTA_HF_ID


def default_gneprop_release() -> str:
    vendor = repo_root() / GNEPROP_VENDOR_REL
    lab = Path(f"/data/soft/gneprop/models/{GNEPROP_RELEASE_ID}")
    if vendor.is_dir() and any(vendor.rglob("*.ckpt")):
        return str(vendor)
    if lab.is_dir():
        return str(lab)
    return str(vendor)


def apply_gneprop_env(gneprop_cfg) -> None:
    """Set GNEPROP_* env vars for subprocess runners when not already set."""
    release = resolve_path(gneprop_cfg.supervised_release_root)
    if not os.path.isdir(release):
        release = default_gneprop_release()
    if not os.environ.get("GNEPROP_SUPERVISED_RELEASE_ROOT", "").strip():
        os.environ["GNEPROP_SUPERVISED_RELEASE_ROOT"] = release
    if gneprop_cfg.supervised_pretrain_fold is not None:
        os.environ.setdefault(
            "GNEPROP_SUPERVISED_PRETRAIN_FOLD",
            str(int(gneprop_cfg.supervised_pretrain_fold)),
        )
