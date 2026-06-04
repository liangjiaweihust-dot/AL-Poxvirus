#!/usr/bin/env python3
"""
Compound Active Learning (UA-OST) — one command per step.

Files are always explicit:
  --pool          unlabeled candidates
  --train         labeled compounds (iterate / merge)
  --out-to-assay  N (or K) compounds to send to the lab
  --out-pool      pool minus selected (next round input)

Models: ChemBERTa (HuggingFace) + GNEprop (conda subprocess) + RF (RDKit/sklearn).
        Default --mode triple; use --mode chemberta for ChemBERTa-only.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import torch

from compound_al.active_learning import ActiveLearningController
from compound_al.cold_start import ColdStart
from compound_al.triple_cold_start import run_triple_cold_start
from compound_al.config import Config
from compound_al.merge import merge_validated_iteration
from compound_al.paths import repo_root
from compound_al.pool_io import subtract_from_pool, write_assay_csv
from compound_al.state import ALState
from compound_al.utils import load_json, save_json


def _device(gpu: int) -> torch.device:
    if torch.cuda.is_available() and gpu >= 0:
        torch.cuda.set_device(gpu)
        return torch.device(f"cuda:{gpu}")
    return torch.device("cpu")


def _load_config(params_file: str | None) -> Config:
    path = params_file
    if not path:
        default_active = repo_root() / "config" / "active_config.json"
        if default_active.is_file():
            path = str(default_active)
            print(f"Using config: {path}")
    if path and os.path.isfile(path):
        raw = load_json(path)
        if "config" in raw and isinstance(raw["config"], dict):
            return Config.from_dict(raw["config"])
        return Config.from_dict(raw)
    return Config()


def _parse_stage_counts(text: str, total: int) -> tuple[int, int, int]:
    if text:
        parts = [int(x.strip()) for x in text.split(",")]
        if len(parts) != 3:
            raise ValueError("--stage-counts must be three integers, e.g. 30,30,30")
        return parts[0], parts[1], parts[2]
    a = max(1, int(round(total * 0.4)))
    b = max(1, int(round(total * 0.3)))
    c = max(0, total - a - b)
    return a, b, c


def _triple_enabled(config: Config, args: argparse.Namespace) -> bool:
    if getattr(args, "mode", "triple") == "chemberta":
        return False
    if getattr(args, "mode", "triple") == "triple":
        return True
    return config.triple.enabled


def _read_pool(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ("Catalog Number", "Smiles"):
        if col not in df.columns:
            raise ValueError(f"Pool CSV must contain: {col}")
    return df


def _read_train(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ("Catalog Number", "Smiles", "Inhibition Rate"):
        if col not in df.columns:
            raise ValueError(f"Train CSV must contain: {col}")
    return df


def _resolve_checkpoint(args: argparse.Namespace, state: ALState) -> str | None:
    if getattr(args, "checkpoint", None):
        if not os.path.isfile(args.checkpoint):
            raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
        return args.checkpoint
    if args.iteration > 1:
        prev = os.path.join(
            args.output_dir, f"iter_{args.iteration - 1}", f"model_iter_{args.iteration - 1}.pth"
        )
        if os.path.isfile(prev):
            return prev
    if state.last_checkpoint and os.path.isfile(state.last_checkpoint):
        return state.last_checkpoint
    return None


def cmd_cold_start(args: argparse.Namespace) -> int:
    device = _device(args.gpu)
    pool = _read_pool(args.pool)
    config = _load_config(args.params)

    stage_a, stage_b, stage_c = _parse_stage_counts(args.stage_counts, args.cold_start_size)
    total = stage_a + stage_b + stage_c
    if args.stage_counts and total != args.cold_start_size:
        raise ValueError(f"--stage-counts sum {total} != --cold-start-size {args.cold_start_size}")
    if total > len(pool):
        raise ValueError(f"N={total} exceeds pool size ({len(pool)})")
    if total < 1:
        raise ValueError("--cold-start-size must be >= 1")

    triple = _triple_enabled(config, args)
    print(f"Cold start ({'triple' if triple else 'ChemBERTa'}): select N={total} from pool ({len(pool)} compounds)")

    if triple:
        to_assay, remaining = run_triple_cold_start(
            pool,
            config=config,
            device=device,
            output_dir=args.output_dir,
            stage0a_n=stage_a,
            stage0b_n=stage_b,
            stage0c_n=stage_c,
        )
    else:
        cs = ColdStart(device=device)
        to_assay, remaining = cs.run(
            pool,
            output_dir=args.output_dir,
            stage0a_n=stage_a,
            stage0b_n=stage_b,
            stage0c_n=stage_c,
        )

    write_assay_csv(to_assay, args.out_to_assay)
    remaining[["Catalog Number", "Smiles"]].to_csv(
        args.out_pool, index=False, encoding="utf-8-sig"
    )

    next_params = {
        "iteration": 1,
        "train_data_file": "(fill after assay — use merge or save labeled CSV)",
        "pool_file": args.out_pool,
        "out_to_assay_hint": args.out_to_assay,
        "config": config.to_dict(),
        "cold_start_size": total,
        "mode": "triple" if triple else "chemberta",
        "note": "After assay: label out_to_assay with Inhibition Rate → that becomes --train for iterate",
    }
    params_out = args.params_out or str(Path(args.out_to_assay).with_suffix("")) + "_next_params.json"
    save_json(next_params, params_out)

    state = ALState(
        iteration=0,
        pool_file=args.out_pool,
        output_dir=args.output_dir,
    )
    state.save(args.state)

    print(f"\nCold start done.")
    print(f"  --out-to-assay  {args.out_to_assay}  ({len(to_assay)} compounds → lab)")
    print(f"  --out-pool      {args.out_pool}  ({len(remaining)} compounds → next iterate)")
    print(f"  Artifacts also in {args.output_dir}/phase_0_cold_start/")
    print(f"\nAfter lab: save labeled CSV as e.g. outputs/train_iter0.csv, then:")
    print(f"  python main.py iterate --train outputs/train_iter0.csv --pool {args.out_pool} \\")
    print(f"    --out-to-assay outputs/iter1_to_assay.csv --out-pool outputs/iter1_pool.csv \\")
    print(f"    --batch-size {args.batch_size} --iteration 1 -param {params_out}")
    return 0


def cmd_iterate(args: argparse.Namespace) -> int:
    device = _device(args.gpu)
    train_data = _read_train(args.train)
    pool = _read_pool(args.pool)

    config = _load_config(args.params)
    config.triple.enabled = _triple_enabled(config, args)
    config.training.device = device

    state = ALState.load(args.state)
    controller = ActiveLearningController(config, output_dir=args.output_dir)
    state.apply_to_controller(controller)

    checkpoint = _resolve_checkpoint(args, state)
    if checkpoint:
        print(f"Fine-tune from checkpoint: {checkpoint}")
    elif args.iteration > 1:
        print("Warning: no previous checkpoint found — training ChemBERTa from pretrained weights")

    print(
        f"Iteration {args.iteration} | train={len(train_data)} pool={len(pool)} "
        f"| select K={args.batch_size}"
    )

    result = controller.run_iteration(
        args.iteration - 1,
        train_data,
        pool,
        batch_size=args.batch_size,
        init_checkpoint=checkpoint,
    )

    selected = result["selected_samples"]
    write_assay_csv(selected, args.out_to_assay)
    new_pool = subtract_from_pool(pool, selected)
    new_pool.to_csv(args.out_pool, index=False, encoding="utf-8-sig")

    model_path = result.get("model_path", "")
    params_out = args.params_out or str(Path(args.out_to_assay).with_suffix("")) + "_next_params.json"
    if result.get("next_params"):
        np = result["next_params"]
        np["train_data_file"] = args.train
        np["pool_file"] = args.out_pool
        np["last_checkpoint"] = model_path
        save_json(np, params_out)

    state.after_iteration(
        iteration=args.iteration,
        batch_size=len(selected),
        train_df=train_data,
        pool_file=args.out_pool,
        train_file=args.train,
        checkpoint=model_path,
    )
    state.save(args.state)

    print(f"\nIteration {args.iteration} done.")
    print(f"  --out-to-assay  {args.out_to_assay}  ({len(selected)} → lab)")
    print(f"  --out-pool      {args.out_pool}  ({len(new_pool)} remaining)")
    print(f"  checkpoint      {model_path}")
    print(f"  next params     {params_out}")
    print(f"\nAfter lab:")
    print(f"  python main.py merge --train {args.train} --pool {args.out_pool} \\")
    print(f"    --validated LAB_RESULTS.csv --out-train outputs/train_next.csv \\")
    print(f"    --out-pool outputs/pool_next.csv")
    return 0


def cmd_merge(args: argparse.Namespace) -> int:
    train = _read_train(args.train)
    pool = _read_pool(args.pool)
    validated = _read_train(args.validated)
    new_train, new_pool = merge_validated_iteration(train, pool, validated)
    new_train.to_csv(args.out_train, index=False, encoding="utf-8-sig")
    new_pool.to_csv(args.out_pool, index=False, encoding="utf-8-sig")
    print(f"train {len(train)} → {len(new_train)} | pool {len(pool)} → {len(new_pool)}")
    print(f"  --out-train {args.out_train}")
    print(f"  --out-pool  {args.out_pool}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compound AL (UA-OST): explicit --pool / --train / --out-to-assay / --out-pool",
    )
    p.add_argument(
        "--mode",
        choices=("triple", "chemberta"),
        default="triple",
        help="triple=ChemBERTa+GNEprop+RF (default); chemberta=ChemBERTa-only",
    )
    sub = p.add_subparsers(dest="command", required=True)

    cs = sub.add_parser("cold-start", help="From pool: pick N for assay, write new pool")
    cs.add_argument("--pool", required=True, help="Input pool CSV (all unlabeled compounds)")
    cs.add_argument("--out-to-assay", required=True, help="Output: N compounds to assay")
    cs.add_argument("--out-pool", required=True, help="Output: pool minus N compounds")
    cs.add_argument("--cold-start-size", type=int, default=90, help="N to select (user-defined)")
    cs.add_argument("--stage-counts", default="", help="Optional 0A,0B,0C (sum must equal N)")
    cs.add_argument("--batch-size", type=int, default=75, help="Hint for first iterate --batch-size")
    cs.add_argument("--output-dir", default="outputs", help="Logs / phase_0 artifacts")
    cs.add_argument("-param", "--params", default=None)
    cs.add_argument("--params-out", default="")
    cs.add_argument("--state", default="outputs/al_state.json")
    cs.add_argument("--gpu", type=int, default=0)
    cs.set_defaults(func=cmd_cold_start)

    it = sub.add_parser("iterate", help="Train (from checkpoint) + select K from pool")
    it.add_argument("--train", required=True, help="Labeled training CSV")
    it.add_argument("--pool", required=True, help="Unlabeled pool CSV")
    it.add_argument("--out-to-assay", required=True, help="Output: K compounds to assay")
    it.add_argument("--out-pool", required=True, help="Output: pool minus K")
    it.add_argument("--batch-size", type=int, required=True, help="K to select")
    it.add_argument("--iteration", type=int, required=True)
    it.add_argument(
        "--checkpoint",
        default="",
        help="Previous model .pth (default: iter_{N-1}/model_iter_{N-1}.pth or state)",
    )
    it.add_argument("-param", "--params", default=None)
    it.add_argument("--params-out", default="")
    it.add_argument("--output-dir", default="outputs")
    it.add_argument("--state", default="outputs/al_state.json")
    it.add_argument("--gpu", type=int, default=0)
    it.set_defaults(func=cmd_iterate)

    mg = sub.add_parser("merge", help="Merge assayed results into train; remove from pool")
    mg.add_argument("--train", required=True)
    mg.add_argument("--pool", required=True)
    mg.add_argument("--validated", required=True, help="Assayed to-assay CSV with Inhibition Rate")
    mg.add_argument("--out-train", required=True)
    mg.add_argument("--out-pool", required=True)
    mg.set_defaults(func=cmd_merge)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
