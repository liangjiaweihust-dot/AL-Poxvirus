"""Persistent active-learning state between manual iteration runs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class ALState:
    """Carries counters and paths across one-run-per-iteration workflows."""

    iteration: int = 0
    total_tested: int = 0
    total_hits: int = 0
    hit_rate_history: List[float] = field(default_factory=list)
    train_data_file: str = ""
    pool_file: str = ""
    output_dir: str = "outputs"
    last_checkpoint: str = ""

    @classmethod
    def load(cls, path: str | Path | None) -> "ALState":
        if not path:
            return cls()
        p = Path(path)
        if not p.is_file():
            return cls()
        raw = json.loads(p.read_text(encoding="utf-8"))
        return cls(
            iteration=int(raw.get("iteration", 0)),
            total_tested=int(raw.get("total_tested", 0)),
            total_hits=int(raw.get("total_hits", 0)),
            hit_rate_history=list(raw.get("hit_rate_history", [])),
            train_data_file=str(raw.get("train_data_file", "")),
            pool_file=str(raw.get("pool_file", "")),
            output_dir=str(raw.get("output_dir", "outputs")),
            last_checkpoint=str(raw.get("last_checkpoint", "")),
        )

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")

    def apply_to_controller(self, controller: Any) -> None:
        controller.total_tested = self.total_tested
        controller.total_hits = self.total_hits
        controller.hit_rate_history = list(self.hit_rate_history)

    def update_from_train(self, train_df: Any, *, hit_threshold: float = 100.0) -> None:
        if "Inhibition Rate" not in train_df.columns:
            return
        hits = int((train_df["Inhibition Rate"] > hit_threshold).sum())
        self.total_hits = hits
        self.total_tested = len(train_df)
        rate = hits / len(train_df) if len(train_df) else 0.0
        if not self.hit_rate_history or self.hit_rate_history[-1] != rate:
            self.hit_rate_history.append(float(rate))

    def after_iteration(
        self,
        *,
        iteration: int,
        batch_size: int,
        train_df: Any,
        pool_file: str,
        train_file: str,
        checkpoint: str = "",
    ) -> None:
        self.iteration = iteration
        self.pool_file = pool_file
        self.train_data_file = train_file
        self.last_checkpoint = checkpoint
        self.update_from_train(train_df)
        self.total_tested = max(self.total_tested, len(train_df) + batch_size)
