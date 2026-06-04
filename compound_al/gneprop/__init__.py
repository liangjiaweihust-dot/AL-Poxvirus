"""GNEprop subprocess helpers (run in separate conda env)."""

from compound_al.gneprop.runner import run_gneprop_phase0_pool_embed, run_gneprop_round

__all__ = ["run_gneprop_phase0_pool_embed", "run_gneprop_round"]
