"""Settings of the rate-class fit."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CladewiseOptions:
    """``[cladewise]``; each setting is described in ``defaults.toml``."""
    level_sizes: list
    level_seed: int
    floor_rate: float
    max_iter: int
    tol: float
    stop_gain_bits: float
    last_stop_gain_bits: float
    stop_window: int
    trust: float
    fd_eps: float
    mu: float
    min_curvature: float
    pi_iters: int
    neumann_terms: int
    warm_adjoint: bool
    warm_neumann_terms: int
    check_max_rate: float
    check_min_slope: float

    def validate(self) -> None:
        if not isinstance(self.level_sizes, list) or not all(
                isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in self.level_sizes):
            raise ValueError(f"[cladewise] level_sizes must be a list of positive whole numbers, got "
                             f"{self.level_sizes!r}")
        if self.level_sizes != sorted(set(self.level_sizes)):
            raise ValueError(f"[cladewise] level_sizes must increase, got {self.level_sizes!r}")
        if isinstance(self.level_seed, bool) or not isinstance(self.level_seed, int) or self.level_seed < 0:
            raise ValueError(f"[cladewise] level_seed must be a whole number >= 0, got {self.level_seed!r}")
        for name in ("max_iter", "stop_window", "pi_iters", "neumann_terms", "warm_neumann_terms"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"[cladewise] {name} must be a positive whole number, got {value!r}")
        for name in ("floor_rate", "tol", "stop_gain_bits", "last_stop_gain_bits", "trust", "fd_eps", "mu", "min_curvature",
                     "check_max_rate", "check_min_slope"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
                raise ValueError(f"[cladewise] {name} must be a positive number, got {value!r}")
        if not isinstance(self.warm_adjoint, bool):
            raise ValueError(f"[cladewise] warm_adjoint must be true or false, got {self.warm_adjoint!r}")
