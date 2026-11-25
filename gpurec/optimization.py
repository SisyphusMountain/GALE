import dataclasses
import math

import torch

from gpurec.config.rates import RateBounds

_UNSET = object()  # distinguishes "kwarg not passed" from max_rate's legitimate None ("no cap")


def resolve_rate_bounds(
    bounds: RateBounds | None = None,
    *,
    min_rate=_UNSET,
    max_rate=_UNSET,
) -> RateBounds:
    """Resolve a ``RateBounds`` from an optional base ``bounds`` plus explicit ``min_rate``/
    ``max_rate`` kwarg overrides (the deprecation shim for the old individual kwargs): an override
    left at the ``_UNSET`` sentinel falls back to ``bounds`` (or ``RateBounds()`` if ``bounds`` is
    also ``None``); an explicitly-passed override (including ``max_rate=None``, meaning "no cap")
    replaces that field. Used by ``log2_rate_bounds``/``project_rate_gradient_``/
    ``clamp_log_rate_`` so existing callers passing e.g. ``min_rate=1e-6, max_rate=2.0`` explicitly
    keep working unchanged."""
    base = bounds if bounds is not None else RateBounds()
    overrides = {}
    if min_rate is not _UNSET:
        overrides["min_rate"] = min_rate
    if max_rate is not _UNSET:
        overrides["max_rate"] = max_rate
    return dataclasses.replace(base, **overrides) if overrides else base


def log2_rate_bounds(
    min_rate: float = _UNSET,
    max_rate: float | None = _UNSET,
    *,
    bounds: RateBounds | None = None,
) -> tuple[float, float | None]:
    resolved = resolve_rate_bounds(bounds, min_rate=min_rate, max_rate=max_rate)
    min_rate, max_rate = resolved.min_rate, resolved.max_rate
    if isinstance(min_rate, bool):
        raise TypeError("min_rate must be a positive finite float, not bool")
    min_rate = float(min_rate)
    if not math.isfinite(min_rate) or min_rate <= 0.0:
        raise ValueError("min_rate must be a positive finite float")
    if max_rate is None:
        return math.log2(min_rate), None
    if isinstance(max_rate, bool):
        raise TypeError("max_rate must be a positive finite float, not bool")
    max_rate = float(max_rate)
    if not math.isfinite(max_rate) or max_rate <= 0.0:
        raise ValueError("max_rate must be a positive finite float")
    if max_rate < min_rate:
        raise ValueError("max_rate must be greater than or equal to min_rate")
    return math.log2(min_rate), math.log2(max_rate)


@torch.no_grad()
def project_rate_gradient_(
    theta: torch.Tensor,
    grad: torch.Tensor | None = None,
    *,
    min_rate: float = _UNSET,
    max_rate: float | None = _UNSET,
    bounds: RateBounds | None = None,
) -> torch.Tensor:
    """Project a log2-rate gradient against active min/max rate constraints.

    ``theta`` is expected to store log2 rates. If ``grad`` is omitted,
    ``theta.grad`` is modified in place.
    """
    if grad is None:
        grad = theta.grad
    if grad is None:
        raise RuntimeError("missing gradient to project")

    lower_bound, upper_bound = log2_rate_bounds(min_rate, max_rate, bounds=bounds)
    theta_detached = theta.detach()
    grad[(theta_detached <= lower_bound) & (grad > 0)] = 0
    if upper_bound is not None:
        grad[(theta_detached >= upper_bound) & (grad < 0)] = 0
    return grad


@torch.no_grad()
def clamp_log_rate_(
    theta: torch.Tensor,
    *,
    min_rate: float = _UNSET,
    max_rate: float | None = _UNSET,
    bounds: RateBounds | None = None,
) -> torch.Tensor:
    """Project log2-rate parameters into natural-rate bounds in place."""
    lower_bound, upper_bound = log2_rate_bounds(min_rate, max_rate, bounds=bounds)
    theta.clamp_(min=lower_bound, max=upper_bound)
    return theta


def free_rates(x: torch.Tensor, grad: torch.Tensor, *, bounds: RateBounds) -> torch.Tensor:
    """1.0 for every log2 rate of ``x`` a Newton step may move, 0.0 for one held at an edge of the box
    ``bounds``: within ``bounds.bound_active_eps`` of it, with the gradient ``grad`` pushing it further out."""
    lo, hi = log2_rate_bounds(bounds=bounds)
    eps = bounds.bound_active_eps
    held = (x <= lo + eps) & (grad > 0)
    if hi is not None:
        held = held | ((x >= hi - eps) & (grad < 0))
    return (~held).to(x.dtype)


def floored_hessian(hessian: torch.Tensor, mu: float) -> torch.Tensor:
    """A positive definite Hessian from one estimated column by column (forward differences of the
    gradient; ``[..., n, n]``, a batch of matrices or one): its symmetric part, with every eigenvalue
    raised to at least ``mu``."""
    values, vectors = torch.linalg.eigh(0.5 * (hessian + hessian.transpose(-1, -2)))
    values = torch.maximum(values, values.new_tensor(mu))
    return vectors @ torch.diag_embed(values) @ vectors.transpose(-1, -2)


def box_trust_step(x: torch.Tensor, grad: torch.Tensor, hessian: torch.Tensor, *, bounds: RateBounds,
                   trust: float) -> torch.Tensor:
    """One Newton step from the log2 rates ``x`` (``[..., n]``) with gradient ``grad`` and positive
    definite ``hessian`` (``[..., n, n]``), in the box ``bounds``: the rates held at an edge
    (``free_rates``) stay, the step of the others is shortened to length ``trust`` when longer, and the
    new point is clamped into the box."""
    free = free_rates(x, grad, bounds=bounds).to(hessian.dtype)
    reduced = hessian * free.unsqueeze(-1) * free.unsqueeze(-2) + torch.diag_embed(1.0 - free)
    delta = -torch.linalg.solve(reduced, (grad.to(hessian.dtype) * free).unsqueeze(-1)).squeeze(-1)
    length = delta.norm(dim=-1, keepdim=True)
    trust_t = length.new_tensor(trust)
    new = x + (delta * (trust_t / torch.maximum(length, trust_t))).to(x.dtype)
    clamp_log_rate_(new, bounds=bounds)
    return new
