"""The Python interface: fit DTL rates, evaluate likelihoods at fixed rates.

``parametrization`` is "global" (one set of rates), "per-family" (one per family), or the rate
classes of AleRax's custom parametrization (a ``RateClasses``, ``gpurec.fit.cladewise_fit``): one
set of rates per class of species branches, shared by every family (``gpurec.fit.cladewise_fit``)."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace

import torch

from gpurec.api.model import GeneReconModel
from gpurec.config import GpurecConfig
from gpurec.data import FamilyData
from gpurec.fit.cladewise_fit import RateClasses, family_nll, fit_cladewise, species_log2_rates
from gpurec.fit.genewise_fit import GENEWISE_REFERENCE, fit_genewise
from gpurec.fit.global_fit import fit_global

LN2 = math.log(2.0)
PARAMETRIZATIONS = ("global", "per-family")


@dataclass(frozen=True)
class FitResult:
    data: FamilyData
    parametrization: str
    log2_rates: torch.Tensor
    log_likelihoods: dict[str, float]
    model: GeneReconModel
    history: dict | None
    wall_seconds: float
    classes: RateClasses | None

    @property
    def rates(self) -> dict:
        """Global: ``{D, L, T}``; per-family: ``{family: {D, L, T}}``; cladewise: ``{species node
        label: {D, L, T}}``, every node with the rates of its classes."""
        values = torch.exp2(self.log2_rates.double())
        if self.parametrization == "global":
            return {"D": float(values[0, 0]), "L": float(values[0, 1]), "T": float(values[0, 2])}
        if self.parametrization == "cladewise":
            return {
                label: {"D": float(row[0]), "L": float(row[1]), "T": float(row[2])}
                for label, row in zip(self.data.species.labels, values)
            }
        return {
            name: {"D": float(row[0]), "L": float(row[1]), "T": float(row[2])}
            for name, row in zip(self.data.names, values)
        }


def _reported_log_likelihoods(names, nll_bits, model) -> dict[str, float]:
    """``{family name: log-likelihood in nats}``: the probability of the observed genes, the passes'
    likelihood (``nll_bits``, bits) times the product of 1 - m over each family's genes
    (``GeneReconModel.observed_gene_log2_factors``; nothing changes without missing fractions)."""
    log2_likelihoods = -nll_bits.double().cpu() + model.observed_gene_log2_factors().cpu()
    return {name: float(bits) * LN2 for name, bits in zip(names, log2_likelihoods)}


def _log2_rates(rates) -> torch.Tensor:
    values = [float(value) for value in rates]
    if len(values) != 3 or not all(value > 0.0 and math.isfinite(value) for value in values):
        raise ValueError(f"rates must be three positive numbers (D, L, T), got {tuple(rates)!r}")
    return torch.log2(torch.tensor(values, dtype=torch.float64))


def _check_parametrization(parametrization) -> None:
    if not isinstance(parametrization, RateClasses) and parametrization not in PARAMETRIZATIONS:
        raise ValueError(f"parametrization must be one of {PARAMETRIZATIONS} or the rate classes of a "
                         f"parametrization file, got {parametrization!r}")


def _class_result(data, classes, x, config, history, wall_seconds) -> FitResult:
    nll_bits, model = family_nll(data, classes, x, config)
    log_likelihoods = _reported_log_likelihoods(data.names, nll_bits, model)
    theta = species_log2_rates(classes, x.double().cpu())
    return FitResult(data, "cladewise", theta, log_likelihoods, model, history, wall_seconds, classes)


def _result(data, parametrization, log2_rates, config, history, wall_seconds) -> FitResult:
    model = data.build_model(
        list(range(data.n_families)), "genewise", replace(config.solver, warm_adjoint=False), config,
        config.batching.clade_budget,
    )
    with torch.no_grad():
        model.theta.copy_(log2_rates.to(device=model.theta.device, dtype=model.theta.dtype))
        nll_bits = model.genewise_loss_vector().double().cpu()
    log_likelihoods = _reported_log_likelihoods(data.names, nll_bits, model)
    return FitResult(data, parametrization, log2_rates.double().cpu(), log_likelihoods, model, history, wall_seconds,
                     None)


def evaluate(data: FamilyData, parametrization, rates, config: GpurecConfig) -> FitResult:
    """Per-family log-likelihoods at fixed ``rates`` (D, L, T); with rate classes every class takes them."""
    _check_parametrization(parametrization)
    start = time.perf_counter()
    if isinstance(parametrization, RateClasses):
        log2 = _log2_rates(rates)
        x = torch.cat([log2[k].repeat(parametrization.counts[k]) for k in range(3)])
        result = _class_result(data, parametrization, x, config, None, 0.0)
        return replace(result, wall_seconds=time.perf_counter() - start)
    log2_rates = _log2_rates(rates).reshape(1, 3).expand(data.n_families, 3).clone()
    result = _result(data, parametrization, log2_rates, config, None, 0.0)
    return replace(result, wall_seconds=time.perf_counter() - start)


def fit(data: FamilyData, parametrization, start_rates, config: GpurecConfig) -> FitResult:
    """Fit the rates of ``parametrization`` from ``start_rates`` (D, L, T)."""
    _check_parametrization(parametrization)
    start = _log2_rates(start_rates)
    t0 = time.perf_counter()
    if isinstance(parametrization, RateClasses):
        res = fit_cladewise(data, parametrization, start_log2_rates=start, config=config, verbose=True)
        history = {key: res[key] for key in ("stop", "n_steps", "n_evaluations", "n_steps_global", "passes",
                                             "small_rates")}
        return _class_result(data, parametrization, res["x"], config, history, time.perf_counter() - t0)
    if parametrization == "global":
        res = fit_global(data, start_log2_rates=start, config=config, verbose=True)
        log2_rates = res["theta"].double().reshape(1, 3).expand(data.n_families, 3).clone()
        history = {"n_steps": res["n_steps"]}
    else:
        res = fit_genewise(
            data,
            start_log2_rates=start.reshape(1, 3).expand(data.n_families, 3).clone(),
            config=config,
            certify=False,
            escape=GENEWISE_REFERENCE["escape"],
            verbose=True,
        )
        log2_rates = res["theta"].detach().double().cpu()
        history = res["history"]
    return _result(data, parametrization, log2_rates, config, history, time.perf_counter() - t0)
