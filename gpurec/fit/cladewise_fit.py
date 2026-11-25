"""Cladewise fit: one duplication, loss and transfer rate per class of species branches.

The classes (``RateClasses``, read from AleRax's ``--model-parametrization <file>``, below) tie the
per-species rates of a specieswise model: every branch takes the log2 rates of its three classes,
and all families share them. The class rates are one vector ``x``, the D classes, then the L
classes, then the T classes. The NLL is the total over families; the gradient of a class rate is
the sum of the specieswise gradient over the class's branches.

The fit (``fit_cladewise``) runs in levels: the class rates are fitted first on random subsets of
the families (``[cladewise] level_sizes``, nested, drawn with ``level_seed``), each level starting
from the rates of the one before, then on every family. Most of the rates' movement happens on the
small levels, where an evaluation is cheap; the full set only finishes. The first level starts
from the global fit of its own families, every class at the global optimum.

During the levels and a first pass over every family the rates are kept at or above
``floor_rate``; a last pass over every family then runs in the box of ``config.rates`` from where
the first ended, so the fit ends at the optimum of the full model. The floor is there because a
class rate driven to the lower bound of the box sits where the NLL hardly changes with its log2
rate (the log2 gradient is the gradient in rate units times the rate times ln 2), and fits without
the floor stopped there or wandered for many steps before climbing out.

Each pass makes box-constrained trust-region Newton steps on a Hessian of the class gradient built
once, at the first pass, by forward differences (one evaluation per class rate), its eigenvalues
floored at ``mu``, then updated by BFGS after every step (an update is skipped when the gradient's
change along the step is not positive enough, ``min_curvature``) and carried from one level to the
next, scaled by the ratio of family counts. The rates are kept in float64 between steps. A pass
stops when the largest free log2 gradient entry falls below ``tol``, when the lowest NLL has
fallen by less than ``stop_gain_bits`` over the last ``stop_window`` steps (``last_stop_gain_bits`` in the last pass,
which sets how close to the optimum the fit ends; in single precision a
total over thousands of families jitters by about 0.01 bit from one evaluation to the next, which a
relative per-step test cannot see past), or after ``max_iter`` steps (with a warning).

The fit's evaluations use their own counts (``[cladewise] pi_iters``, ``neumann_terms``; with
``warm_adjoint`` the gradient series starts from the previous evaluation's solution and runs
``warm_neumann_terms`` terms); the reported likelihoods are computed afterwards with ``[solver]``
(``family_nll``). At the end, every class rate below ``check_max_rate`` whose NLL still falls by
more than ``check_min_slope`` bits per unit of rate as it rises is reported with a warning.

The rate-class file (``read_rate_classes``) has one line per group of species branches,
``<node label> <types>``, for example ``Asgard DLT`` or ``DPANN D``. Each letter (D, L or T) starts a new class of that rate at the node;
the node's whole subtree belongs to it, except the subtrees where a descendant line starts another
class of the same rate. The three rates are independent. Every branch outside all the named
subtrees belongs to the root's class. The labels are the species tree's AleRax labels
(``gpurec.io.species_tree``).

The file is read as AleRax 1.5.0 reads it (``src/ale/OptimizationClasses.cpp``,
``fillFromOptimizationClassFile``): an empty line is skipped; otherwise the first word is the label
and the second the letters, the rest of the line is ignored; a line naming the root is skipped
before any other check; a label that is not in the species tree, or a line without letters, is an
error. Two differences, both errors here where AleRax goes on: a letter other than D, L or T (AleRax
also takes O, origination classes, which GALE does not fit), and a node that starts a class of the
same rate twice (AleRax keeps the first line and drops the second without a word).

Classes are numbered per rate: 0 is the root's, then one per letter in the order of the file.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from gpurec.api._execution import stream_batches, stream_shared_loss_vector
from gpurec.api.model import cuda_device
from gpurec.config import GpurecConfig
from gpurec.fit.genewise_fit import _FamilySubset
from gpurec.fit.global_fit import fit_global
from gpurec.io.species_tree import SpeciesTree
from gpurec.optimization import box_trust_step, clamp_log_rate_, floored_hessian, free_rates

logger = logging.getLogger(__name__)

RATE_LETTERS = "DLT"


@dataclass(frozen=True)
class RateClasses:
    """``class_of[k][node]``: the class of rate ``k`` (0 D, 1 L, 2 T) of every species node (gpurec
    node indices); ``starts[k][c]``: the label of the node that starts class ``c`` of rate ``k``
    (``starts[k][0]`` is the root's label); ``source``: where the classes were read from."""
    class_of: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
    starts: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]
    source: str

    @property
    def counts(self) -> tuple[int, int, int]:
        return tuple(len(labels) for labels in self.starts)


def parse_rate_classes(text: str, species: SpeciesTree, source: str) -> RateClasses:
    """The rate classes of the parametrization ``text`` on ``species`` (``source`` names the text in
    error messages)."""
    root_label = species.labels[species.root]
    node_of = {label: node for node, label in enumerate(species.labels)}
    starts: list[list[str]] = [[root_label] for _ in RATE_LETTERS]
    start_node: list[dict[int, int]] = [{species.root: 0} for _ in RATE_LETTERS]
    for number, line in enumerate(text.split("\n"), start=1):
        line = line.rstrip("\r")
        if line == "":
            continue
        words = line.split()
        label = words[0] if words else ""
        letters = words[1] if len(words) > 1 else ""
        if label == root_label:
            continue
        if label not in node_of:
            raise ValueError(f"{source}, line {number}: label {label!r} is not in the species tree")
        if letters == "":
            raise ValueError(f"{source}, line {number}: no rate letter (D, L or T) after {label!r}")
        for letter in letters:
            if letter not in RATE_LETTERS:
                raise ValueError(f"{source}, line {number}: rate letter {letter!r} after {label!r} is not one of "
                                 f"D, L or T (GALE fits no origination classes)")
            k = RATE_LETTERS.index(letter)
            node = node_of[label]
            if node in start_node[k]:
                raise ValueError(f"{source}, line {number}: {label!r} starts a {letter} class a second time")
            start_node[k][node] = len(starts[k])
            starts[k].append(label)
    class_of = []
    for k in range(len(RATE_LETTERS)):
        classes = [-1] * len(species.labels)
        # gpurec node indices are a post-order: every parent comes after its children
        for node in reversed(range(len(species.labels))):
            if node in start_node[k]:
                classes[node] = start_node[k][node]
            else:
                classes[node] = classes[species.parent[node]]
                if classes[node] < 0:
                    raise RuntimeError("species nodes are not numbered in post-order (a parent before a child)")
        class_of.append(tuple(classes))
    return RateClasses(class_of=tuple(class_of), starts=tuple(tuple(s) for s in starts), source=source)


def read_rate_classes(path: str | Path, species: SpeciesTree) -> RateClasses:
    """The rate classes of the parametrization file ``path`` on ``species``."""
    path = Path(path)
    return parse_rate_classes(path.read_text(), species, source=str(path))



def _class_index(classes: RateClasses, device) -> list[torch.Tensor]:
    return [torch.tensor(classes.class_of[k], dtype=torch.long, device=device) for k in range(3)]


def species_log2_rates(classes: RateClasses, x: torch.Tensor) -> torch.Tensor:
    """``[S,3]`` log2 rates of every species node from the class log2 rates ``x`` (D classes, then L,
    then T)."""
    parts = torch.split(x, list(classes.counts))
    index = _class_index(classes, x.device)
    return torch.stack([parts[k].index_select(0, index[k]) for k in range(3)], dim=1)


def _objective(model, classes: RateClasses):
    """``x -> (NLL bits, gradient)`` over the class log2 rates ``x`` (float64, on the model's card) of
    a specieswise ``model``; the gradient is returned in float64."""
    dtype = model.theta.dtype
    index = _class_index(classes, model.theta.device)
    counts = list(classes.counts)
    receiver_weights = model.receiver_weights.detach()
    origination_weights = model.origination_weights.detach()

    def objective(x: torch.Tensor):
        theta = species_log2_rates(classes, x).to(dtype)
        loss, grad, _, _ = stream_batches(model.batch_statics, theta, receiver_weights, origination_weights,
                                          genewise=False, need_grad=True)
        grad = grad.double()
        g = torch.cat([torch.zeros(counts[k], dtype=torch.float64, device=x.device).index_add_(0, index[k], grad[:, k])
                       for k in range(3)])
        return float(loss), g

    return objective


def _set_neumann_terms(model, terms: int) -> None:
    for static in model.batch_statics:
        static.solver_options = replace(static.solver_options, neumann_terms=terms)


def _pass_model(data, config: GpurecConfig):
    """A specieswise model of ``data`` with the fit's own counts (``[cladewise]``)."""
    opts = config.cladewise
    solver = replace(config.solver, pi_iters=opts.pi_iters, neumann_terms=opts.neumann_terms,
                     warm_adjoint=opts.warm_adjoint)
    model = data.build_model(list(range(data.n_families)), "specieswise", solver, config,
                             config.batching.clade_budget)
    model.receiver_weights.requires_grad_(False)
    if opts.warm_adjoint and not all(static.warm_adjoint_ok for static in model.batch_statics):
        raise RuntimeError(
            "[cladewise] warm_adjoint is set, but the warm-start cache of the gradient series does not fit in the "
            "GPU's memory for these families; set [cladewise] warm_adjoint = false (every evaluation then runs "
            "neumann_terms terms from zero)"
        )
    return model


def _fit_pass(model, classes: RateClasses, x: torch.Tensor, hessian, bounds, stop_gain_bits: float, opts, label: str,
              verbose: bool):
    """One pass of Newton steps from the class log2 rates ``x`` (float64, the model's card) in the
    rate box ``bounds``; ``hessian``: the BFGS matrix carried from the pass before (float64), or None
    to build it by forward differences; ``stop_gain_bits``: the gain test's threshold of this pass. Returns the lowest-NLL rates, their gradient, the BFGS matrix
    and a summary of the pass."""
    objective = _objective(model, classes)
    n = {"evaluations": 0, "updates": 0, "skips": 0}

    def evaluate(point):
        n["evaluations"] += 1
        return objective(point)

    x = x.clone()
    clamp_log_rate_(x, bounds=bounds)
    # the first evaluation of a pass has no earlier solution to start the gradient series from
    _set_neumann_terms(model, opts.neumann_terms)
    loss, g = evaluate(x)
    if opts.warm_adjoint:
        _set_neumann_terms(model, opts.warm_neumann_terms)
    best = (loss, x.clone(), g.clone())
    lowest = []
    stop, n_steps, pg = "max_iter", 0, float("nan")
    for it in range(opts.max_iter + 1):
        pg = float((g * free_rates(x, g, bounds=bounds)).abs().max())
        lowest.append(best[0])
        if verbose:
            logger.debug("[fit_cladewise] %s: step %d, NLL %.6f bits, largest free gradient %.3e", label, it, loss, pg)
        if pg < opts.tol:
            stop = "gradient"
            break
        if it >= opts.stop_window and lowest[it - opts.stop_window] - lowest[it] < stop_gain_bits:
            stop = "gain"
            break
        if it == opts.max_iter:
            break
        if hessian is None:
            eye = torch.eye(x.numel(), dtype=torch.float64, device=x.device)
            columns = torch.stack([evaluate(x + opts.fd_eps * eye[j])[1] - g for j in range(x.numel())], dim=1)
            hessian = floored_hessian(columns / opts.fd_eps, opts.mu)
        x_new = box_trust_step(x, g, hessian, bounds=bounds, trust=opts.trust)
        loss_new, g_new = evaluate(x_new)
        s, y = x_new - x, g_new - g
        sy = float(s @ y)
        if sy > opts.min_curvature * float(s.norm()) * float(y.norm()):
            hs = hessian @ s
            hessian = hessian - torch.outer(hs, hs) / float(s @ hs) + torch.outer(y, y) / sy
            n["updates"] += 1
        else:
            n["skips"] += 1
        x, loss, g = x_new, loss_new, g_new
        n_steps += 1
        if loss < best[0]:
            best = (loss, x.clone(), g.clone())
    if stop == "max_iter":
        logger.warning("[fit_cladewise] %s: stopped after max_iter = %d steps without converging (largest free "
                       "gradient %.3e); the rates of the lowest NLL evaluated are kept", label, opts.max_iter, pg)
    elif verbose:
        logger.info("[fit_cladewise] %s: stopped on the %s test after %d steps, %d evaluations, lowest NLL %.6f bits",
                    label, stop, n_steps, n["evaluations"], best[0])
    summary = {"label": label, "min_rate": bounds.min_rate, "stop": stop, "n_steps": n_steps,
               "n_evaluations": n["evaluations"], "n_hessian_updates": n["updates"], "n_hessian_skips": n["skips"],
               "last_pg": pg, "best_nll_bits": best[0]}
    return best[1], best[2], hessian, summary


def fit_cladewise(data, classes: RateClasses, *, start_log2_rates: torch.Tensor, config: GpurecConfig,
                  verbose: bool) -> dict:
    """Fit the class rates (module docstring) from ``start_log2_rates`` (``[3]``, D L T), where the
    global fit of the first level starts. Returns ``{x (class log2 rates, float64, cpu), theta
    (``[S,3]`` species log2 rates, cpu), stop (of the last pass: "gradient", "gain" or "max_iter"),
    n_steps, n_evaluations (all passes), n_steps_global, passes (one summary per pass, with its
    number of families), small_rates (the class rates the final check reported), wall_s}``."""
    t0 = time.perf_counter()
    opts = config.cladewise
    bounds = config.rates
    if bounds.max_rate is None:
        raise ValueError("fit_cladewise needs a finite max_rate (config.rates.max_rate), as fit_global does")
    if not opts.floor_rate > bounds.min_rate:
        raise ValueError(f"[cladewise] floor_rate ({opts.floor_rate:g}) must be above [rates] min_rate "
                         f"({bounds.min_rate:g})")
    floored = replace(bounds, min_rate=opts.floor_rate)
    cuda_device()  # a clear error without a GPU, before any model is built
    order = torch.randperm(data.n_families, generator=torch.Generator().manual_seed(opts.level_seed)).tolist()
    levels = [_FamilySubset(data, sorted(order[:size])) for size in opts.level_sizes if size < data.n_families]
    levels.append(data)
    skipped = [size for size in opts.level_sizes if size >= data.n_families]
    logger.info("[fit_cladewise] levels: %s families%s", ", ".join(str(level.n_families) for level in levels),
                f" ([cladewise] level_sizes {skipped} not below the {data.n_families} families: skipped)" if skipped
                else "")
    glob = fit_global(levels[0], start_log2_rates=start_log2_rates, config=config, verbose=verbose)
    start = glob["theta"].double().reshape(3).tolist()
    counts = list(classes.counts)
    x = torch.cat([torch.full((counts[k],), start[k], dtype=torch.float64) for k in range(3)])
    hessian, passes, n_before = None, [], None
    for i, level in enumerate(levels):
        model = _pass_model(level, config)
        x = x.to(model.theta.device)
        if hessian is not None:
            hessian = hessian.to(model.theta.device) * (level.n_families / n_before)
        runs = [(floored, opts.stop_gain_bits)]
        if i == len(levels) - 1:
            runs.append((bounds, opts.last_stop_gain_bits))
        for box, stop_gain_bits in runs:
            label = f"{level.n_families} families, rates from {box.min_rate:g}"
            x, g, hessian, summary = _fit_pass(model, classes, x, hessian, box, stop_gain_bits, opts, label, verbose)
            passes.append({**summary, "n_families": level.n_families})
        n_before = level.n_families
        del model
        torch.cuda.empty_cache()
    rates = torch.exp2(x)
    slope = g / (rates * math.log(2.0))      # bits per unit of rate; negative: the NLL falls as the rate rises
    small = []
    for j in torch.nonzero((rates < opts.check_max_rate) & (slope < -opts.check_min_slope)).flatten().tolist():
        k = 0 if j < counts[0] else (1 if j < counts[0] + counts[1] else 2)
        c = j - sum(counts[:k])
        small.append({"rate": "DLT"[k], "class": classes.starts[k][c], "value": float(rates[j]),
                      "slope_bits_per_rate": float(slope[j])})
        logger.warning("[fit_cladewise] the %s rate of class %s ends at %.3g, where the NLL still falls by %.3g bits "
                       "per unit of rate as it rises: the fit may have stopped short of the optimum",
                       "DLT"[k], classes.starts[k][c], float(rates[j]), -float(slope[j]))
    x = x.cpu()
    return {
        "x": x, "theta": species_log2_rates(classes, x), "stop": passes[-1]["stop"],
        "n_steps": sum(p["n_steps"] for p in passes), "n_evaluations": sum(p["n_evaluations"] for p in passes),
        "n_steps_global": glob["n_steps"], "passes": passes, "small_rates": small,
        "wall_s": time.perf_counter() - t0,
    }


def family_nll(data, classes: RateClasses, x: torch.Tensor, config: GpurecConfig):
    """Per-family NLL (bits, cpu float64) at the class log2 rates ``x`` with the ``[solver]`` counts
    (no warm start), and the specieswise model that computed it, its theta set to these rates."""
    model = data.build_model(list(range(data.n_families)), "specieswise", replace(config.solver, warm_adjoint=False),
                             config, config.batching.clade_budget)
    theta = species_log2_rates(classes, x.double()).to(device=model.theta.device, dtype=model.theta.dtype)
    with torch.no_grad():
        model.theta.copy_(theta)
    nll = stream_shared_loss_vector(model.batch_statics, theta, model.receiver_weights.detach(),
                                    model.origination_weights.detach(), n_families=data.n_families)
    return nll.double().cpu(), model
