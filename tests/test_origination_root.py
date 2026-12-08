"""Where a family starts: ``origination="root"`` (AleRax's ``--origination ROOT``) against ``"uniform"``.

* CPU: the command line takes ``--origination UNIFORM`` (the default) or ``ROOT``, refuses other values,
  and refuses ``ROOT`` with sampling; ``load_families`` refuses an unknown origination.
* GPU: a model built with ``"root"`` has its start weights on the root branch only; at the rates of each
  AleRax fixture, ``evaluate`` gives AleRax 1.5.0's log-likelihood with ``--origination ROOT`` and with
  ``--origination UNIFORM``.
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from gpurec.cli.arguments import UsageError, parse_arguments
from tests.support.alerax_readers import global_rates, parse_alerax_parameters

DATA = Path(__file__).parent / "data" / "alerax"
# AleRax 1.5.0 (branch main at 0c07424, which counts a split duplication twice, as GALE) at each
# fixture's ref/ rates: --fix-rates --fixed-point-iterations 64 --min-covered-species 1, run on
# 8 Dec 2026. AleRax prints 6 significant digits.
ALERAX_NATS = {
    "test_trees_1": {"root": -2.56495, "uniform": -5.273},
    "test_trees_2": {"root": -8.74841, "uniform": -11.4329},
    "test_trees_3": {"root": -6.05772, "uniform": -8.76577},
    "test_trees_200": {"root": -5.98394, "uniform": -11.9729},
    "test_mixed_200": {"root": -5819.78, "uniform": -5825.07},
}


def _printed_rounding(value: float) -> float:
    """Half a unit of the last of the 6 significant digits AleRax prints, plus float64 slack."""
    return 0.5 * 10.0 ** (math.floor(math.log10(abs(value))) - 5) + 1e-9


def test_command_line_takes_uniform_and_root():
    base = ["-f", "families.txt", "-s", "species.nwk"]
    assert parse_arguments(base).origination == "uniform"
    assert parse_arguments([*base, "--origination", "ROOT", "-g", "0"]).origination == "root"
    with pytest.raises(UsageError, match="--origination LCA is not supported"):
        parse_arguments([*base, "--origination", "LCA"])
    with pytest.raises(UsageError, match="-g 0"):
        parse_arguments([*base, "--origination", "ROOT"])


def test_load_families_refuses_an_unknown_origination():
    from gpurec.data import load_families

    with pytest.raises(ValueError, match="origination must be one of"):
        load_families(families=DATA / "test_trees_1" / "families.txt", species_tree=DATA / "test_trees_1" / "sp.nwk",
                      min_covered_species=1, trim_ratio=0.0, max_clade_split_ratio=None, fraction_missing=None,
                      skip_family_filtering=True, origination="ROOT")


def _family_data(fixture: str, origination: str, monkeypatch):
    from gpurec.data import load_families

    monkeypatch.chdir(DATA / fixture)
    return load_families(families=Path("families.txt"), species_tree=Path("sp.nwk"), min_covered_species=1,
                         trim_ratio=0.0, max_clade_split_ratio=None, fraction_missing=None,
                         skip_family_filtering=True, origination=origination)


@pytest.mark.gpu
def test_root_puts_every_start_weight_on_the_root_branch(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from gpurec import load_fit_config

    config = load_fit_config(None)
    data = _family_data("test_mixed_200", "root", monkeypatch)
    model = data.build_model([0], "genewise", config.solver, config, config.batching.clade_budget)
    weights = model.origination_weights.detach().cpu()
    root = data.species.root
    assert float(weights[root]) == 0.0
    assert bool(torch.all(torch.isneginf(torch.cat([weights[:root], weights[root + 1:]]))))
    uniform = _family_data("test_mixed_200", "uniform", monkeypatch)
    model = uniform.build_model([0], "genewise", config.solver, config, config.batching.clade_budget)
    assert bool(torch.all(model.origination_weights.detach() == 0.0))


@pytest.mark.gpu
@pytest.mark.parametrize("origination", ["root", "uniform"])
@pytest.mark.parametrize("fixture", sorted(ALERAX_NATS))
def test_evaluate_matches_alerax(fixture, origination, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from gpurec import evaluate, load_fit_config

    config = load_fit_config(None)
    config.precision.model_dtype = "float64"
    rates = global_rates(parse_alerax_parameters(DATA / fixture / "ref" / "model_parameters.txt"))
    data = _family_data(fixture, origination, monkeypatch)
    result = evaluate(data, parametrization="global", rates=tuple(rates), config=config)
    (value,) = result.log_likelihoods.values()
    expected = ALERAX_NATS[fixture][origination]
    assert abs(value - expected) <= _printed_rounding(expected), (fixture, origination, value, expected)
