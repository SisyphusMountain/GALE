"""The rate-class mode: reading rate-class files (AleRax's custom parametrization) and the [cladewise]
settings on the CPU; on the GPU, equal class rates give the global model's likelihoods, the class gradient
matches central differences, the fit (levels, floor, release) is at least as good as the global fit (the
models are nested) and, with one class per rate, is the global fit; it runs in single precision; a pass
stopped by max_iter is reported; the command line writes every node's rates and samples reconciliations."""
import math
from pathlib import Path

import pytest
import torch

from gpurec import evaluate, fit, load_families, load_fit_config
from gpurec.cli.arguments import UsageError, parse_arguments
from gpurec.fit.cladewise_fit import _objective, parse_rate_classes, read_rate_classes, species_log2_rates
from gpurec.io.species_tree import species_tree_from_arrays

# ((A,B)AB,(C,(D,E)DE)CDE)R, nodes in post-order: A0 B1 AB2 C3 D4 E5 DE6 CDE7 R8
SPECIES = species_tree_from_arrays(
    ["A", "B", "AB", "C", "D", "E", "DE", "CDE", "R"], [1.0] * 9,
    [-1, -1, 0, -1, -1, -1, 4, 3, 2], [-1, -1, 1, -1, -1, -1, 5, 6, 7],
)


def _classes(text):
    return parse_rate_classes(text, SPECIES, source="classes.txt")


def test_no_line_gives_one_class_per_rate():
    classes = _classes("")
    assert classes.counts == (1, 1, 1)
    assert all(classes.class_of[k] == (0,) * 9 for k in range(3))
    assert classes.starts == (("R",), ("R",), ("R",))


def test_a_class_covers_its_subtree_and_a_nested_class_takes_its_own():
    classes = _classes("CDE DL\nDE D\n")
    #                       A  B  AB C  D  E  DE CDE R
    assert classes.class_of[0] == (0, 0, 0, 1, 2, 2, 2, 1, 0)
    assert classes.class_of[1] == (0, 0, 0, 1, 1, 1, 1, 1, 0)
    assert classes.class_of[2] == (0,) * 9
    assert classes.starts[0] == ("R", "CDE", "DE") and classes.counts == (3, 2, 1)


def test_read_as_alerax_reads_it():
    # empty lines skipped, words after the second ignored, a Windows line end, the root line skipped
    classes = _classes("\nAB T extra words\r\nR DLT\n\nC L\n")
    assert classes.counts == (1, 2, 2)
    assert classes.class_of[2][2] == 1 and classes.class_of[1][3] == 1


@pytest.mark.parametrize("text, message", [
    ("X D\n", "not in the species tree"),
    ("AB\n", "no rate letter"),
    ("AB DO\n", "is not one of D, L or T"),
    ("AB D\nAB LD\n", "a second time"),
    ("   \n", "not in the species tree"),
])
def test_errors(text, message):
    with pytest.raises(ValueError, match=message):
        _classes(text)


def test_the_cli_takes_a_rate_class_file(tmp_path):
    path = tmp_path / "classes.txt"
    path.write_text("AB D\n")
    args = parse_arguments(["-f", "families.txt", "-s", "species.nwk", "--model-parametrization", str(path)])
    assert args.parametrization == "cladewise" and args.rate_classes_file == path
    args = parse_arguments(["-f", "families.txt", "-s", "species.nwk", "--model-parametrization", "PER-FAMILY"])
    assert args.parametrization == "per-family" and args.rate_classes_file is None
    with pytest.raises(UsageError, match="neither GLOBAL, PER-FAMILY nor a rate-class file"):
        parse_arguments(["-f", "families.txt", "-s", "species.nwk", "--model-parametrization", "PER-SPECIES"])


def test_cladewise_settings_are_checked(tmp_path):
    for body, message in [("level_sizes = [500, 100]", "must increase"), ("floor_rate = 0", "positive number"),
                          ("warm_adjoint = 1", "true or false")]:
        path = tmp_path / "config.toml"
        path.write_text(f"[cladewise]\n{body}\n")
        with pytest.raises(ValueError, match=message):
            load_fit_config(path)


# --- on the GPU

RELEASE = Path(__file__).parent / "data" / "release"


@pytest.fixture(autouse=True)
def _in_release(monkeypatch):
    # families.txt names its gene trees relative to the working directory, as AleRax does
    monkeypatch.chdir(RELEASE)


def _skip_without_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")


def _setup(dtype: str):
    data = load_families(families=RELEASE / "families.txt", species_tree=RELEASE / "species.nwk",
                         min_covered_species=4, trim_ratio=0.0, max_clade_split_ratio=None, fraction_missing=None,
                         skip_family_filtering=False)
    config = load_fit_config(None)
    config.precision.model_dtype = dtype
    config.validate()
    species = data.species
    first = species.child1[species.root]
    deeper = species.child1[first]
    # D: the root's first subtree and a class inside it; L and T: the root's first subtree
    text = f"{species.labels[first]} DLT\n{species.labels[deeper]} D\n"
    return data, config, parse_rate_classes(text, species, source="classes.txt")


@pytest.mark.gpu
def test_equal_class_rates_give_the_global_likelihoods():
    _skip_without_cuda()
    data, config, classes = _setup("float64")
    by_class = evaluate(data, classes, (0.05, 0.2, 0.1), config)
    glob = evaluate(data, "global", (0.05, 0.2, 0.1), config)
    for name in data.names:
        assert by_class.log_likelihoods[name] == pytest.approx(glob.log_likelihoods[name], abs=1e-9), name


@pytest.mark.gpu
def test_class_gradient_matches_central_differences():
    _skip_without_cuda()
    data, config, classes = _setup("float64")
    model = data.build_model(list(range(data.n_families)), "specieswise", config.solver, config,
                             config.batching.clade_budget)
    model.receiver_weights.requires_grad_(False)
    objective = _objective(model, classes)
    x = torch.linspace(-5.0, -1.0, sum(classes.counts), dtype=torch.float64, device=model.theta.device)
    _, g = objective(x)
    h = 1e-5
    for j in range(x.numel()):
        e = torch.zeros_like(x)
        e[j] = h
        difference = (objective(x + e)[0] - objective(x - e)[0]) / (2 * h)
        # 1e-3: the specieswise gradient itself agrees with differences to about 1e-4 (adjoint pruning, the
        # extinction tolerance); a wrong sum over a class's branches would be off by whole branches
        assert g[j].item() == pytest.approx(difference, rel=1e-3, abs=1e-6), j


@pytest.mark.gpu
def test_fit_runs_its_levels_and_beats_the_global_fit():
    # a level of 2 of the 3 families kept, then every family with the floor, then the last pass in the box
    _skip_without_cuda()
    data, config, classes = _setup("float64")
    assert data.n_families == 3
    config.cladewise.level_sizes = [2, 3]            # 3 is not below the number of families: skipped
    glob = fit(data, "global", (0.1, 0.1, 0.1), config)
    cls = fit(data, classes, (0.1, 0.1, 0.1), config)
    passes = cls.history["passes"]
    assert [p["n_families"] for p in passes] == [2, 3, 3]
    floor = config.cladewise.floor_rate
    assert [p["min_rate"] for p in passes] == [floor, floor, config.rates.min_rate]
    assert sum(cls.log_likelihoods.values()) >= sum(glob.log_likelihoods.values()) - 1e-6
    labels = data.species.labels
    assert set(cls.rates) == set(labels)
    for k, kind in enumerate("DLT"):
        per_class = {}
        for node, label in enumerate(labels):
            per_class.setdefault(classes.class_of[k][node], set()).add(cls.rates[label][kind])
        assert all(len(values) == 1 for values in per_class.values()), kind


@pytest.mark.gpu
def test_one_class_per_rate_is_the_global_fit():
    _skip_without_cuda()
    data, config, _classes = _setup("float64")
    one = parse_rate_classes("", data.species, source="classes.txt")
    glob = fit(data, "global", (0.1, 0.1, 0.1), config)
    cls = fit(data, one, (0.1, 0.1, 0.1), config)
    assert sum(cls.log_likelihoods.values()) >= sum(glob.log_likelihoods.values()) - 1e-4
    for name in data.names:
        assert cls.log_likelihoods[name] == pytest.approx(glob.log_likelihoods[name], abs=1e-3), name


@pytest.mark.gpu
def test_a_fit_in_single_precision_ends_on_its_own_tests():
    _skip_without_cuda()
    data, config, classes = _setup("float32")
    glob = fit(data, "global", (0.1, 0.1, 0.1), config)
    cls = fit(data, classes, (0.1, 0.1, 0.1), config)
    assert all(p["stop"] in ("gradient", "gain") for p in cls.history["passes"])
    assert sum(cls.log_likelihoods.values()) >= sum(glob.log_likelihoods.values()) - 1e-3


@pytest.mark.gpu
def test_a_pass_stopped_by_max_iter_is_reported(caplog):
    _skip_without_cuda()
    data, config, classes = _setup("float64")
    config.cladewise.max_iter = 1
    config.cladewise.tol = 1e-12                     # no pass may stop on the gradient before its step
    with caplog.at_level("WARNING", logger="gpurec.fit.cladewise_fit"):
        cls = fit(data, classes, (0.1, 0.1, 0.1), config)
    assert all(p["stop"] == "max_iter" and p["n_steps"] == 1 for p in cls.history["passes"])
    assert "without converging" in caplog.text


@pytest.mark.gpu
def test_cli_writes_every_node_and_samples(tmp_path):
    _skip_without_cuda()
    from gpurec.cli.main import main

    data, _config, classes = _setup("float64")
    path = tmp_path / "classes.txt"
    path.write_text(f"{classes.starts[0][1]} DLT\n{classes.starts[0][2]} D\n")
    out = tmp_path / "out"
    assert main(["-f", str(RELEASE / "families.txt"), "-s", str(RELEASE / "species.nwk"), "-p", str(out),
                 "--model-parametrization", str(path), "-g", "2", "--precision", "float64"]) == 0
    rows = (out / "model_parameters" / "model_parameters.txt").read_text().splitlines()
    labels = data.species.labels
    assert rows[0] == "node D L T" and len(rows) == len(labels) + 1
    rates = {row.split()[0]: [float(v) for v in row.split()[1:]] for row in rows[1:]}
    assert rates.keys() == set(labels)
    assert all(math.isfinite(v) and v > 0 for values in rates.values() for v in values)
    written = read_rate_classes(path, data.species)
    for k in range(3):
        per_class = {}
        for node, label in enumerate(labels):
            per_class.setdefault(written.class_of[k][node], set()).add(rates[label][k])
        assert all(len(values) == 1 for values in per_class.values()), k
    assert any((out / "reconciliations").iterdir())


def test_species_rates_from_class_rates():
    data, _config, classes = _setup("float64")
    x = torch.arange(sum(classes.counts), dtype=torch.float64)
    theta = species_log2_rates(classes, x)
    offsets = [0, classes.counts[0], classes.counts[0] + classes.counts[1]]
    for node in range(len(data.species.labels)):
        for k in range(3):
            assert theta[node, k].item() == offsets[k] + classes.class_of[k][node]
