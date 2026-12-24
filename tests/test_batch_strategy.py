"""Choosing a large batch: Thompson sampling against mean imputation.

A plate-sized batch is the case these cover: tens to hundreds of runs proposed at once,
where mean imputation flattens the acquisition function and refits the surrogate once per
pick.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("openpyxl")

from discopt.doe import Limit, optimize_round  # noqa: E402
from discopt.doe.surrogate import coerce_surrogate, joint_latent_samples  # noqa: E402
from discopt.doe.workbook import InputSpec, Workbook  # noqa: E402

BOX = {"x": (-2.0, 2.0), "z": (-2.0, 2.0)}
PEAK = (1.0, -0.5)


def _truth(x: float, z: float) -> float:
    return -((x - PEAK[0]) ** 2) - (z - PEAK[1]) ** 2


def _campaign(tmp_path, n=14, seed=0, truth=_truth, box=BOX):
    """A pilot design with its responses filled in."""
    path = tmp_path / "campaign.xlsx"
    Workbook.create(
        path,
        template=None,
        template_args={},
        input_specs=[InputSpec(n_, *b) for n_, b in box.items()],
        criterion="custom",
        measurement_error=0.05,
        seed=0,
        response_name="y",
    )
    wb = Workbook.open(path)
    rng = np.random.default_rng(seed)
    edges = np.array(list(box.values()), dtype=float)
    X = rng.uniform(edges[:, 0], edges[:, 1], (n, len(box)))
    ids = wb.append_runs(0, [dict(zip(box, map(float, row))) for row in X])
    wb.record_responses({i: float(truth(*row)) for i, row in zip(ids, X)})
    wb.save()
    return path


def _points(result, box=BOX):
    return np.array([[float(d[n]) for n in box] for d in result.next_designs])


def _round(path, **kw):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="the fitted GP noise")
        return optimize_round(path, seed=1, **kw)


# ──────────────────────────────────────────────────────────────────
# Joint draws from the surrogate
# ──────────────────────────────────────────────────────────────────


def test_joint_draws_agree_with_the_marginals():
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (40, 2))
    y = np.array([_truth(*row) for row in X])
    s = coerce_surrogate("gp", random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s.fit(X, y)
    Z = rng.uniform(-2, 2, (25, 2))
    draws = joint_latent_samples(s, Z, 4000, rng)
    mean, _ = s.predict(Z)
    _, latent_sd = s.predict_latent(Z)
    assert draws.shape == (4000, 25)
    assert draws.mean(axis=0) == pytest.approx(mean, abs=0.02 + 0.1 * latent_sd.max())
    assert draws.std(axis=0) == pytest.approx(latent_sd, abs=0.02 + 0.2 * latent_sd.max())
    # Neighbouring points move together: that is what the marginals cannot say.
    near = np.argsort(np.linalg.norm(Z - Z[0], axis=1))[1]
    assert np.corrcoef(draws[:, 0], draws[:, near])[0, 1] > 0.5


def test_a_surrogate_without_joint_draws_says_so():
    class MeanOnly:
        _is_discopt_surrogate = True

        def fit(self, X, y):
            self.mean = float(np.mean(y))
            return self

        def predict(self, X):
            return np.full(len(X), self.mean), np.ones(len(X))

    s = MeanOnly().fit(np.zeros((3, 2)), np.arange(3.0))
    assert joint_latent_samples(s, np.zeros((5, 2)), 3, np.random.default_rng(0)) is None

    class Wrong(MeanOnly):
        def sample_latent(self, X, n, rng):
            return np.zeros((n + 1, len(X)))

    with pytest.raises(ValueError, match="sample_latent returned"):
        joint_latent_samples(
            Wrong().fit(np.zeros((3, 2)), np.arange(3.0)),
            np.zeros((5, 2)),
            3,
            np.random.default_rng(0),
        )


def test_a_bootstrapped_estimator_draws_from_its_refits():
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (30, 2))
    s = coerce_surrogate(LinearRegression(), random_state=0)
    s.fit(X, X[:, 0] + rng.normal(0, 0.1, 30))
    assert s.mode == "bootstrap"
    draws = joint_latent_samples(s, X[:5], 6, rng)
    assert draws.shape == (6, 5) and draws.std(axis=0).max() > 0


# ──────────────────────────────────────────────────────────────────
# Which strategy a round uses
# ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("size", "asked", "expected"),
    [
        (4, "auto", "fantasy"),
        (8, "auto", "thompson"),
        (24, "auto", "thompson"),
        (24, "fantasy", "fantasy"),
        (4, "thompson", "thompson"),
        (1, "thompson", "fantasy"),  # a single run needs no batch rule
    ],
)
def test_the_strategy_follows_the_batch_size(tmp_path, size, asked, expected):
    result = _round(_campaign(tmp_path), batch_size=size, batch_strategy=asked)
    assert result.batch_strategy == expected
    assert len(result.next_designs) == size


def test_an_unknown_strategy_is_refused(tmp_path):
    with pytest.raises(ValueError, match="batch_strategy must be"):
        _round(_campaign(tmp_path), batch_size=4, batch_strategy="qei")


def test_a_surrogate_that_cannot_draw_falls_back_with_a_warning(tmp_path):
    class MeanOnly:
        _is_discopt_surrogate = True

        def fit(self, X, y):
            self.y = np.asarray(y, dtype=float)
            self.X = np.asarray(X, dtype=float)
            return self

        def predict(self, X):
            d = np.linalg.norm(np.atleast_2d(X)[:, None, :] - self.X[None, :, :], axis=2)
            return self.y[np.argmin(d, axis=1)], d.min(axis=1)

    with pytest.warns(UserWarning, match="cannot draw from a joint posterior"):
        result = optimize_round(
            _campaign(tmp_path), batch_size=10, batch_strategy="thompson",
            surrogate=MeanOnly(), seed=1,
        )  # fmt: skip
    assert result.batch_strategy == "fantasy"
    assert len(result.next_designs) == 10


# ──────────────────────────────────────────────────────────────────
# What the two strategies actually propose
# ──────────────────────────────────────────────────────────────────


def test_mean_imputation_runs_out_of_acquisition_but_thompson_does_not(tmp_path):
    """Why a plate-sized batch needs another rule: expected improvement goes flat."""
    fantasy = _round(_campaign(tmp_path), batch_size=48, batch_strategy="fantasy")
    thompson = _round(_campaign(tmp_path), batch_size=48, batch_strategy="thompson")
    scores = np.array(fantasy.acquisition_scores)
    # By the second half of the batch the expected improvement has decayed by orders of
    # magnitude: the imputed means have flattened it, and the picks are nearly arbitrary.
    assert scores.max() > 40 * np.max(scores[24:])
    assert np.max(scores[36:]) < 0.01 * scores.max()
    assert np.ptp(thompson.acquisition_scores) > 0.1


def test_one_surrogate_fit_however_large_the_batch(tmp_path):
    class Counting:
        _is_discopt_surrogate = True
        fits = 0

        def __init__(self):
            self.gp = coerce_surrogate("gp", random_state=0)

        def fit(self, X, y):
            Counting.fits += 1
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.gp.fit(X, y)
            return self

        def predict(self, X):
            return self.gp.predict(X)

        def sample_latent(self, X, n, rng):
            return self.gp.sample_latent(X, n, rng)

    path = _campaign(tmp_path)
    Counting.fits = 0
    optimize_round(path, batch_size=32, batch_strategy="thompson", surrogate=Counting(), seed=1)
    assert Counting.fits == 1
    Counting.fits = 0
    optimize_round(path, batch_size=32, batch_strategy="fantasy", surrogate=Counting(), seed=1)
    assert Counting.fits == 32  # one per pick, less the last, which nothing follows


def test_the_batch_is_reproducible_and_seed_dependent(tmp_path):
    import shutil

    # A round appends its proposals, so each repeat needs the campaign as it was.
    path = _campaign(tmp_path)
    copies = []
    for k in range(3):
        copies.append(tmp_path / f"copy{k}.xlsx")
        shutil.copy(path, copies[-1])
    first = _points(_round(copies[0], batch_size=16, batch_strategy="thompson"))
    again = _points(_round(copies[1], batch_size=16, batch_strategy="thompson"))
    assert first == pytest.approx(again)
    other = _points(optimize_round(copies[2], batch_size=16, batch_strategy="thompson", seed=2))
    assert not np.allclose(first, other)
    assert len(np.unique(first, axis=0)) == 16  # no run proposed twice


def test_the_batch_concentrates_near_the_optimum(tmp_path):
    """Thompson sampling is not space-filling: the draws agree about where the peak is."""
    path = _campaign(tmp_path, n=20)
    picks = _points(_round(path, batch_size=24, batch_strategy="thompson"))
    spread = np.random.default_rng(0).uniform(-2, 2, (24, 2))
    to_peak = np.linalg.norm(picks - PEAK, axis=1)
    assert np.median(to_peak) < np.median(np.linalg.norm(spread - PEAK, axis=1))
    assert to_peak.min() < 0.3
    assert to_peak.max() > 0.3  # but it still looks elsewhere


def test_a_campaign_of_plate_sized_rounds_finds_the_optimum(tmp_path):
    path = _campaign(tmp_path, n=16, seed=3)
    for rnd in range(3):
        result = optimize_round(
            path, batch_size=96, batch_strategy="thompson", seed=rnd, n_candidates=512
        )
        wb = Workbook.open(path)
        wb.record_responses(
            {
                i: float(_truth(d["x"], d["z"]))
                for i, d in zip(result.new_run_ids, result.next_designs)
            }
        )
        wb.save()
    rows = Workbook.open(path).completed_runs()
    best = max(rows, key=lambda r: float(r["y"]))
    assert abs(float(best["x"]) - PEAK[0]) < 0.1
    assert abs(float(best["z"]) - PEAK[1]) < 0.1


# ──────────────────────────────────────────────────────────────────
# The screens still apply
# ──────────────────────────────────────────────────────────────────


def test_thompson_respects_constraints_on_the_settings(tmp_path):
    result = _round(
        _campaign(tmp_path),
        batch_size=20,
        batch_strategy="thompson",
        constraints=[Limit("x + z", upper=0.0)],
    )
    picks = _points(result)
    assert result.batch_strategy == "thompson"
    assert np.all(picks.sum(axis=1) <= 1e-9)


def test_thompson_avoids_the_runs_already_done(tmp_path):
    path = _campaign(tmp_path)
    grid = [
        {"x": float(a), "z": float(b)} for a in np.linspace(-2, 2, 7) for b in np.linspace(-2, 2, 7)
    ]
    done = {(float(r["x"]), float(r["z"])) for r in Workbook.open(path).completed_runs()}
    result = _round(path, batch_size=30, batch_strategy="thompson", candidates=grid)
    picks = [(p["x"], p["z"]) for p in result.next_designs]
    assert len(set(picks)) == 30 and not (set(picks) & done)


def test_thompson_with_several_objectives_spreads_along_the_front(tmp_path):
    from discopt.doe.workbook import ResponseSpec

    path = tmp_path / "mo.xlsx"
    Workbook.create(
        path, template=None, template_args={},
        input_specs=[InputSpec("x", 0.0, 1.0)], criterion="custom", measurement_error=0.05,
        seed=0, response_name="yield", responses=[ResponseSpec("yield", 0.05), ResponseSpec("cost", 0.05)],
    )  # fmt: skip
    wb = Workbook.open(path)
    xs = np.linspace(0, 1, 9)
    ids = wb.append_runs(0, [{"x": float(v)} for v in xs])
    # Yield and cost both rise with x, so the front is the whole range.
    wb.record_responses({i: {"yield": float(v), "cost": float(v**2)} for i, v in zip(ids, xs)})
    wb.save()
    result = _round(
        path,
        batch_size=12,
        batch_strategy="thompson",
        objectives={"yield": "maximize", "cost": "minimize"},
    )
    assert result.batch_strategy == "thompson"
    assert len(result.scalarization_weights) == 12
    assert result.pareto_front
    picks = np.array([p["x"] for p in result.next_designs])
    assert picks.min() < 0.3 and picks.max() > 0.7  # both ends of the trade-off


def test_thompson_keeps_a_batch_total_within_its_limit(tmp_path):
    result = _round(
        _campaign(tmp_path),
        batch_size=12,
        batch_strategy="thompson",
        constraints=[Limit("x", upper=6.0, over="batch")],
    )
    assert result.batch_strategy == "thompson"
    assert sum(p["x"] for p in result.next_designs) <= 6.0 + 1e-9
