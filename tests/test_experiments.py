import pytest
from sklearn.datasets import load_wine, load_iris, load_breast_cancer
from nb_forest.experiments import evaluate_grid, evaluate_models


@pytest.mark.parametrize(
    "loader",
    [load_wine, load_iris, load_breast_cancer])
def test_evaluate_models_runs(loader):
    data = loader()
    X = data.data
    y = data.target

    results = evaluate_models(X, y, seed=42, n_splits=2)
    assert len(results) >= 6
    for r in results:
        assert 0.0 <= r.acc_mean <= 1.0
        assert 0.0 <= r.f1_mean <= 1.0
        assert r.fit_time_mean >= 0.0


@pytest.mark.parametrize(
    "loader",
    [load_wine, load_iris, load_breast_cancer])

def test_evaluate_grid_runs_small(loader):
    data = loader()
    X = data.data
    y = data.target

    results = evaluate_grid(
        X,
        y,
        seed=42,
        n_splits=2,
        n_estimators_grid=[5],
        max_features_grid=["sqrt"],
        agg_grid=["vote", "proba_mean"],
        weight_mode_grid=["none"],
    )

    assert len(results) == 2
    for r in results:
        assert 0.0 <= r.acc_mean <= 1.0
        assert 0.0 <= r.f1_mean <= 1.0
        assert r.fit_time_mean >= 0.0