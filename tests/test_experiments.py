from sklearn.datasets import load_wine
from nb_forest.experiments import evaluate_grid, evaluate_models

def test_evaluate_models_runs():
    data = load_wine()
    X = data.data
    y = data.target

    results = evaluate_models(X, y, seed=42, n_splits=3)
    assert len(results) >= 4
    for r in results:
        assert 0.0 <= r.acc_mean <= 1.0
        assert 0.0 <= r.f1_mean <= 1.0
        assert r.fit_time_mean >= 0.0

def test_evaluate_grid_runs_small():
    data = load_wine()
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