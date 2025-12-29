from sklearn.datasets import load_wine
from nb_forest.experiments import evaluate_models

def test_evaluate_models_runs():
    data = load_wine()
    X = data.data
    y = data.target

    results = evaluate_models(X, y, seed=42, n_splits=3)
    assert len(results) >= 3
    for r in results:
        assert 0.0 <= r.acc_mean <= 1.0
        assert 0.0 <= r.f1_mean <= 1.0