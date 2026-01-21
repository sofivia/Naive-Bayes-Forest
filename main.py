import argparse
import numpy as np
from sklearn.datasets import load_wine, load_iris, load_breast_cancer

from nb_forest.experiments import evaluate_models, evaluate_grid, evaluate_smoothing


def _print_results(results):
    print("\n============================ Results ============================")
    for r in results:
        print(
            f"{r.name:30s} | acc={r.acc_mean:.4f} | f1={r.f1_mean:.4f} | logloss={r.logloss_mean:.4f} | fit_time={r.fit_time_mean:.4f}s")


def _print_smoothing(smoothing_results):
    default_vs = 1e-9
    best = min(smoothing_results, key=lambda r: r.logloss_mean)
    default = next((r for r in smoothing_results if abs(r.var_smoothing - default_vs) < 1e-18), None)

    print("\n========================= Smoothing test =========================")
    for r in smoothing_results:
        print(
            f"var_smoothing={r.var_smoothing:.0e} | acc={r.acc_mean:.4f} | f1={r.f1_mean:.4f} | logloss={r.logloss_mean:.4f} | fit_time={r.fit_time_mean:.4f}s")

    if default is not None:
        print(
            f"\nDefault (1e-9) logloss={default.logloss_mean:.4f} vs Best ({best.var_smoothing:.0e}) logloss={best.logloss_mean:.4f}")
    else:
        print(f"\nBest var_smoothing by logloss: {best.var_smoothing:.0e} (logloss={best.logloss_mean:.4f})")


def _print_grid(grid_results, top_k=5):
    print("\n============================ Grid ===============================")
    top_acc = sorted(grid_results, key=lambda r: r.acc_mean, reverse=True)[:top_k]
    print(f"\nTop {top_k} by accuracy:")
    for r in top_acc:
        print(
            f"M={r.n_estimators:2d} | k={str(r.max_features):>4s} | agg={r.agg:9s} | w={r.weight_mode:12s} | acc={r.acc_mean:.4f} | logloss={r.logloss_mean:.4f}")

    top_ll = sorted(grid_results, key=lambda r: r.logloss_mean)[:top_k]
    print(f"\nTop {top_k} by logloss:")
    for r in top_ll:
        print(
            f"M={r.n_estimators:2d} | k={str(r.max_features):>4s} | agg={r.agg:9s} | w={r.weight_mode:12s} | acc={r.acc_mean:.4f} | logloss={r.logloss_mean:.4f}")


def main():
    # CLI entry point for reproducible runs:
    # - --grid: run parameter grid evaluation
    # - --smoothing: test var_smoothing influence (numerical stability)
    # - --splits: number of StratifiedKFold splits used in evaluation
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", action="store_true", help="Run M/k + agg + weighting grid search")
    parser.add_argument("--smoothing", action="store_true", help="Run var_smoothing test (Modification 2)")
    parser.add_argument("--splits", type=int, default=5, help="Number of CV folds (StratifiedKFold)")
    args = parser.parse_args()

    #Datasets come from sklearn.datasets so the project has no external data files.
    datasets = [
        ("Wine", load_wine),
        ("Iris", load_iris),
        ("Breast Cancer", load_breast_cancer)]

    for ds_name, loader in datasets:
        data = loader()
        X = np.asarray(data.data, dtype=np.float64)
        y = np.asarray(data.target, dtype=int)

        print(f"\n\n=========================== Dataset: {ds_name} ===========================")
        results = evaluate_models(X, y, seed=42, n_splits=args.splits)
        _print_results(results)

        if args.smoothing:
            smoothing_results = evaluate_smoothing(X, y, seed=42, n_splits=args.splits)
            _print_smoothing(smoothing_results)

        if args.grid:
            grid_results = evaluate_grid(X, y, seed=42, n_splits=args.splits)
            _print_grid(grid_results, top_k=5)


if __name__ == "__main__":
    main()