import numpy as np
from sklearn.datasets import load_wine

from nb_forest.experiments import evaluate_models

def main():
    data = load_wine()
    X = data.data.astype(np.float64)
    y = data.target.astype(int)

    results = evaluate_models(X, y, seed=42, n_splits=5)

    print("\n============================ Results ============================")
    for r in results:
        print(f"{r.name:22s} | acc={r.acc_mean:.4f} | f1={r.f1_mean:.4f} | logloss={r.logloss_mean:.4f}")


if __name__ == "__main__":
    main()