"""Reproduce all experiments for the L1/L2 regularization study."""

from __future__ import annotations

import csv
import json
import platform
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
from scipy.stats import t
from sklearn.datasets import load_breast_cancer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoCV, LinearRegression, LogisticRegression, RidgeCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    mean_squared_error,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, KFold, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
SEED = 20261113


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def mean_ci(values: list[float]) -> tuple[float, float, float, float]:
    x = np.asarray(values, dtype=float)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    half = float(t.ppf(0.975, len(x) - 1) * sd / np.sqrt(len(x)))
    return mean, sd, mean - half, mean + half


def ar1_covariance(size: int, rho: float) -> np.ndarray:
    indices = np.arange(size)
    return rho ** np.abs(indices[:, None] - indices[None, :])


def run_linear_experiment(repetitions: int = 30) -> tuple[list[dict], list[dict]]:
    """Independent simulations: sparsity x correlation x irrelevant features."""
    alpha_grid = np.logspace(-5, 4, 50)
    rows: list[dict] = []
    for structure in ("sparse", "dense"):
        for rho in (0.0, 0.9):
            for additional_features in (0, 90):
                p = 10 + additional_features
                covariance = ar1_covariance(p, rho)
                beta = np.zeros(p)
                if structure == "sparse":
                    beta[:5] = [1.5, -1.25, 1.0, -0.75, 0.5]
                else:
                    beta[:] = np.linspace(1.2, 0.2, p)
                beta *= np.sqrt(3.0 / (beta @ covariance @ beta))  # signal-to-noise ratio = 3

                for repetition in range(repetitions):
                    rng = np.random.default_rng(SEED + 10000 * (structure == "dense") + 1000 * int(rho * 10) + 100 * additional_features + repetition)
                    x_train = rng.multivariate_normal(np.zeros(p), covariance, size=200)
                    x_test = rng.multivariate_normal(np.zeros(p), covariance, size=2000)
                    y_train = x_train @ beta + rng.normal(size=len(x_train))
                    y_test = x_test @ beta + rng.normal(size=len(x_test))
                    inner = KFold(n_splits=5, shuffle=True, random_state=SEED + repetition)
                    models = {
                        "OLS": make_pipeline(StandardScaler(), LinearRegression()),
                        "L1": make_pipeline(StandardScaler(), LassoCV(alphas=alpha_grid, cv=inner, max_iter=20000, tol=1e-5, n_jobs=1)),
                        "L2": make_pipeline(StandardScaler(), RidgeCV(alphas=alpha_grid, cv=inner, scoring="neg_root_mean_squared_error")),
                    }
                    for model_name, model in models.items():
                        model.fit(x_train, y_train)
                        prediction = model.predict(x_test)
                        raw_coefficients = model[-1].coef_ / model[0].scale_
                        selected_parameter = float(model[-1].alpha_) if hasattr(model[-1], "alpha_") else ""
                        selected = np.abs(raw_coefficients) > 1e-7
                        true_support = beta != 0
                        tp = int(np.sum(selected & true_support))
                        fp = int(np.sum(selected & ~true_support))
                        rows.append(
                            {
                                "structure": structure,
                                "rho": rho,
                                "feature_count": p,
                                "repetition": repetition + 1,
                                "model": model_name,
                                "selected_alpha": selected_parameter,
                                "rmse": mean_squared_error(y_test, prediction) ** 0.5,
                                "r2": r2_score(y_test, prediction),
                                "coefficient_rmse": mean_squared_error(beta, raw_coefficients) ** 0.5,
                                "selected_features": int(selected.sum()),
                                "support_precision": tp / max(tp + fp, 1),
                                "support_recall": tp / int(true_support.sum()),
                            }
                        )
    expected = 2 * 2 * 2 * repetitions * 3
    assert len(rows) == expected and all(np.isfinite(row["rmse"]) for row in rows)

    summary: list[dict] = []
    for structure in ("sparse", "dense"):
        for rho in (0.0, 0.9):
            for feature_count in (10, 100):
                for model in ("OLS", "L1", "L2"):
                    subset = [r for r in rows if r["structure"] == structure and r["rho"] == rho and r["feature_count"] == feature_count and r["model"] == model]
                    rmse_mean, rmse_sd, rmse_low, rmse_high = mean_ci([r["rmse"] for r in subset])
                    summary.append(
                        {
                            "structure": structure,
                            "rho": rho,
                            "feature_count": feature_count,
                            "model": model,
                            "rmse_mean": rmse_mean,
                            "rmse_sd": rmse_sd,
                            "rmse_ci_low": rmse_low,
                            "rmse_ci_high": rmse_high,
                            "r2_mean": np.mean([r["r2"] for r in subset]),
                            "coefficient_rmse_mean": np.mean([r["coefficient_rmse"] for r in subset]),
                            "selected_features_mean": np.mean([r["selected_features"] for r in subset]),
                            "support_precision_mean": np.mean([r["support_precision"] for r in subset]),
                            "support_recall_mean": np.mean([r["support_recall"] for r in subset]),
                        }
                    )
    return rows, summary


def run_logistic_experiment(repeats: int = 5) -> tuple[list[dict], list[dict], list[dict]]:
    data = load_breast_cancer()
    x = data.data
    y = (data.target == 0).astype(int)  # malignant is the positive class
    assert x.shape == (569, 30) and y.sum() == 212 and np.isfinite(x).all()

    c_grid = np.logspace(-3, 2, 11)
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=SEED)
    rows: list[dict] = []
    l1_masks: list[np.ndarray] = []
    for fold, (train, test) in enumerate(outer.split(x, y)):
        assert not set(train) & set(test)
        inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + fold + 1)
        for model_name, penalty in (("Без штрафа", None), ("L1", "l1"), ("L2", "l2")):
            solver = "lbfgs" if penalty is None else "saga"
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    penalty=penalty,
                    solver=solver,
                    max_iter=20000,
                    tol=1e-4,
                    random_state=SEED + fold,
                ),
            )
            selected_c: float | str = ""
            if penalty is not None:
                search = GridSearchCV(
                    model,
                    {"logisticregression__C": c_grid},
                    scoring="roc_auc",
                    cv=inner,
                    n_jobs=1,
                    error_score="raise",
                )
                search.fit(x[train], y[train])
                model = search.best_estimator_
                selected_c = float(search.best_params_["logisticregression__C"])
            else:
                model.fit(x[train], y[train])

            assert model[0].n_samples_seen_ == len(train)
            assert np.allclose(model[0].mean_, x[train].mean(axis=0))
            probability = model.predict_proba(x[test])[:, 1]
            prediction = probability >= 0.5
            coefficients = model[-1].coef_[0]
            mask = np.abs(coefficients) > 1e-7
            if model_name == "L1":
                l1_masks.append(mask)
            rows.append(
                {
                    "fold": fold + 1,
                    "repeat": fold // 5 + 1,
                    "model": model_name,
                    "C": selected_c,
                    "roc_auc": roc_auc_score(y[test], probability),
                    "pr_auc": average_precision_score(y[test], probability),
                    "accuracy": accuracy_score(y[test], prediction),
                    "balanced_accuracy": balanced_accuracy_score(y[test], prediction),
                    "sensitivity": recall_score(y[test], prediction),
                    "specificity": recall_score(y[test], prediction, pos_label=0),
                    "selected_features": int(mask.sum()),
                }
            )
        print(f"Finished logistic fold {fold + 1}/{5 * repeats}", flush=True)

    assert len(rows) == 5 * repeats * 3 and len(l1_masks) == 5 * repeats
    summary: list[dict] = []
    metrics = ("roc_auc", "pr_auc", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "selected_features")
    for model_name in ("Без штрафа", "L1", "L2"):
        subset = [r for r in rows if r["model"] == model_name]
        record: dict = {"model": model_name}
        for metric in metrics:
            values = [float(r[metric]) for r in subset]
            record[f"{metric}_mean"] = np.mean(values)
            record[f"{metric}_sd"] = np.std(values, ddof=1)
        record["selected_features_min"] = min(r["selected_features"] for r in subset)
        record["selected_features_max"] = max(r["selected_features"] for r in subset)
        summary.append(record)

    mask_array = np.asarray(l1_masks)
    frequencies = mask_array.mean(axis=0)
    stability = [
        {"feature": feature, "selection_frequency": float(frequency), "selected_folds": int(mask_array[:, index].sum())}
        for index, (feature, frequency) in enumerate(zip(data.feature_names, frequencies))
    ]
    jaccards = []
    for first, second in combinations(mask_array, 2):
        union = np.sum(first | second)
        jaccards.append(np.sum(first & second) / union if union else 1.0)
    for item in summary:
        if item["model"] == "L1":
            item["selection_jaccard_mean"] = float(np.mean(jaccards))
            item["always_selected"] = int(np.sum(frequencies == 1))
            item["never_selected"] = int(np.sum(frequencies == 0))
    return rows, summary, stability


def plot_linear(summary: list[dict]) -> None:
    labels = ["p=10\nρ=0", "p=100\nρ=0", "p=10\nρ=0,9", "p=100\nρ=0,9"]
    conditions = [(0.0, 10), (0.0, 100), (0.9, 10), (0.9, 100)]
    colors = {"OLS": "#8c8c8c", "L1": "#2f6f9f", "L2": "#d17c2f"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True, layout="constrained")
    for axis, structure in zip(axes, ("sparse", "dense")):
        x = np.arange(len(conditions))
        for offset, model in zip((-0.24, 0.0, 0.24), ("OLS", "L1", "L2")):
            subset = [next(r for r in summary if r["structure"] == structure and r["rho"] == rho and r["feature_count"] == feature_count and r["model"] == model) for rho, feature_count in conditions]
            means = [r["rmse_mean"] for r in subset]
            errors = [[r["rmse_mean"] - r["rmse_ci_low"] for r in subset], [r["rmse_ci_high"] - r["rmse_mean"] for r in subset]]
            axis.errorbar(x + offset, means, yerr=errors, marker="o", capsize=3, linewidth=1.5, color=colors[model], label="МНК" if model == "OLS" else model)
        axis.set_xticks(x, labels)
        axis.set_title("Разреженные коэффициенты" if structure == "sparse" else "Плотные коэффициенты")
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("RMSE на независимой тестовой выборке")
    axes[1].legend(frameon=False, ncol=3, loc="upper left")
    fig.savefig(ROOT / "linear_experiment.png", dpi=220)
    plt.close(fig)


def plot_logistic(rows: list[dict], summary: list[dict], stability: list[dict]) -> None:
    names = ["Без штрафа", "L1", "L2"]
    colors = ["#8c8c8c", "#2f6f9f", "#d17c2f"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), layout="constrained")
    for index, name in enumerate(names):
        subset = [r for r in rows if r["model"] == name]
        jitter = np.linspace(-0.11, 0.11, len(subset))
        axes[0].scatter(index + jitter, [r["roc_auc"] for r in subset], s=14, alpha=0.55, color=colors[index])
        axes[0].plot(index, np.mean([r["roc_auc"] for r in subset]), "k_", markersize=22)
    axes[0].set_xticks(range(3), names)
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("Внешние проверочные блоки")
    axes[0].set_ylim(0.90, 1.005)
    axes[0].grid(axis="y", alpha=0.25)

    feature_means = [next(s for s in summary if s["model"] == name)["selected_features_mean"] for name in names]
    axes[1].bar(range(3), feature_means, color=colors)
    axes[1].set_xticks(range(3), names)
    axes[1].set_ylabel("Ненулевые коэффициенты")
    axes[1].set_title("Среднее число признаков")
    axes[1].grid(axis="y", alpha=0.25)

    ordered = sorted(stability, key=lambda item: item["selection_frequency"])[-8:]
    short_names = {
        "worst smoothness": "макс. гладкость",
        "worst texture": "макс. текстура",
        "worst radius": "макс. радиус",
        "worst symmetry": "макс. симметрия",
        "worst concave points": "макс. вогнутые точки",
        "radius error": "ошибка радиуса",
        "mean concave points": "средние вогнутые точки",
        "worst concavity": "макс. вогнутость",
    }
    axes[2].barh([short_names.get(item["feature"], item["feature"]) for item in ordered], [100 * item["selection_frequency"] for item in ordered], color="#2f6f9f")
    axes[2].set_xlabel("Частота отбора, %")
    axes[2].set_title("Устойчивые признаки L1")
    axes[2].set_xlim(0, 105)
    axes[2].grid(axis="x", alpha=0.25)
    fig.savefig(ROOT / "logistic_experiment.png", dpi=220)
    plt.close(fig)


def main() -> None:
    warnings.filterwarnings("error", category=ConvergenceWarning)
    linear_rows, linear_summary = run_linear_experiment()
    logistic_rows, logistic_summary, stability = run_logistic_experiment()
    save_csv(RESULTS / "linear_raw.csv", linear_rows)
    save_csv(RESULTS / "linear_summary.csv", linear_summary)
    save_csv(RESULTS / "logistic_folds.csv", logistic_rows)
    save_csv(RESULTS / "logistic_summary.csv", logistic_summary)
    save_csv(RESULTS / "l1_feature_stability.csv", stability)
    plot_linear(linear_summary)
    plot_logistic(logistic_rows, logistic_summary, stability)
    metadata = {
        "seed": SEED,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "linear_repetitions": 30,
        "logistic_outer_splits": 5,
        "logistic_outer_repeats": 5,
    }
    (RESULTS / "environment.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"linear": linear_summary, "logistic": logistic_summary, "environment": metadata}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
