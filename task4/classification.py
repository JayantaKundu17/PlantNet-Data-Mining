from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CLASSES, PROCESSED_CSV, ROOT, SEED, ensure_directories


def choose_model(name: str, params: dict):
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=SEED, **params)
    if name == "gaussian_nb":
        return GaussianNB(**params)
    if name == "knn":
        return KNeighborsClassifier(**params)
    raise ValueError(name)


GRIDS = {
    "decision_tree": [{"max_depth": depth, "min_samples_leaf": leaf, "criterion": criterion} for depth in (None, 10, 20, 30) for leaf in (1, 2, 5) for criterion in ("gini", "entropy")],
    "gaussian_nb": [{"var_smoothing": value} for value in (1e-11, 1e-9, 1e-7, 1e-5, 1e-3)],
    "knn": [{"n_neighbors": neighbors, "weights": weights, "p": p} for neighbors in (3, 5, 7, 11) for weights in ("uniform", "distance") for p in (1, 2)],
}


def main() -> None:
    ensure_directories()
    frame = pd.read_csv(PROCESSED_CSV)
    feature_names = [column for column in frame.columns if column not in ("class", "path", "split")]
    train = frame[frame["split"] == "train"]
    validation = frame[frame["split"] == "validation"]
    test = frame[frame["split"] == "test"]
    x_train, y_train = train[feature_names], train["class"]
    x_validation, y_validation = validation[feature_names], validation["class"]
    x_test, y_test = test[feature_names], test["class"]
    results = {}

    for name, grid in GRIDS.items():
        candidates = []
        for params in grid:
            model = choose_model(name, params)
            model.fit(x_train, y_train)
            predictions = model.predict(x_validation)
            candidates.append((accuracy_score(y_validation, predictions), params))
        best_score, best_params = max(candidates, key=lambda item: (item[0], str(item[1])))
        final_model = choose_model(name, best_params)
        final_model.fit(pd.concat([x_train, x_validation]), pd.concat([y_train, y_validation]))
        predictions = final_model.predict(x_test)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, predictions, labels=CLASSES, average="weighted", zero_division=0
        )
        matrix = confusion_matrix(y_test, predictions, labels=CLASSES)
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title(f"{name} test confusion matrix")
        plt.tight_layout()
        plt.savefig(ROOT / "task4" / "results" / f"{name}_confusion_matrix.png", dpi=180)
        plt.close()
        results[name] = {
            "validation_accuracy": best_score,
            "best_parameters": best_params,
            "test_accuracy": accuracy_score(y_test, predictions),
            "test_precision_weighted": precision,
            "test_recall_weighted": recall,
            "test_f1_weighted": f1,
            "classification_report": classification_report(y_test, predictions, labels=CLASSES, output_dict=True, zero_division=0),
        }

    (ROOT / "task4" / "results" / "model_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(json.dumps({name: {key: value for key, value in data.items() if key != "classification_report"} for name, data in results.items()}, indent=2))


if __name__ == "__main__":
    main()
