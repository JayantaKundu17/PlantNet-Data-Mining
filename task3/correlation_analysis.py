from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CLASSES, FEATURES_CSV, OUTPUT_DIR, PROCESSED_CSV, SEED, ensure_directories


CORRELATION_THRESHOLD = 0.95


def main() -> None:
    ensure_directories()
    frame = pd.read_csv(FEATURES_CSV)
    feature_names = [column for column in frame.columns if column not in ("class", "path")]
    indices = np.arange(len(frame))
    train_indices, remainder = train_test_split(
        indices, test_size=0.30, stratify=frame["class"], random_state=SEED
    )
    validation_indices, test_indices = train_test_split(
        remainder, test_size=0.50, stratify=frame.iloc[remainder]["class"], random_state=SEED
    )
    train_features = frame.iloc[train_indices][feature_names]
    correlations = train_features.corr().abs()
    upper = correlations.where(np.triu(np.ones(correlations.shape), k=1).astype(bool))
    removed = [column for column in upper.columns if any(upper[column] > CORRELATION_THRESHOLD)]
    kept = [column for column in feature_names if column not in removed]

    plt.figure(figsize=(12, 10))
    sns.heatmap(correlations, cmap="vlag", center=0, xticklabels=False, yticklabels=False)
    plt.title("Absolute feature correlation (training split)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=180)
    plt.close()

    scaler = StandardScaler()
    transformed = np.empty((len(frame), len(kept)))
    transformed[train_indices] = scaler.fit_transform(frame.iloc[train_indices][kept])
    transformed[validation_indices] = scaler.transform(frame.iloc[validation_indices][kept])
    transformed[test_indices] = scaler.transform(frame.iloc[test_indices][kept])
    output = pd.DataFrame(transformed, columns=kept)
    output.insert(0, "path", frame["path"])
    output.insert(0, "class", frame["class"])
    split = np.full(len(frame), "test", dtype=object)
    split[train_indices] = "train"
    split[validation_indices] = "validation"
    output.insert(2, "split", split)
    output.to_csv(PROCESSED_CSV, index=False)
    (OUTPUT_DIR / "preprocessing_summary.json").write_text(
        json.dumps(
            {
                "correlation_threshold": CORRELATION_THRESHOLD,
                "input_features": len(feature_names),
                "removed_features": removed,
                "retained_features": len(kept),
                "split_sizes": {"train": len(train_indices), "validation": len(validation_indices), "test": len(test_indices)},
                "normalization": "StandardScaler fitted on training split only",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Retained {len(kept)} of {len(feature_names)} features; wrote {PROCESSED_CSV}.")


if __name__ == "__main__":
    main()
