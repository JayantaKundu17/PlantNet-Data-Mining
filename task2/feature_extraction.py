from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PIL import Image
from skimage.color import rgb2hsv, rgb2gray
from skimage.feature import hog, local_binary_pattern

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CLASSES, CLEANED_ROOT, FEATURES_CSV, ensure_directories, image_files, write_csv


IMAGE_SIZE = (128, 128)
HISTOGRAM_BINS = 16


def histogram(values: np.ndarray, bins: int = HISTOGRAM_BINS) -> list[float]:
    result, _ = np.histogram(values, bins=bins, range=(0.0, 1.0))
    return (result / max(values.size, 1)).astype(float).tolist()


def extract_features(path) -> list[float]:
    with Image.open(path) as source:
        image = np.asarray(source.convert("RGB").resize(IMAGE_SIZE), dtype=np.float32) / 255.0
    hsv = rgb2hsv(image)
    gray = rgb2gray(image)
    values = []
    for channel in range(3):
        values.extend(histogram(image[:, :, channel]))
    for channel in range(3):
        values.extend(histogram(hsv[:, :, channel]))
    lbp = local_binary_pattern((gray * 255).astype(np.uint8), 8, 1, method="uniform")
    lbp_hist, _ = np.histogram(lbp, bins=np.arange(0, 11), range=(0, 10))
    values.extend((lbp_hist / lbp.size).astype(float).tolist())
    values.extend(
        hog(
            gray,
            orientations=9,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
        ).astype(float).tolist()
    )
    return values


def main() -> None:
    ensure_directories()
    rows = []
    feature_names = []
    for prefix, family_size in (("rgb_hist", 48), ("hsv_hist", 48), ("lbp", 10)):
        feature_names.extend(f"{prefix}_{index:03d}" for index in range(family_size))
    feature_names.extend(f"hog_{index:04d}" for index in range(1764))

    for label in CLASSES:
        for path in image_files(CLEANED_ROOT / label):
            values = extract_features(path)
            row = {"class": label, "path": str(path.relative_to(CLEANED_ROOT))}
            row.update(dict(zip(feature_names, values, strict=True)))
            rows.append(row)
    write_csv(FEATURES_CSV, rows, ["class", "path", *feature_names])
    print(f"Extracted {len(rows)} rows and {len(feature_names)} numerical features.")


if __name__ == "__main__":
    main()
