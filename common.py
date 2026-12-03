from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable

from PIL import Image


ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = ROOT.parent / "dataset" / "Raw" / "Raw"
CLASSES = (
    "Tamarind plant",
    "Black pepper plant",
    "Cinnamon plant",
    "Cloves plant",
    "Turmeric plant",
    "Ginger plant",
)
CLASS_TO_ID = {name: index for index, name in enumerate(CLASSES)}
SEED = 11

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
CLEANED_ROOT = DATA_DIR / "cleaned"
FEATURES_CSV = DATA_DIR / "extracted_features.csv"
PROCESSED_CSV = DATA_DIR / "preprocessed_features.csv"


def ensure_directories() -> None:
    for path in (DATA_DIR, OUTPUT_DIR, CLEANED_ROOT, ROOT / "task4" / "results"):
        path.mkdir(parents=True, exist_ok=True)


def image_files(directory: Path) -> list[Path]:
    return sorted(
        (path for path in directory.rglob("*") if path.is_file()),
        key=lambda path: path.as_posix().lower(),
    )


def image_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_image(path: Path) -> tuple[bool, tuple[int, int] | None, str | None]:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return True, image.size, image.format
    except (OSError, ValueError):
        return False, None, None


def write_csv(path: Path, rows: Iterable[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
