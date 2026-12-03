from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CLASSES, SOURCE_ROOT, OUTPUT_DIR, ensure_directories, image_files, inspect_image, write_csv, write_json


def main() -> None:
    ensure_directories()
    rows: list[dict[str, object]] = []
    summary: dict[str, object] = {"source_root": str(SOURCE_ROOT), "classes": {}}

    for label in CLASSES:
        files = image_files(SOURCE_ROOT / label / "raw")
        formats = Counter()
        dimensions = Counter()
        readable = 0
        unreadable: list[str] = []
        for path in files:
            valid, size, image_format = inspect_image(path)
            if not valid:
                unreadable.append(str(path.relative_to(SOURCE_ROOT)))
                continue
            readable += 1
            formats[image_format.lower()] += 1
            dimensions[f"{size[0]}x{size[1]}"] += 1
            rows.append(
                {
                    "class": label,
                    "relative_path": str(path.relative_to(SOURCE_ROOT)),
                    "extension": path.suffix.lower(),
                    "format": image_format.lower(),
                    "width": size[0],
                    "height": size[1],
                }
            )
        summary["classes"][label] = {
            "records": len(files),
            "readable_records": readable,
            "unreadable_records": len(unreadable),
            "formats": dict(formats),
            "unique_dimensions": len(dimensions),
            "most_common_dimensions": dimensions.most_common(10),
            "unreadable": unreadable,
        }

    summary["total_records"] = sum(item["records"] for item in summary["classes"].values())
    summary["total_readable_records"] = sum(
        item["readable_records"] for item in summary["classes"].values()
    )
    write_json(OUTPUT_DIR / "dataset_summary.json", summary)
    write_csv(
        OUTPUT_DIR / "dataset_inventory.csv",
        rows,
        ["class", "relative_path", "extension", "format", "width", "height"],
    )
    print(f"Analysed {summary['total_records']} records; {summary['total_readable_records']} are readable.")


if __name__ == "__main__":
    main()
