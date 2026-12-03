from __future__ import annotations

import shutil
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (
    CLASSES,
    CLEANED_ROOT,
    CLASS_TO_ID,
    OUTPUT_DIR,
    SOURCE_ROOT,
    ensure_directories,
    image_digest,
    image_files,
    inspect_image,
    write_csv,
)


def main() -> None:
    ensure_directories()
    manifest: list[dict[str, object]] = []
    seen_hashes: set[str] = set()
    selected_per_class = defaultdict(int)

    for label in CLASSES:
        destination = CLEANED_ROOT / label
        destination.mkdir(parents=True, exist_ok=True)
        candidates = []
        for source in image_files(SOURCE_ROOT / label / "raw"):
            valid, _, _ = inspect_image(source)
            if not valid:
                manifest.append({"class": label, "source": str(source), "status": "excluded", "reason": "unreadable"})
                continue
            digest = image_digest(source)
            if digest in seen_hashes:
                manifest.append({"class": label, "source": str(source), "status": "excluded", "reason": "duplicate"})
                continue
            seen_hashes.add(digest)
            candidates.append((source, digest))

        for source, digest in candidates[:100]:
            target = destination / f"{CLASS_TO_ID[label]:02d}_{source.name}"
            shutil.copy2(source, target)
            selected_per_class[label] += 1
            manifest.append(
                {
                    "class": label,
                    "source": str(source.relative_to(SOURCE_ROOT)),
                    "target": str(target.relative_to(CLEANED_ROOT)),
                    "status": "selected",
                    "reason": "first 100 deterministic readable non-duplicate files",
                    "sha256": digest,
                }
            )
        for source, _ in candidates[100:]:
            manifest.append({"class": label, "source": str(source.relative_to(SOURCE_ROOT)), "status": "excluded", "reason": "balanced sample cap"})

    if set(selected_per_class) != set(CLASSES) or min(selected_per_class.values()) < 100:
        raise RuntimeError(f"Unable to select 100 images per class: {dict(selected_per_class)}")
    write_csv(
        OUTPUT_DIR / "cleaning_manifest.csv",
        manifest,
        ["class", "source", "target", "status", "reason", "sha256"],
    )
    print(f"Selected {sum(selected_per_class.values())} images: {dict(selected_per_class)}")


if __name__ == "__main__":
    main()
