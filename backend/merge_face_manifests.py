"""Merge prepared dataset manifests into one CSV with absolute image paths."""

import argparse
import csv
from pathlib import Path


FIELDS = ("path", "label", "group_id", "dataset", "video_id")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", required=True,
                        help="Input manifest.csv; repeat once per prepared dataset")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for manifest_path in args.manifest:
        with manifest_path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if not reader.fieldnames or not set(FIELDS).issubset(reader.fieldnames):
                raise ValueError(f"{manifest_path} is missing required columns: {', '.join(FIELDS)}")
            for row in reader:
                image_path = (manifest_path.parent / row["path"]).resolve()
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)
                rows.append({**row, "path": str(image_path)})
    if not rows:
        raise ValueError("No prepared examples were found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Merged {len(rows)} face crops from {len(args.manifest)} manifests into {args.output}")


if __name__ == "__main__":
    main()
