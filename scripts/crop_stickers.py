import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

# Reuse the grid position from capture.py so the two always match
from capture import COLORS, GRID_X, GRID_Y, GRID_SIZE

CELL = GRID_SIZE // 3   # size of one sticker square (60 px)
MARGIN = 12             # trim this much off each side to avoid the black borders
OUT_SIZE = 32           # final sticker image size (32x32)

RAW_DIR = Path("data/raw") # directory for the full size images.
OUT_DIR = Path("data/stickers") # output directory
DEFAULT_LABELS_FILE = Path("data/sticker_labels.csv")


def load_labels(path):#loads labesl from csv file and returns the dict of a photo
    """Load a CSV with one row per mixed face: photo,c0,c1,...,c8."""
    if not path.exists(): 
        return {}

    valid_labels = set(COLORS) # create a set of valid colors to check against
    labels = {}
    with path.open(newline="", encoding="utf-8") as handle: # open file and read it
        reader = csv.DictReader(handle)
        required = ["photo"] + [f"c{i}" for i in range(9)] 
        if reader.fieldnames is None:
            raise ValueError(f"{path} is empty")

        missing = [name for name in required if name not in reader.fieldnames] 
        if missing:
            raise ValueError(
                f"{path} is missing columns: {', '.join(missing)}"
            )

        for line_number, row in enumerate(reader, start=2): # process each label
            photo = row["photo"].strip()
            if not photo:
                continue

            sticker_labels = [row[f"c{i}"].strip().lower() for i in range(9)]
            invalid = sorted(set(sticker_labels) - valid_labels)
            if invalid:
                raise ValueError(
                    f"{path}:{line_number} has unknown color(s): "
                    f"{', '.join(invalid)}"
                )
            labels[photo] = sticker_labels

    return labels


def crop_cells(img): # crops image into 9 squares and create them as a list of images.
    """Cut one cube-face photo into 9 sticker images."""
    crops = []
    for row in range(3):
        for col in range(3):
            x0 = GRID_X + col * CELL + MARGIN
            y0 = GRID_Y + row * CELL + MARGIN
            x1 = GRID_X + (col + 1) * CELL - MARGIN
            y1 = GRID_Y + (row + 1) * CELL - MARGIN
            crop = img[y0:y1, x0:x1]
            crops.append(cv2.resize(crop, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA))
    return crops


def make_preview(crops, cols=20): # allows for user to see verification before submitting.
    """Tile crops into one big image so you can eyeball them."""
    crops = crops[:200]
    blank = np.zeros_like(crops[0])
    while len(crops) % cols:
        crops.append(blank)
    rows = [cv2.hconcat(crops[i:i + cols]) for i in range(0, len(crops), cols)]
    grid = cv2.vconcat(rows)
    return cv2.resize(grid, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--labels",
        type=Path,
        default=DEFAULT_LABELS_FILE,
        help="optional per-sticker CSV (default: data/sticker_labels.csv)",
    )
    args = parser.parse_args()
    labels_by_photo = load_labels(args.labels)

    crops_by_color = {color: [] for color in COLORS}
    for source_color in [*COLORS, "mixed"]:
        photos = sorted((RAW_DIR / source_color).glob("*.jpg"))
        for photo in photos:
            img = cv2.imread(str(photo))
            if img is None:
                print(f"  skipping unreadable file {photo}")
                continue
            sticker_labels = labels_by_photo.get(photo.name)
            if sticker_labels is None:
                if source_color == "mixed":
                    raise ValueError(
                        f"Mixed face {photo} has no row in {args.labels}"
                    )
                sticker_labels = [source_color] * 9

            for i, (crop, sticker_label) in enumerate(
                zip(crop_cells(img), sticker_labels)
            ):
                sticker_dir = OUT_DIR / sticker_label
                sticker_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(
                    str(sticker_dir / f"{photo.stem}_{i}.png"),
                    crop,
                )
                crops_by_color[sticker_label].append(crop)

        print(f"{source_color:7s}: {len(photos)} photos")

    for color, crops in crops_by_color.items():
        if crops:
            cv2.imwrite(
                str(OUT_DIR / f"preview_{color}.png"),
                make_preview(crops),
            )
        print(f"{color:7s}: {len(crops)} stickers")


if __name__ == "__main__":
    main()