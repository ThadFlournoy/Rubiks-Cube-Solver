from pathlib import Path

import cv2
import numpy as np

# Reuse the grid position from capture.py so the two always match
from capture import COLORS, GRID_X, GRID_Y, GRID_SIZE

CELL = GRID_SIZE // 3   # size of one sticker square (60 px)
MARGIN = 12             # trim this much off each side to avoid the black borders
OUT_SIZE = 32           # final sticker image size (32x32)

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/stickers")


def crop_cells(img):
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


def make_preview(crops, cols=20):
    """Tile crops into one big image so you can eyeball them."""
    crops = crops[:200]
    blank = np.zeros_like(crops[0])
    while len(crops) % cols:
        crops.append(blank)
    rows = [cv2.hconcat(crops[i:i + cols]) for i in range(0, len(crops), cols)]
    grid = cv2.vconcat(rows)
    return cv2.resize(grid, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)


def main():
    for color in COLORS:
        photos = sorted((RAW_DIR / color).glob("*.jpg"))
        out = OUT_DIR / color
        out.mkdir(parents=True, exist_ok=True)

        all_crops = []
        for photo in photos:
            img = cv2.imread(str(photo))
            if img is None:
                print(f"  skipping unreadable file {photo}")
                continue
            for i, crop in enumerate(crop_cells(img)):
                cv2.imwrite(str(out / f"{photo.stem}_{i}.png"), crop)
                all_crops.append(crop)

        if all_crops:
            cv2.imwrite(str(OUT_DIR / f"preview_{color}.png"), make_preview(all_crops))
        print(f"{color:7s}: {len(photos)} photos -> {len(all_crops)} stickers")


if __name__ == "__main__":
    main()