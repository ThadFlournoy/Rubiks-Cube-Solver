import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import serial

COLORS = ["white", "yellow", "red", "orange", "green", "blue"]

# The 3x3 grid you line the cube up in (pixels, on the 320x240 image).
# We'll reuse these numbers later to crop out each sticker.
GRID_SIZE = 180
GRID_X = (320 - GRID_SIZE) // 2
GRID_Y = (240 - GRID_SIZE) // 2

DEFAULT_LABELS_FILE = Path("data/sticker_labels.csv")
LABEL_COLUMNS = ["photo"] + [f"c{i}" for i in range(9)]


def grab_frame(ser):
    """Ask the board for one photo and return the JPEG bytes."""
    ser.reset_input_buffer()
    ser.write(b"c")

    # Wait for the "IMG <size>" header line
    while True:
        line = ser.readline()
        if not line:
            raise TimeoutError("No response from board")
        if line.startswith(b"IMG "):
            size = int(line.split()[1])
            break

    # Read exactly that many bytes
    data = bytearray()
    while len(data) < size:
        chunk = ser.read(size - len(data))
        if not chunk:
            raise TimeoutError("Image was cut off")
        data += chunk
    return bytes(data)


def draw_grid(img):
    step = GRID_SIZE // 3
    for i in range(4):
        x = GRID_X + i * step
        y = GRID_Y + i * step
        cv2.line(img, (x, GRID_Y), (x, GRID_Y + GRID_SIZE), (0, 255, 0), 1)
        cv2.line(img, (GRID_X, y), (GRID_X + GRID_SIZE, y), (0, 255, 0), 1)


def prompt_sticker_labels():
    choices = ", ".join(COLORS)
    while True:
        entered = input(
            "Enter sticker colors top-left to bottom-right "
            f"(9 colors: {choices}): "
        )
        labels = entered.replace(",", " ").lower().split()
        if len(labels) == 9 and all(label in COLORS for label in labels):
            return labels
        print("Please enter exactly 9 valid colors.")


def append_sticker_labels(path, photo_name, labels):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", newline="", encoding="utf-8") as handle:
        handle.seek(0)
        first_row = next(csv.reader(handle), None)
        if first_row is not None and first_row != LABEL_COLUMNS:
            raise ValueError(
                f"{path} must start with: {','.join(LABEL_COLUMNS)}"
            )
        handle.seek(0, 2)
        writer = csv.writer(handle)
        if first_row is None:
            writer.writerow(LABEL_COLUMNS)
        writer.writerow([photo_name] + labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True, help="e.g. COM5 or /dev/cu.usbmodem1101")
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--color", choices=COLORS, help="capture a solved face")
    destination.add_argument(
        "--mixed",
        action="store_true",
        help="capture a mixed face and label its nine stickers",
    )
    parser.add_argument("--out", default="data/raw")
    parser.add_argument(
        "--labels",
        type=Path,
        default=DEFAULT_LABELS_FILE,
        help="CSV to append per-sticker labels to in mixed mode",
    )
    args = parser.parse_args()

    face_type = "mixed" if args.mixed else args.color
    out_dir = Path(args.out) / face_type
    out_dir.mkdir(parents=True, exist_ok=True)

    ser = serial.Serial(args.port, 115200, timeout=3)
    time.sleep(1)
    saved = len(list(out_dir.glob("*.jpg")))
    print(f"Shooting {face_type}. SPACE = save, Q = quit. ({saved} already saved)")

    while True:
        jpeg = grab_frame(ser)
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue

        preview = img.copy()
        draw_grid(preview)
        cv2.putText(preview, f"{face_type}: {saved}", (5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imshow("capture", cv2.resize(preview, (640, 480)))

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            timestamp = int(time.time() * 1000)
            path = out_dir / f"{face_type}_{timestamp}.jpg"
            sticker_labels = prompt_sticker_labels() if args.mixed else None
            path.write_bytes(jpeg)   # save the original, without the grid drawn on
            if sticker_labels is not None:
                append_sticker_labels(args.labels, path.name, sticker_labels)
            saved += 1
            print(f"saved {path}")
            if sticker_labels is not None:
                print(f"labels appended to {args.labels}")
        elif key == ord("q"):
            break

    ser.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()