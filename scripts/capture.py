import argparse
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True, help="e.g. COM5 or /dev/cu.usbmodem1101")
    parser.add_argument("--color", required=True, choices=COLORS)
    parser.add_argument("--out", default="data/raw")
    args = parser.parse_args()

    out_dir = Path(args.out) / args.color
    out_dir.mkdir(parents=True, exist_ok=True)

    ser = serial.Serial(args.port, 115200, timeout=3)
    time.sleep(1)
    saved = len(list(out_dir.glob("*.jpg")))
    print(f"Shooting {args.color}. SPACE = save, Q = quit. ({saved} already saved)")

    while True:
        jpeg = grab_frame(ser)
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue

        preview = img.copy()
        draw_grid(preview)
        cv2.putText(preview, f"{args.color}: {saved}", (5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imshow("capture", cv2.resize(preview, (640, 480)))

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            path = out_dir / f"{args.color}_{int(time.time() * 1000)}.jpg"
            path.write_bytes(jpeg)   # save the original, without the grid drawn on
            saved += 1
            print(f"saved {path}")
        elif key == ord("q"):
            break

    ser.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()