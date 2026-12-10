import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import serial
import tensorflow as tf

from capture import COLORS, GRID_SIZE, GRID_X, GRID_Y, draw_grid, grab_frame
from crop_stickers import crop_cells

MODEL_PATH = Path("training/colors/out/color_model.keras")
FRAME_WIDTH = 320
FRAME_HEIGHT = 240


def load_frame(image_path, port): # loads frame from image on desired port
    if image_path is not None:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        return image

    raise ValueError("A serial frame must be captured with capture_and_predict")


def decode_frame(connection):# decodes the frame from the serial connection and returns it as an image.
    image = cv2.imdecode(
        np.frombuffer(grab_frame(connection), np.uint8),
        cv2.IMREAD_COLOR,
    )
    if image is None:
        raise ValueError("Camera returned an unreadable image")
    return image


def predict_face(model, image): # predicts the color of each sticker on the cube face using the trained model
    if image is None:
        raise ValueError("Camera returned an unreadable image")
    if image.shape[:2] != (FRAME_HEIGHT, FRAME_WIDTH):
        raise ValueError(
            f"Expected a {FRAME_WIDTH}x{FRAME_HEIGHT} image aligned to the "
            f"capture grid, got {image.shape[1]}x{image.shape[0]}"
        )

    crops = crop_cells(image)
    inputs = np.array(
        [cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) for crop in crops],
        dtype=np.float32,
    )
    probabilities = model.predict(inputs, verbose=0)
    class_ids = probabilities.argmax(axis=1)
    return [COLORS[index] for index in class_ids], probabilities.max(axis=1)


def annotate_face(image, colors, confidences=None, show_confidence=True): # annotates the image with the predicted colors and their confidence levels.
    result = image.copy()
    cell_size = GRID_SIZE // 3

    for row in range(3):
        for col in range(3):
            index = row * 3 + col
            x = GRID_X + col * cell_size + cell_size // 2
            y = GRID_Y + row * cell_size + cell_size // 2
            text = colors[index]
            if show_confidence and confidences is not None:
                text = f"{text} {confidences[index]:.0%}"
            font_scale = 0.38 if show_confidence else 0.48
            cv2.putText(
                result, text, (x - 35, y),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 3,
                cv2.LINE_AA,
            )
            cv2.putText(
                result, text, (x - 35, y),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1,
                cv2.LINE_AA,
            )

    return result


def print_prediction(colors, confidences): # prints the predicted colors and their confidence levels in a grid format
    print("Predicted face (top-left to bottom-right):")
    for row in range(3):
        start = row * 3
        print(" ".join(colors[start:start + 3]))
    print("\nConfidence:")
    for row in range(3):
        start = row * 3
        print(" ".join(f"{confidence:.0%}" for confidence in confidences[start:start + 3]))


def capture_and_predict(model, port, output_path):# captures an image from the camera, predicts the colors of the stickers on the cube face, and optionally saves an annotated image with the predictions.
    try:
        with serial.Serial(port, 115200, timeout=3) as connection:
            time.sleep(1)
            print("Live preview: press SPACE to capture and predict, Q to quit.")
            while True:
                image = decode_frame(connection)
                preview = image.copy()
                draw_grid(preview)
                cv2.imshow(
                    "Cube face prediction",
                    cv2.resize(preview, (640, 480)),
                )
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key != ord(" "):
                    continue

                colors, confidences = predict_face(model, image)
                print_prediction(colors, confidences)
                annotated = annotate_face(image, colors, confidences)
                if output_path is not None:
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(output_path), annotated):
                        raise OSError(
                            f"Could not write annotated image: {output_path}"
                        )
                    print(f"Annotated image saved to {output_path}")

                cv2.imshow(
                    "Cube face prediction",
                    cv2.resize(annotated, (640, 480)),
                )
                key = cv2.waitKey(0) & 0xFF
                if key == ord("q"):
                    break
    finally:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Predict the nine sticker colors in a cube-face image."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="predict from a saved 320x240 photo")
    source.add_argument("--port", help="capture one image from the camera serial port")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--output", type=Path, help="save an annotated prediction image")
    parser.add_argument(
        "--show",
        action="store_true",
        help="show image-file predictions (serial mode always shows a live preview)",
    )
    args = parser.parse_args()

    if not args.model.is_file():
        raise FileNotFoundError(
            f"Model not found: {args.model}. Train it first with "
            "'python3 training/colors/train.py'."
        )

    model = tf.keras.models.load_model(args.model)
    if args.port is not None:
        capture_and_predict(model, args.port, args.output)
        return

    image = load_frame(args.image, args.port)
    colors, confidences = predict_face(model, image)

    print_prediction(colors, confidences)

    annotated = annotate_face(image, colors, confidences)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.output), annotated):
            raise OSError(f"Could not write annotated image: {args.output}")
        print(f"\nAnnotated image saved to {args.output}")
    if args.show:
        cv2.imshow("Cube face prediction", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
