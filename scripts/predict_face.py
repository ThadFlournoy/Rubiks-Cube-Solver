
import argparse
import time
import cv2
import numpy as np
import serial
import tensorflow as tf

from capture import grab_frame, draw_grid, COLORS
from crop_stickers import crop_cells

MODEL_PATH = "training/colors/out/color_model.keras"

# OpenCV uses BGR color ordering.
DISPLAY_COLORS = {
    "white": (255, 255, 255),
    "yellow": (0, 255, 255),
    "red": (0, 0, 255),
    "orange": (0, 140, 255),
    "green": (0, 200, 0),
    "blue": (255, 0, 0),
}


def predict_face(model, image): # predicts the color of each sticker on the cube face using the trained model
    crops = crop_cells(image)

    images = np.array([
        cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        for crop in crops
    ], dtype=np.float32)

    # The trained model already handles normalization.
    probabilities = model.predict(images, verbose=0)

    predictions = []

    for scores in probabilities:
        index = np.argmax(scores)
        predictions.append(
            (COLORS[index], float(scores[index]))
        )

    return predictions


def display_results(predictions): # displays the predicted colors and their confidence levels in a grid format
    canvas = np.zeros((390, 360, 3), dtype=np.uint8)

    print("\nPredicted cube face:")

    for i, (color, confidence) in enumerate(predictions):
        row, col = divmod(i, 3)

        x = col * 120
        y = row * 120

        cv2.rectangle(
            canvas,
            (x + 4, y + 4),
            (x + 116, y + 116),
            DISPLAY_COLORS[color],
            -1
        )

        text_color = (
            (0, 0, 0)
            if color in ["white", "yellow", "orange"]
            else (255, 255, 255)
        )

        cv2.putText(
            canvas, color.upper(),
            (x + 10, y + 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, text_color, 2
        )

        cv2.putText(
            canvas, f"{confidence:.1%}",
            (x + 10, y + 82),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65, text_color, 2
        )

        print(f"Sticker {i + 1}: {color:7s} {confidence:.2%}")

    average = np.mean([p[1] for p in predictions])

    cv2.putText(
        canvas,
        f"Mean confidence: {average:.1%}",
        (10, 382),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55, (255, 255, 255), 1
    )

    cv2.imshow("Predicted Face", canvas)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True)
    args = parser.parse_args()

    print("Loading trained CNN...")
    model = tf.keras.models.load_model(
        MODEL_PATH, compile=False
    )

    print("Connecting to ESP32-S3...")
    ser = serial.Serial(args.port, 115200, timeout=3)
    time.sleep(2)

    print("SPACE = analyze face")
    print("Q = quit")

    try:
        while True:
            jpeg = grab_frame(ser)

            image = cv2.imdecode(
                np.frombuffer(jpeg, np.uint8),
                cv2.IMREAD_COLOR
            )

            if image is None:
                continue

            preview = image.copy()
            draw_grid(preview)

            cv2.putText(
                preview,
                "SPACE: Analyze | Q: Quit",
                (5, 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4, (0, 255, 0), 1
            )

            cv2.imshow(
                "Camera",
                cv2.resize(preview, (640, 480))
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord(" "):
                predictions = predict_face(model, image)
                display_results(predictions)

            elif key == ord("q"):
                break

    finally:
        ser.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
