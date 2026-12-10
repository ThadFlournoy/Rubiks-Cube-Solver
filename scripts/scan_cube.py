import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import cv2
import kociemba
import numpy as np
import serial
import tensorflow as tf

from capture import COLORS, draw_grid
from predict import MODEL_PATH, annotate_face, decode_frame, predict_face
# a lot of this is hardcoded because the scan is guided and the orientation is fixed.

FACE_STEPS = [
    ("F", ["Choose any face as FRONT and align it inside the grid.",
           "Choose a top face; keep the cube upright."]),
    ("R", ["Turn the whole cube 90 degrees LEFT to bring its right face forward.",
           "Keep the same top face pointing up; do not turn any layers."]),
    ("B", ["Turn the whole cube another 90 degrees LEFT.",
           "Keep the same top face pointing up; do not turn any layers."]),
    ("L", ["Turn the whole cube another 90 degrees LEFT.",
           "Keep the same top face pointing up; do not turn any layers."]),
    ("U", ["Turn the whole cube 90 degrees LEFT to return to the starting FRONT.",
           "Tilt the TOP face toward the camera; keep its BACK edge at the grid top."]),
    ("D", ["Return to the starting FRONT with the cube upright.",
           "Tilt the BOTTOM face toward the camera; keep its FRONT edge at the grid top."]),
]
WINDOW_NAME = "Rubik's Cube Guided Scan"
KOCIEMBA_FACE_ORDER = ("U", "R", "F", "D", "L", "B")
FACE_NET_POSITIONS = {
    "U": (2, 0),
    "L": (1, 1),
    "F": (2, 1),
    "R": (3, 1),
    "B": (4, 1),
    "D": (2, 2),
}
FACE_NAMES = {
    "U": "TOP",
    "R": "RIGHT",
    "F": "FRONT",
    "D": "BOTTOM",
    "L": "LEFT",
    "B": "BACK",
}
STICKER_BGR = {
    "white": (225, 225, 225),
    "yellow": (0, 220, 255),
    "red": (40, 40, 225),
    "orange": (0, 135, 255),
    "green": (45, 175, 45),
    "blue": (220, 100, 25),
}
MOVE_WINDOW = "Rubik's Cube Solution"


def build_facelet_string(faces):
    """Convert mirrored camera grids into Kociemba's URFDLB facelet order."""
    missing_faces = [face for face in KOCIEMBA_FACE_ORDER if face not in faces]
    if missing_faces:
        raise ValueError(f"Scan is missing faces: {', '.join(missing_faces)}")

    center_colors = {}
    for face in KOCIEMBA_FACE_ORDER:
        stickers = faces[face].get("stickers", [])
        if len(stickers) != 9:
            raise ValueError(f"Face {face} must contain exactly 9 stickers")
        if any(color not in COLORS for color in stickers):
            raise ValueError(f"Face {face} contains an unknown sticker color")
        center = stickers[4]
        if faces[face].get("center_color", center) != center:
            raise ValueError(f"Face {face} center_color does not match its center sticker")
        center_colors[face] = center

    if len(set(center_colors.values())) != 6:
        raise ValueError(
            "The six face centers must have different colors. "
            "Review the center predictions and recapture any incorrect faces."
        )

    color_to_face = {color: face for face, color in center_colors.items()}
    facelets = "".join(
        color_to_face[color]
        for face in KOCIEMBA_FACE_ORDER
        for color in camera_grid_to_face_view(faces[face]["stickers"])
    )
    counts = {face: facelets.count(face) for face in KOCIEMBA_FACE_ORDER}
    if any(count != 9 for count in counts.values()):
        raise ValueError(
            "Each center color must appear exactly 9 times; "
            + ", ".join(f"{face}={count}" for face, count in counts.items())
        )
    return facelets


def camera_grid_to_face_view(stickers):
    """Unmirror camera-order stickers into the face-on orientation used by Kociemba."""
    if len(stickers) != 9:
        raise ValueError("A face grid must contain exactly 9 stickers")
    return [
        color
        for row in range(3)
        for color in reversed(stickers[row * 3:row * 3 + 3])
    ]


def draw_face_guide(target_face):
    guide = np.zeros((128, 640, 3), dtype=np.uint8)
    if target_face in ("U", "D"):
        action = f"TILT {target_face} FACE TOWARD CAMERA"
    elif target_face == "F":
        action = "START: FRONT FACE FACES CAMERA"
    else:
        action = f"TURN WHOLE CUBE UNTIL {target_face} FACES CAMERA"
    cv2.putText(
        guide, "TURN GUIDE", (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1,
        cv2.LINE_AA,
    )
    cv2.putText(
        guide, action, (16, 58),
        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 230, 180), 1,
        cv2.LINE_AA,
    )
    cv2.putText(
        guide, "Keep the layers fixed; move the whole cube.", (16, 88),
        cv2.FONT_HERSHEY_SIMPLEX, 0.43, (190, 190, 190), 1,
        cv2.LINE_AA,
    )

    cell_size = 34
    origin_x = 440
    origin_y = 9
    for face, (net_col, net_row) in FACE_NET_POSITIONS.items():
        x = origin_x + net_col * cell_size
        y = origin_y + net_row * cell_size
        selected = face == target_face
        color = (0, 170, 255) if selected else (65, 75, 85)
        thickness = -1
        cv2.rectangle(
            guide, (x, y), (x + cell_size - 3, y + cell_size - 3),
            color, thickness,
        )
        border = (0, 255, 255) if selected else (160, 160, 160)
        cv2.rectangle(
            guide, (x, y), (x + cell_size - 3, y + cell_size - 3),
            border, 2,
        )
        cv2.putText(
            guide, face, (x + 10, y + 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65,
            (0, 0, 0) if selected else (255, 255, 255), 2,
            cv2.LINE_AA,
        )

    return guide


def show_instructions(image, title, instructions, footer, guide_face=None):
    preview = image.copy()
    draw_grid(preview)
    preview = cv2.resize(preview, (640, 480))

    panel_height = max(150, 68 + 28 * len(instructions))
    panel = np.zeros((panel_height, 640, 3), dtype=np.uint8)
    cv2.putText(
        panel, title, (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2,
        cv2.LINE_AA,
    )
    for index, line in enumerate(instructions):
        cv2.putText(
            panel, line, (16, 68 + index * 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 220, 200), 1,
            cv2.LINE_AA,
        )

    footer_panel = np.zeros((40, 640, 3), dtype=np.uint8)
    cv2.putText(
        footer_panel, footer, (16, 27),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
        cv2.LINE_AA,
    )
    sections = [panel, preview]
    if guide_face is not None:
        sections.append(draw_face_guide(guide_face))
    sections.append(footer_panel)
    return cv2.vconcat(sections)


def save_scan(path, faces, model_path, complete, facelets=None, solution=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    scan = {
        "schema_version": 1,
        "status": "complete" if complete else "in_progress",
        "model": str(model_path),
        "face_order": [face for face, _ in FACE_STEPS],
        "faces": faces,
    }
    if facelets is not None:
        scan["facelets_urfdlb"] = facelets
    if solution is not None:
        scan["solution"] = solution
    path.write_text(json.dumps(scan, indent=2) + "\n", encoding="utf-8")


def print_face(face, colors):
    print(f"\n{face} face (top-left to bottom-right):")
    face_view = camera_grid_to_face_view(colors)
    for row in range(3):
        start = row * 3
        print(" ".join(face_view[start:start + 3]))


def parse_move(move):
    if not move or move[0] not in KOCIEMBA_FACE_ORDER:
        raise ValueError(f"Invalid Kociemba move: {move!r}")

    face = move[0]
    suffix = move[1:]
    if suffix not in ("", "'", "2"):
        raise ValueError(f"Invalid Kociemba move: {move!r}")

    clockwise = suffix != "'"
    quarter_turns = 2 if suffix == "2" else 1
    direction = "clockwise" if clockwise else "counter-clockwise"
    if suffix == "2":
        description = "half-turn (180 degrees; either direction)"
    else:
        description = f"quarter-turn (90 degrees {direction})"
    return face, clockwise, quarter_turns, description


def draw_move_frame(move, move_number, total_moves, faces, progress):
    face, clockwise, quarter_turns, description = parse_move(move)
    canvas = np.zeros((570, 640, 3), dtype=np.uint8)
    cv2.putText(
        canvas, f"MOVE {move_number} OF {total_moves}: {move}",
        (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2,
        cv2.LINE_AA,
    )
    direction = "CLOCKWISE" if clockwise else "COUNTER-CLOCKWISE"
    cv2.putText(
        canvas, f"Turn the {FACE_NAMES[face]} face {direction}",
        (24, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (150, 230, 170), 2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas, f"{description}, viewed straight-on from the {FACE_NAMES[face]} face",
        (24, 116), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (205, 205, 205), 1,
        cv2.LINE_AA,
    )

    center_x, center_y = 320, 340
    cell_size = 56
    face_left = center_x - 1.5 * cell_size
    face_top = center_y - 1.5 * cell_size
    face_stickers = camera_grid_to_face_view(faces[face]["stickers"])
    for row in range(3):
        for col in range(3):
            index = row * 3 + col
            x = int(face_left + col * cell_size)
            y = int(face_top + row * cell_size)
            color = STICKER_BGR.get(face_stickers[index], (100, 100, 100))
            cv2.rectangle(
                canvas,
                (x, y),
                (x + cell_size - 3, y + cell_size - 3),
                color,
                -1,
            )
            cv2.rectangle(
                canvas,
                (x, y),
                (x + cell_size - 3, y + cell_size - 3),
                (245, 245, 245),
                2,
            )

    start_angle = -np.pi / 2
    sign = 1 if clockwise else -1
    end_angle = start_angle + sign * (np.pi / 2) * quarter_turns * progress
    angles = np.linspace(start_angle, end_angle, max(2, int(40 * progress) + 2))
    radius = 125
    points = np.array([
        (
            int(center_x + radius * np.cos(angle)),
            int(center_y + radius * np.sin(angle)),
        )
        for angle in angles
    ], dtype=np.int32)
    if len(points) > 1:
        cv2.polylines(canvas, [points], False, (0, 255, 255), 5, cv2.LINE_AA)
        end_x, end_y = points[-1]
        tangent = end_angle + sign * np.pi / 2
        arrow_length = 22
        for spread in (-0.55, 0.55):
            arrow_angle = tangent + np.pi + spread
            arrow_end = (
                int(end_x + arrow_length * np.cos(arrow_angle)),
                int(end_y + arrow_length * np.sin(arrow_angle)),
            )
            cv2.line(
                canvas, (end_x, end_y), arrow_end,
                (0, 255, 255), 5, cv2.LINE_AA,
            )

    if move.endswith("2"):
        cue = "Half turn: continue until the arrow reaches the bottom."
    else:
        cue = "Follow the arrow around the face once."
    cv2.putText(
        canvas, cue, (24, 500), cv2.FONT_HERSHEY_SIMPLEX,
        0.48, (220, 220, 220), 1, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, "Turn only this layer | SPACE: done/next | R: replay | Q: quit",
        (24, 540), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1,
        cv2.LINE_AA,
    )
    return canvas


def animate_move(move, move_number, total_moves, faces):
    frame_count = 22
    for frame_index in range(1, frame_count + 1):
        frame = draw_move_frame(
            move,
            move_number,
            total_moves,
            faces,
            frame_index / frame_count,
        )
        cv2.imshow(MOVE_WINDOW, frame)
        key = cv2.waitKey(28) & 0xFF
        if key == ord("q"):
            return False
    return True


def walk_solution(solution, faces):
    moves = solution.split()
    if not moves:
        print("Cube is already solved.")
        return True

    cv2.namedWindow(MOVE_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(MOVE_WINDOW, 640, 570)
    intro = np.zeros((300, 640, 3), dtype=np.uint8)
    intro_lines = [
        "Solution walkthrough",
        "Restore the scan's starting orientation:",
        "original FRONT (F) toward you, original TOP (U) up.",
        "Keep that orientation. Turn only the named face layer.",
        "Clockwise/counter-clockwise is viewed straight-on at that face.",
        "",
        "Press SPACE to start, or Q to quit.",
    ]
    for index, line in enumerate(intro_lines):
        cv2.putText(
            intro, line, (24, 42 + index * 36),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
            (255, 255, 255) if index == 0 else (200, 220, 200),
            1, cv2.LINE_AA,
        )
    cv2.imshow(MOVE_WINDOW, intro)
    while True:
        key = cv2.waitKey(0) & 0xFF
        if key == ord("q"):
            cv2.destroyWindow(MOVE_WINDOW)
            return False
        if key == ord(" "):
            break

    for move_number, move in enumerate(moves, start=1):
        while True:
            if not animate_move(move, move_number, len(moves), faces):
                cv2.destroyWindow(MOVE_WINDOW)
                return False
            while True:
                key = cv2.waitKey(0) & 0xFF
                if key == ord("q"):
                    cv2.destroyWindow(MOVE_WINDOW)
                    return False
                if key == ord("r"):
                    break
                if key == ord(" "):
                    break
            if key == ord(" "):
                break

    cv2.destroyWindow(MOVE_WINDOW)
    print("Solution walkthrough complete.")
    return True


def run_scan(connection, model, output_path, model_path):
    faces = {}
    total = len(FACE_STEPS)
    for step_index, (face, instructions) in enumerate(FACE_STEPS, start=1):
        title = f"Face {step_index}/{total}: {face}"
        print(f"\n{title}")
        for line in instructions:
            print(f"  {line}")

        while True:
            image = decode_frame(connection)
            screen = show_instructions(
                image,
                title,
                instructions,
                "Align face in grid | SPACE: capture | Q: save and quit",
                guide_face=face,
            )
            cv2.imshow(WINDOW_NAME, screen)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                save_scan(output_path, faces, model_path, complete=False)
                print(f"\nPartial scan saved to {output_path}")
                return False
            if key != ord(" "):
                continue

            colors, raw_confidences = predict_face(model, image)
            confidences = [float(value) for value in raw_confidences]
            print_face(face, colors)
            face_view_colors = camera_grid_to_face_view(colors)
            face_view_image = cv2.flip(image, 1)
            review = show_instructions(
                annotate_face(
                    face_view_image,
                    face_view_colors,
                    show_confidence=False,
                ),
                f"Review face {step_index}/{total}: {face}",
                [
                    "Unmirrored colors (left-to-right):",
                    " ".join(face_view_colors[:3]),
                    " ".join(face_view_colors[3:6]),
                    " ".join(face_view_colors[6:9]),
                ],
                "SPACE: accept face | R: retake | Q: save and quit",
            )
            cv2.imshow(WINDOW_NAME, review)

            while True:
                key = cv2.waitKey(0) & 0xFF
                if key == ord("q"):
                    save_scan(output_path, faces, model_path, complete=False)
                    print(f"\nPartial scan saved to {output_path}")
                    return False
                if key == ord("r"):
                    break
                if key == ord(" "):
                    faces[face] = {
                        "stickers": colors,
                        "confidence": confidences,
                        "center_color": colors[4],
                    }
                    save_scan(output_path, faces, model_path, complete=False)
                    print(f"Accepted {face} face; progress saved to {output_path}")
                    break

            if key == ord(" "):
                break

    save_scan(output_path, faces, model_path, complete=True)
    print(f"\nAll six faces captured. Scan saved to {output_path}")
    print("Center colors:")
    print(" ".join(f"{face}={faces[face]['center_color']}" for face, _ in FACE_STEPS))
    try:
        facelets = build_facelet_string(faces)
        solution = kociemba.solve(facelets)
    except (ValueError, RuntimeError) as error:
        save_scan(output_path, faces, model_path, complete=True)
        print(f"\nCould not solve this scan: {error}")
        print("Review the face predictions and recapture any incorrect faces.")
        return False

    save_scan(
        output_path,
        faces,
        model_path,
        complete=True,
        facelets=facelets,
        solution=solution,
    )
    print(f"\nKociemba facelets (URFDLB): {facelets}")
    print(f"Solution: {solution or '(already solved)'}")
    print("Moves are standard Singmaster notation; apostrophe means counter-clockwise.")
    print(f"Updated scan with solution: {output_path}")
    walk_solution(solution, faces)
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Guided six-face Rubik's Cube color scan."
    )
    parser.add_argument("--port", required=True, help="camera serial port, e.g. /dev/cu.usbmodem1101")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--output", type=Path, help="JSON scan output path")
    args = parser.parse_args()

    if not args.model.is_file():
        raise FileNotFoundError(
            f"Model not found: {args.model}. Train it first with "
            "'python3 training/colors/train.py'."
        )

    output_path = args.output or Path("data/scans") / (
        f"scan_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    model = tf.keras.models.load_model(args.model)

    try:
        with serial.Serial(args.port, 115200, timeout=3) as connection:
            time.sleep(1)
            print("Keep the cube's layers fixed while scanning; rotate the whole cube.")
            run_scan(connection, model, output_path, args.model)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
