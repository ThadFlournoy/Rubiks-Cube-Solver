# Rubik's Cube Solver

The ESP32-S3 camera sends cube-face photos to the laptop over USB. A trained color model classifies each sticker, and a PC app computes the solution and walks you through it with voice commands.

**Team:** Thad Flournoy, Nick Paslay, Noah Hamlet, Jake Crawford

## Repo layout

```
firmware/
  camera_capture/        # PlatformIO project: sends camera photos to the laptop over USB
scripts/
  capture.py             # live camera preview + save photos of cube faces
  crop_stickers.py       # cuts each photo into 9 sticker images
  predict.py             # predicts the 9 sticker colors in a photo or live camera frame
  scan_cube.py           # guided six-face scan with turn instructions
training/
  colors/
    train.py             # trains the sticker color classifier
data/
  raw/<color>/           # cube face photos (committed to git)
  stickers/<color>/      # generated sticker crops (NOT committed — regenerate with crop_stickers.py)
```

---

## Setup

### 1. Clone and set up Python

Requires **Python 3.9–3.12** (TensorFlow doesn't support 3.13 yet).

```bash
git clone https://github.com/ThadFlournoy/Rubiks-Cube-Solver.git
cd Rubiks-Cube-Solver

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set up the firmware (PlatformIO)

1. make sure **PlatformIO IDE** extension is installed.
2. In VS Code: PlatformIO Home → **Open Project** → select `firmware/camera_capture`.
   (Open that folder itself, not the repo root. PlatformIO needs `platformio.ini` at the top level.)
3. Plug in the board with a USB-C **data** cable.
4. Click **Upload** (→) in the bottom bar.
5. Open the Serial Monitor. You should see `READY`. Typing `c` prints `IMG <number>` followed by garbage characters (the JPEG data), which means the camera works.

**Upload fails / no port?** Unplug, hold the **B (BOOT)** button, plug back in, release, then upload again.

> Tip: keep two VS Code windows open, one on `firmware/camera_capture` for PlatformIO and one on the repo root for Python and git.

---

## Collecting training data

Use a **solved** cube. Each face is a single color, so every photo is labeled automatically.

1. **Close the PlatformIO Serial Monitor.** Only one program can use the port at a time.
2. Find the board's port:
   - Mac: `ls /dev/cu.usbmodem*`
   - Windows: Device Manager → Ports, or `pio device list`
3. From the repo root:
   ```bash
   python3 scripts/capture.py --port /dev/cu.usbmodem101 --color red
   ```
4. Line the face up inside the green 3×3 grid and press **SPACE** to save. Press **Q** to quit.
5. Repeat for `white yellow red orange green blue`.

**Aim for variety, not just volume:** different rooms, lighting (window, ceiling light, desk lamp, dim), distances, slight tilts, and different cubes.

Photos are saved to `data/raw/<color>/` with timestamp filenames, so teammates' photos never collide. Commit them:

```bash
git add data/raw data/sticker_labels.csv
git commit -m "Add <your name>'s photos"
git push
```

### Capture mixed-face photos

Close the PlatformIO Serial Monitor first. Find the camera's actual serial port:

```bash
python3 -m serial.tools.list_ports -v
```

Then, from the repository root, run the mixed capture command using that full port
path (the example below is a placeholder; replace it with the path from the command
above):

```bash
python3 scripts/capture.py --port /dev/cu.usbmodemXXXX --mixed
```

Press **SPACE** to capture. In the terminal, enter the nine sticker colors in
top-left-to-bottom-right order, separated by spaces or commas, for example:

```text
white red green yellow blue orange red white yellow
```

The photo is saved under `data/raw/mixed/`, and its labels are appended to
`data/sticker_labels.csv`. Press **Q** in the preview to quit. This mode handles
mixed faces directly; it does not save them under a single-color folder.

---

## Preparing the data

Cut every photo into 9 sticker crops (32×32 px):

```bash
rm -rf data/stickers                # clear old crops first
python3 scripts/crop_stickers.py
```

Then open `data/stickers/preview_<color>.png` and check that every square is a solid patch of that color.

### Training with mixed or imperfect faces

Solved faces remain the default: all nine stickers are labeled with the color
directory they came from. Mixed-face captures are saved separately in
`data/raw/mixed/` and receive per-sticker labels during capture.

The capture command creates rows in `data/sticker_labels.csv` automatically. If
labeling a photo manually, use one row per face:

```csv
photo,c0,c1,c2,c3,c4,c5,c6,c7,c8
red_1796430859524.jpg,white,red,green,yellow,blue,orange,red,white,yellow
```

Each `c0`–`c8` label corresponds to the 3×3 grid from top-left to bottom-right. Use
`white`, `yellow`, `red`, `orange`, `green`, or `blue`. The photo filename must match
the file under `data/raw/mixed/` (or another raw color folder for a manually labeled
photo).

After capturing and labeling, run this from the repository root to regenerate the
sticker crops (including mixed-face labels) and train the model:

```bash
python3 scripts/crop_stickers.py && python3 training/colors/train.py
```

The first command applies the labels in `data/sticker_labels.csv`; the second
trains on all crops in `data/stickers/`. The trained model is written to
`training/colors/out/color_model.keras`.

The crop script validates every label and writes each crop into
`data/stickers/<actual-sticker-color>/`. It errors if it finds an unlabeled photo in
`data/raw/mixed/`. Keep the face aligned with the green grid in capture mode so each
crop matches the corresponding label.

---

## Training the color model

```bash
python training/colors/train.py
```

This prints per-color accuracy and a confusion matrix, and saves the model to `training/colors/out/` (not committed). The training uses a fixed random seed, so the same data gives the same result for everyone.

Watch the **red ↔ orange** cells in the confusion matrix. That's the hardest pair.

## Predicting a cube face

Train the model first. With the camera connected and the PlatformIO Serial Monitor
closed, run prediction directly from one camera frame:

```bash
python3 scripts/predict.py --port /dev/cu.usbmodem101
```

Replace the example port with the board's actual serial port. The script prints a
live preview with the alignment grid. Press **SPACE** to capture and classify the
face; press **Q** to quit. The prediction and confidence scores appear in the
terminal and over the captured face. To save that annotated image, add
`--output predictions/face.png`.

You can also classify a previously captured 320×240 face photo:

```bash
python3 scripts/predict.py --image data/raw/mixed/mixed_123.jpg --show
```

The model defaults to `training/colors/out/color_model.keras`. Use `--model PATH` to
load a different trained model. Predictions run on the laptop; the camera board
only captures and sends the image.

## Guided cube scan

To scan all six faces with on-screen placement and turning instructions, close the
PlatformIO Serial Monitor and run this from the repository root using the camera's
actual port:

```bash
python3 scripts/scan_cube.py --port /dev/cu.usbmodemXXXX
```

Choose any face as the starting **F** (front) face and keep the cube's layers fixed.
Align each face with the green 3×3 grid. Press **SPACE** to capture, review the
predicted color names shown in corrected, unmirrored left-to-right order on the
face and as a 3×3 text grid, then press
**SPACE** to accept or **R** to rescan that face. Confidence percentages are kept
in the scan JSON for diagnostics but are not shown on the review screen. Follow the
on-screen directions to rotate the whole cube between faces; press **Q** to save
progress and quit. The live screen also shows a face-map with the next face
highlighted: turn the whole cube until that side faces the camera, or tilt the
highlighted U/D face toward the camera for the top/bottom steps.

After all six faces are accepted, their centers are used to map the predicted
colors into Kociemba's `URFDLB` facelet format. Because this camera mirrors the
cube horizontally, each captured row is flipped left-to-right for the Kociemba
facelet string; the original camera-order predictions remain in the scan JSON for
review. The scan is validated and solved;
the facelet string, predictions, confidence scores, and move sequence are saved
as JSON under `data/scans/`. Invalid scans (for example, duplicate center colors
or impossible sticker counts) are not solved; review the face predictions and
recapture incorrect faces.

The solution uses standard Singmaster notation: `R` means turn the right face
clockwise as viewed from that face, and `R'` means counter-clockwise. The solver
opens an animated move walkthrough after solving. Restore the cube's original
scan orientation (original **F** facing you, original **U** on top), then follow
the highlighted face and arrow. Perform that single layer turn on the real cube;
press **SPACE** when done to continue, **R** to replay the animation, or **Q** to
quit the walkthrough. A `2` move animates a half-turn.

Run the face-order and camera-mirror conversion regression tests with:

```bash
python3 -m unittest discover -s tests -v
```

---