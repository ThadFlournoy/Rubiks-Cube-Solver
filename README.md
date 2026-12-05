# Rubik's Cube Solver

The ESP32-S3 camera reads the cube's faces, a small ML model on the board classifies each sticker's color, and a PC app computes the solution and walks you through it with voice commands.

**Team:** Thad Flournoy, Nick Paslay, Noah Hamlet, Jake Crawford

## Repo layout

```
firmware/
  camera_capture/        # PlatformIO project: sends camera photos to the laptop over USB
scripts/
  capture.py             # live camera preview + save photos of cube faces
  crop_stickers.py       # cuts each photo into 9 sticker images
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
git add data/raw
git commit -m "Add <your name>'s photos"
git push
```

---

## Preparing the data

Cut every photo into 9 sticker crops (32×32 px):

```bash
rm -rf data/stickers                # clear old crops first
python3 scripts/crop_stickers.py
```

Then open `data/stickers/preview_<color>.png` and check that every square is a solid patch of that color.

---

## Training the color model

```bash
python training/colors/train.py
```

This prints per-color accuracy and a confusion matrix, and saves the model to `training/colors/out/` (not committed). The training uses a fixed random seed, so the same data gives the same result for everyone.

Watch the **red ↔ orange** cells in the confusion matrix. That's the hardest pair.

---