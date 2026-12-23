# Minimal Sign Language Interpreter

Webcam → MediaPipe hand landmarks (21 points) → Random Forest → text on screen.
J and Z are drawn in the air, so they are recognised by the path of the fingertip instead.

The signs come from ready-made public datasets. **You do not need to record your own hand.**

## Setup (Python 3.9–3.12)

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The hand model (`hand_landmarker.task`, ~8 MB) downloads automatically on first run.

## Use

1. **Train (only once):** `python train.py`
   Learns the 24 letters from `dataset.csv` and saves `model.pkl`. After that it tests itself
   on people left out of training, which takes a few minutes; press `Ctrl+C` to skip the test.
2. **Start the program:** double-click `Start Open Vision.bat`, or `python interpret.py`
   It opens a window with two tabs, **Sign language** and **Dashboard**. Closing the window also
   turns the camera off.
   A clear letter is typed almost at once when your hand stops moving. If the program is less
   sure, or for a whole word, hold the sign for about half a second (the orange ring fills up).
   To type the same letter twice, drop your hand out of view between signs.
   **J:** hold up the little finger (the letter I), draw a J with it, then hold still.
   **Z:** point with the index finger, draw a Z with it, then hold still. Lower your hand after
   either one. The still hand may be typed as I or D first; J or Z then replaces it.
   The timings are constants at the top of `interpret.py`.
   `Space` = space, `Backspace` = delete, `c` = clear, `t` = live test, `q` = quit.

3. **Live test:** press **Start live test**
   Asks for all 26 letters in random order and shows the hand shape to copy. Lower your hand
   between letters. The Dashboard tab then shows which letters worked, how long they took and
   which were mixed up. Answers are saved in `live_test.csv`.

## Expressions

| Hand | Types |
|---|---|
| Open hand, fingers spread, pointing up | HELLO |
| Thumb up | YES |
| Thumb down | NO |
| Thumb, index and little finger out | I LOVE YOU |
| Index and little finger out | ROCK |
| Open hand, fingers pointing sideways | THANK YOU |
| Open hand, fingers pointing down | GOODBYE |
| Three fingers (letter W) pointing sideways | WATER |
| Thumb and little finger out, turned sideways like a phone | CALL ME |

These are simple rules in `expression()` in `hands.py`, so they need no training.

## Notes
- Works for all 26 ASL letters. 24 are still hand shapes, read by the Random Forest. J and Z are
  matched to a drawn path by simple rules in `movement.py`, so they need no training.
- J and Z are experimental. They work with simulated movements, but J was not recognised in the
  first test with a real hand, and Z has not been tried with one yet.
- Left and right hands are mirrored to the same shape, so either hand works.
- Accuracy of the 24 still letters on photos of a person the model never saw: 96% on average (92–100% per person).
  Live use also depends on lighting and camera angle.

## Where the signs come from

`dataset.csv` holds 25,763 samples (person, letter, 42 numbers). It contains hand points only,
no photos. It was made from two public datasets.

| Dataset | Samples used | Licence |
|---|---|---|
| [ASL-HG](https://doi.org/10.17632/j4y5w2c8w9.1), Pranto et al., 2025 ([copy used](https://huggingface.co/datasets/juanjodurillo/asl-hg)) | 23,889 photos of 10 people | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [ASLNow!](https://huggingface.co/datasets/sid220/asl-now-fingerspelling), sid220, 2023 | 1,874 samples of volunteers signing into a camera | MIT |

Changes made: J, Z (photos do not show movement) and the digits were left out, and the photos were turned into hand points.
