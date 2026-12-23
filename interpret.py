"""Open Vision: live sign language interpreter, live test and dashboard in one window.
Run train.py first."""
import pickle
import time
from collections import Counter, deque

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from dashboard import HERE, App, LiveTest
from hands import MODEL_PATH, ensure_model, expression, features, model_input
from movement import PATHS, STARTS, Movement
from ui import TEST_KEYS, TYPING_KEYS, draw

# --- Settings: change these to trade speed against accuracy ---
SMOOTH_FRAMES = 3       # average the probabilities over recent frames
MIN_CONFIDENCE = 0.6    # ignore unsure predictions
SURE_CONFIDENCE = 0.8   # a letter this clear needs only the fast hold
FAST_HOLD = 0.1         # seconds, once the hand stops moving
SLOW_HOLD = 0.5         # seconds, for doubtful letters and whole words
MOVING = 0.07           # hand shape change per frame that counts as moving

# --- Setup: load the trained model, start the hand tracker, open the webcam ---
with open(HERE / "model.pkl", "rb") as f:
    model = pickle.load(f)
ensure_model()
tracker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO))
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Could not open webcam.")

# --- Memory: what the program remembers between frames ---
recent = deque(maxlen=SMOOTH_FRAMES)
text, held, typed, last_feats = "", None, None, 0
held_since = moved_at = seen_at = hand_at = 0.0
movement = Movement()   # follows the fingertip for J and Z
drawn = None            # the J or Z just drawn, until the hand is lowered
before = None           # the still letter typed last by the hand in the picture
test = None             # the live test, while one is running
app = App()             # opens the window

# --- Main loop: runs once for every camera frame ---
while True:
    # 1. Take a picture, mirror it, and let MediaPipe look for a hand
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    now = time.perf_counter()   # monotonic() is too coarse on Windows for MediaPipe
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    result = tracker.detect_for_video(image, int(now * 1000))

    # 2. Resize the picture for display
    frame = cv2.resize(frame, None, fx=600 / len(frame), fy=600 / len(frame))    # 600 px high
    h, w = frame.shape[:2]

    # 3. Guess the sign: gesture rules first, otherwise the Random Forest,
    #    then average the last few frames so one bad frame does not matter
    current, points, confidence, progress = None, None, 0.0, 0.0
    if result.hand_landmarks:
        points = [(p.x * w, p.y * h) for p in result.hand_landmarks[0]]
        side = result.handedness[0][0].category_name
        feats = features(points, side)
        if abs(feats - last_feats).max() > MOVING:
            moved_at = now
        last_feats = feats
        word = expression(feats)
        recent.append({word: 1.0} if word else
                      dict(zip(model.classes_, model.predict_proba(model_input([feats]))[0])))
        best, total = sum(map(Counter, recent), Counter()).most_common(1)[0]
        confidence = total / SMOOTH_FRAMES
        if best == typed:
            seen_at = now
        if confidence >= MIN_CONFIDENCE:
            current = best

        # J and Z: compare the path of the fingertip once it stops moving
        if not drawn:
            sign, score = movement.update(points, side, now)
            if sign and score >= MIN_CONFIDENCE:
                drawn, drawn_score = sign, score
                if test:
                    test.answer(sign, score, now)
                else:       # the hand was still before it moved: J replaces I, Z replaces D
                    text = (text[:-1] if before and before in STARTS[sign] else text) + sign
        if drawn:
            current, confidence, typed, seen_at = drawn, drawn_score, drawn, now
        elif movement.moving:
            current = None
        hand_at = now
    else:
        recent.clear()
        if now - hand_at > 0.25:    # hand really gone, not one missed frame
            movement.reset()
            drawn = before = None

    # 4. Allow the same sign again after it has gone (for double letters)
    if now - seen_at > 0.25:    # typed sign really gone, not one missed frame
        typed = None            # allow it again
    if test:
        test.update(bool(points), now)

    # 5. Type the sign once it has been held long enough:
    #    a short wait if it is clear and the hand is still, a longer one if not
    if current != held:
        held, held_since = current, now
    if current:
        sure = len(current) == 1 and confidence >= SURE_CONFIDENCE
        hold = FAST_HOLD if sure and now - moved_at >= FAST_HOLD else SLOW_HOLD
        progress = min((now - held_since) / hold, 1.0)
        if progress == 1 and current != typed:
            if test:
                if current not in STARTS.get(test.asked, ""):   # J and Z begin with a still hand
                    test.answer(current, confidence, now)
            else:
                text += current if len(current) == 1 else f" {current} "   # letter or expression
            typed, seen_at, before = current, now, current

    # 6. Draw the picture (see ui.py) and send it to the window
    typed_now = current is not None and current == typed
    app.show(draw(frame, points, current, confidence, progress, typed_now,
                  test.prompt() if test else text, TEST_KEYS if test else TYPING_KEYS, movement.trail))

    # 7. Keys and buttons: q = quit, Space = space, Backspace = delete, c = clear, t = live test.
    #    During the test, Space skips a letter and q finishes the test
    key = app.key()
    if test:
        if key == " ":
            test.answer("", 0.0, now)
        if key == "q" or test.done:
            app.finished = test.count > 0
            test = app.test = None
    elif key == "t":
        test = app.test = LiveTest([*model.classes_, *PATHS])
    elif key == " ":
        text += " "
    elif key == "Backspace":
        text = text[:-1]
    elif key == "c":
        text = ""
    elif key == "q":
        break
    if app.closed:
        break

cap.release()
app.close()
print("Final text:", text)
