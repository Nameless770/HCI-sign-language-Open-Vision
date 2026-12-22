"""Live webcam sign language interpreter. Run train.py first."""
import pickle
import time
from collections import Counter, deque

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from hands import MODEL_PATH, ensure_model, expression, features, model_input
from ui import draw

# --- Settings: change these to trade speed against accuracy ---
SMOOTH_FRAMES = 3       # average the probabilities over recent frames
MIN_CONFIDENCE = 0.6    # ignore unsure predictions
SURE_CONFIDENCE = 0.8   # a letter this clear needs only the fast hold
FAST_HOLD = 0.1         # seconds, once the hand stops moving
SLOW_HOLD = 0.5         # seconds, for doubtful letters and whole words
MOVING = 0.07           # hand shape change per frame that counts as moving

# --- Setup: load the trained model, start the hand tracker, open the webcam ---
with open("model.pkl", "rb") as f:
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
held_since = moved_at = seen_at = 0.0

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
        feats = features(points, result.handedness[0][0].category_name)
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
    else:
        recent.clear()

    # 4. Allow the same sign again after it has gone (for double letters)
    if now - seen_at > 0.25:    # typed sign really gone, not one missed frame
        typed = None            # allow it again

    # 5. Type the sign once it has been held long enough:
    #    a short wait if it is clear and the hand is still, a longer one if not
    if current != held:
        held, held_since = current, now
    if current:
        sure = len(current) == 1 and confidence >= SURE_CONFIDENCE
        hold = FAST_HOLD if sure and now - moved_at >= FAST_HOLD else SLOW_HOLD
        progress = min((now - held_since) / hold, 1.0)
        if progress == 1 and current != typed:
            text += current if len(current) == 1 else f" {current} "   # letter or expression
            typed, seen_at = current, now

    # 6. Draw the window (see ui.py)
    typed_now = current is not None and current == typed
    cv2.imshow("Open Vision", draw(frame, points, current, confidence, progress, typed_now, text))

    # 7. Keyboard: q or Esc = quit, Space = space, Backspace = delete, c = clear
    key = cv2.waitKey(1) & 0xFF
    if key in (27, ord("q")):
        break
    if key == ord(" "):
        text += " "
    elif key == 8:
        text = text[:-1]
    elif key == ord("c"):
        text = ""

print("Final text:", text)
