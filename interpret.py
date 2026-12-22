"""Live webcam sign language interpreter. Run train.py first."""
import pickle
import time
from collections import Counter, deque

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from hands import MODEL_PATH, ensure_model, expression, features, model_input

SMOOTH_FRAMES = 5       # majority vote over recent frames
MIN_CONFIDENCE = 0.6    # ignore unsure predictions
HOLD_SECONDS = 0.6      # hold a sign this long to type it (under 1 s with smoothing)
FONT = cv2.FONT_HERSHEY_SIMPLEX

with open("model.pkl", "rb") as f:
    model = pickle.load(f)
ensure_model()
tracker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO))
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Could not open webcam.")

recent = deque(maxlen=SMOOTH_FRAMES)
text, held, held_since, typed = "", None, 0.0, False
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    now = time.perf_counter()   # monotonic() is too coarse on Windows for MediaPipe
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    result = tracker.detect_for_video(image, int(now * 1000))

    current = None
    if result.hand_landmarks:
        points = [(p.x * w, p.y * h) for p in result.hand_landmarks[0]]
        for x, y in points:
            cv2.circle(frame, (int(x), int(y)), 4, (0, 140, 255), -1)
        feats = features(points, result.handedness[0][0].category_name)
        word = expression(feats)
        probs = dict(zip(model.classes_, model.predict_proba(model_input([feats]))[0]))
        if word:
            probs[word] = 1.0
        best = word or max(probs, key=probs.get)
        recent.append(best if probs[best] >= MIN_CONFIDENCE else None)  # None = unsure
        sign, votes = Counter(recent).most_common(1)[0]
        if votes > len(recent) // 2:
            current = sign
    else:
        recent.clear()

    # type a sign once it has been held steady
    if current != held:
        held, held_since, typed = current, now, False
    elif current and not typed and now - held_since >= HOLD_SECONDS:
        text += current if len(current) == 1 else f" {current} "   # letter or expression
        typed = True

    if current:
        progress = min((now - held_since) / HOLD_SECONDS, 1.0)
        cv2.putText(frame, f"{current} ({probs.get(current, 0):.0%})", (10, 50), FONT, 1.5, (0, 255, 0), 3)
        cv2.rectangle(frame, (10, 65), (10 + int(200 * progress), 75), (0, 255, 0), -1)
    cv2.rectangle(frame, (0, h - 50), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, text[-40:] + "_", (10, h - 15), FONT, 1, (255, 255, 255), 2)
    cv2.imshow("Sign Interpreter  (space, backspace, c=clear, q=quit)", frame)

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
