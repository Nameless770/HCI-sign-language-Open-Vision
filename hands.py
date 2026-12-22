"""Shared helpers: MediaPipe hand model + feature normalization."""
import os
import urllib.request

import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def features(points, handedness):
    """21 (x, y) points -> 42 numbers, independent of hand position, size and which hand."""
    pts = np.array(points, dtype=np.float32)
    pts -= pts[0]                      # wrist at origin
    if handedness == "Left":
        pts[:, 0] *= -1                # mirror left hand to look like right hand
    return (pts / (np.abs(pts).max() or 1.0)).flatten()


def model_input(feats):
    """(n, 42) features -> (n, 252): adds the distance between every pair of points,
    which separates similar signs such as M, N, S and T."""
    feats = np.asarray(feats, dtype=np.float32)
    pts = feats.reshape(-1, 21, 2)
    a, b = np.triu_indices(21, k=1)
    dist = np.linalg.norm(pts[:, a] - pts[:, b], axis=2)
    palm = np.linalg.norm(pts[:, 9], axis=1, keepdims=True) + 1e-6   # wrist to middle knuckle
    return np.hstack([feats, dist / palm])


def expression(feats):
    """Recognize a whole-hand expression from the 42 features by simple rules, or return None."""
    pts = np.asarray(feats).reshape(21, 2)
    palm = np.linalg.norm(pts[9]) + 1e-6
    reach = np.linalg.norm(pts, axis=1)
    fingers = [bool(reach[tip] > 1.2 * reach[tip - 2]) for tip in (8, 12, 16, 20)]  # straight?
    thumb_out = np.linalg.norm(pts[4] - pts[5]) > 0.6 * palm
    x, y = pts[9]                                       # direction the hand points
    down = y > abs(x)
    side = not down and abs(x) > -1.5 * y               # stricter upwards: letters may lean
    if all(fingers) and (side or down):                # open hand, turned
        return "THANK YOU" if side else "GOODBYE"
    if side and fingers == [True, True, True, False]:   # W turned sideways
        return "WATER"
    if side and fingers == [False, False, False, True] and thumb_out:   # phone gesture
        return "CALL ME"
    if all(fingers) and thumb_out and np.linalg.norm(pts[8] - pts[20]) > 0.8 * palm:
        return "HELLO"                                  # open hand, fingers spread
    if fingers == [True, False, False, True]:
        return "I LOVE YOU" if thumb_out else "ROCK"
    if not any(fingers) and thumb_out:                  # fist on its side, thumb up or down
        others = np.delete(pts[:, 1], [2, 3, 4])
        if pts[17, 1] - pts[5, 1] > 0.2 * palm and pts[4, 1] < others.min() - 0.1 * palm:
            return "YES"
        if pts[5, 1] - pts[17, 1] > 0.2 * palm and pts[4, 1] > others.max() + 0.1 * palm:
            return "NO"
    return None
