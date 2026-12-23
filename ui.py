"""Draws the interpreter window: camera, side panel and typed text."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ORANGE, WHITE, GREY, LINE, DARK = (46, 87, 228), (242, 242, 242), (168, 160, 154), (70, 62, 58), (29, 24, 22)  # BGR
TYPING_KEYS = (("Space", "new word"), ("Backspace", "delete"), ("C", "clear"), ("T", "live test"), ("Q", "quit"))
TEST_KEYS = (("Space", "skip letter"), ("Q", "finish"))
PANEL, BAR = 280, 90    # side panel width and text bar height
BONES = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (0, 17, 18, 19, 20), (5, 9, 13, 17)]


def font(size):
    try:
        return ImageFont.truetype("segoeui.ttf", size)
    except OSError:             # not on Windows
        return ImageFont.load_default(size)


HUGE, BIG, WORD, MEDIUM, SMALL = font(110), font(34), font(30), font(24), font(17)


def draw(frame, points, sign, confidence, progress, typed, text, keys=TYPING_KEYS, trail=()):
    """Return the finished window image. typed: the shown sign is already in the text.
    trail: the path of the fingertip while J or Z is drawn."""
    h, w = frame.shape[:2]
    if points:
        pts = np.int32(points)
        for bone in BONES:
            cv2.polylines(frame, [pts[list(bone)]], False, WHITE, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(frame, p.tolist(), 5, ORANGE, -1, cv2.LINE_AA)
    if len(trail) > 1:
        cv2.polylines(frame, [np.int32(trail)], False, ORANGE, 6, cv2.LINE_AA)

    screen = cv2.copyMakeBorder(frame, 0, BAR, 0, PANEL, cv2.BORDER_CONSTANT, value=DARK)
    x, y = w + PANEL // 2, 190      # ring: fills while holding, solid once typed
    cv2.circle(screen, (x, y), 105, ORANGE if typed else LINE, -1 if typed else 8, cv2.LINE_AA)
    if sign and not typed:
        cv2.ellipse(screen, (x, y), (105, 105), -90, 0, 360 * progress, ORANGE, 8, cv2.LINE_AA)

    image = Image.fromarray(screen)
    pen = ImageDraw.Draw(image)
    if sign:
        pen.text((x, y), sign, WHITE, HUGE if len(sign) == 1 else WORD, "mm")
        pen.text((x, y + 185), f"{confidence:.0%} sure", GREY, SMALL, "mm")
    status = "Typed" if typed else "Hold still" if sign else "Drawing" if len(trail) else "Not sure yet" if points else "Show your hand"
    pen.text((x, y + 150), status, WHITE, MEDIUM, "mm")
    for i, (key, action) in enumerate(keys):
        pen.text((w + 40, h - 136 + 26 * i), key, WHITE, SMALL)
        pen.text((w + 150, h - 136 + 26 * i), action, GREY, SMALL)
    text = text[-60:]
    while pen.textlength(text + "_", BIG) > w + PANEL - 60:     # keep the newest text in view
        text = text[1:]
    pen.text((30, h + BAR // 2), text + "_", WHITE, BIG, "lm")
    return np.asarray(image)
