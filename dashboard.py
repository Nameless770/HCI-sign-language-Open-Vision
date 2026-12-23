"""The program window (page.html) and the live test. interpret.py starts both."""
import csv
import json
import queue
import random
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

from movement import PATHS, SHAPES

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "live_test.csv"        # one row per answer, all tests together
COLUMNS = ["test", "asked", "typed", "confidence", "seconds"]


class LiveTest:
    """Asks for every letter once, in random order. The first sign typed is the answer."""

    def __init__(self, letters):
        self.letters = random.sample(list(letters), len(letters))
        self.name = time.strftime("%Y-%m-%d %H:%M:%S")
        self.count = 0
        self.asked_at = None        # None: waiting for the hand to leave the picture
        self.hand_at = 0.0
        self.last = ""

    @property
    def done(self):
        return self.count == len(self.letters)

    def update(self, hand_visible, now):
        """Ask the next letter only once the hand is gone, so the old sign is not counted."""
        if hand_visible:
            self.hand_at = now
        elif self.asked_at is None and now - self.hand_at > 0.25:
            self.asked_at = now

    def answer(self, sign, confidence, now):
        """Save an answer. An empty sign means the letter was skipped."""
        if self.asked_at is None or self.done:
            return
        asked = self.letters[self.count]
        new = not RESULTS.exists()
        with open(RESULTS, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(COLUMNS)
            writer.writerow([self.name, asked, sign, f"{confidence:.2f}", f"{now - self.asked_at:.2f}"])
        self.last = "Correct! " if sign == asked else f"Read as {sign}. " if sign else "Skipped. "
        self.count += 1
        self.asked_at = None

    @property
    def asked(self):
        """The letter to sign now, or None between letters."""
        return None if self.asked_at is None or self.done else self.letters[self.count]

    def prompt(self):
        if self.asked_at is None:
            return self.last + "Lower your hand"
        return f"Sign the letter {self.letters[self.count]}   ({self.count + 1} of {len(self.letters)})"


def load_results():
    if not RESULTS.exists():
        return []
    with open(RESULTS, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_shapes():
    """One example hand per letter, shown during the test."""
    shapes = {}
    with open(HERE / "dataset.csv", newline="") as f:
        for person, letter, *numbers in csv.reader(f):
            if letter not in shapes:
                shapes[letter] = [float(n) for n in numbers]
    shapes.update({letter: shapes[start] for letter, start in SHAPES.items()})   # J and Z
    return shapes


class App:
    """Shows the camera and dashboard in a desktop window, which runs as a second process.
    The two talk over a private local address that only this computer can reach."""

    def __init__(self):
        self.keys = queue.Queue()
        self.shapes = load_shapes()
        self.test = None                # the running LiveTest, set by interpret.py
        self.finished = False           # the last test has at least one answer
        self.jpeg = b""
        self.new_frame = threading.Condition()
        app = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def allowed(self):          # refuse other websites that try to reach the camera
                origin = self.headers.get("Origin")
                if self.headers.get("Host") == app.host and origin in (None, f"http://{app.host}"):
                    return True
                self.send_error(403)
                return False

            def reply(self, kind, body):
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if not self.allowed():
                    return
                if self.path == "/":
                    self.reply("text/html; charset=utf-8", (HERE / "page.html").read_bytes())
                elif self.path == "/state":
                    self.reply("application/json", json.dumps(app.state()).encode())
                elif self.path == "/video":
                    app.stream(self)
                else:
                    self.send_error(404)

            def do_POST(self):
                if self.allowed():
                    key = self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 20)).decode()
                    app.keys.put(key)
                    self.reply("text/plain", b"ok")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)    # 0: any free port
        self.host = f"127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.window = subprocess.Popen([sys.executable, __file__, f"http://{self.host}"])

    def state(self):
        test = self.test
        asked = test.asked if test else None
        return {"rows": load_results(), "testing": test is not None, "finished": self.finished,
                "asked": asked, "shape": self.shapes.get(asked), "path": PATHS.get(asked)}

    def stream(self, request):
        """Send camera pictures until the window is closed."""
        request.send_response(200)
        request.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        request.end_headers()
        try:
            while True:
                with self.new_frame:
                    self.new_frame.wait()
                    jpeg = self.jpeg
                request.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%s\r\n"
                                    % (len(jpeg), jpeg))
        except OSError:                 # window closed
            pass

    def show(self, image):
        jpeg = cv2.imencode(".jpg", image)[1].tobytes()
        with self.new_frame:
            self.jpeg = jpeg
            self.new_frame.notify_all()

    def key(self):
        """The next key or button pressed in the window, or None."""
        try:
            return self.keys.get_nowait()
        except queue.Empty:
            return None

    @property
    def closed(self):
        """True once the user has closed the window."""
        return self.window.poll() is not None

    def close(self):
        self.window.terminate()


if __name__ == "__main__":              # the window process, started by App
    import webview
    webview.create_window("Open Vision", sys.argv[1], width=1120, height=840, min_size=(640, 560))
    webview.start()
