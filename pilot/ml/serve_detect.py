# Tiny detection server for testing best.pt from the iPhone page.
#   ../../.venv/bin/python serve_detect.py [weights.pt]      (default: runs/shape_full/weights/best.pt)
# POST /detect?conf=0.25   body = one JPEG   ->   {"w":..,"h":..,"ms":..,"boxes":[{"name","conf","x1","y1","x2","y2"}]}
# Boxes are in pixels of the JPEG you sent. It listens on 127.0.0.1 only: the Vite dev server (HTTPS) forwards
# /detect to it, so the iPhone never talks to this port directly (an https page may not call plain http).
import io, json, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
WEIGHTS = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "runs" / "shape_full" / "weights" / "best.pt"
model = YOLO(str(WEIGHTS))
lock = threading.Lock()  # one frame on the GPU at a time


def show_name(name: str) -> str:
    """Display name only: brick_2x4 -> lego_2x4. The model's 57 classes are unchanged (no retraining)."""
    return "lego_" + name[len("brick_"):] if name.startswith("brick_") else name


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/detect":
            return self._send(404, {"error": "not found"})
        try:
            conf = float(parse_qs(url.query).get("conf", ["0.25"])[0])
            data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            img = Image.open(io.BytesIO(data)).convert("RGB")
            t0 = time.perf_counter()
            with lock:
                r = model.predict(img, conf=conf, imgsz=640, verbose=False)[0]
            boxes = [{"name": show_name(model.names[int(b.cls)]), "conf": round(float(b.conf), 3),
                      "x1": float(b.xyxy[0][0]), "y1": float(b.xyxy[0][1]),
                      "x2": float(b.xyxy[0][2]), "y2": float(b.xyxy[0][3])} for b in r.boxes]
            self._send(200, {"w": img.width, "h": img.height, "ms": round((time.perf_counter() - t0) * 1000, 1),
                             "boxes": boxes})
        except Exception as exc:  # bad image, bad number ...
            self._send(400, {"error": f"{type(exc).__name__}: {exc}"})

    def log_message(self, *args):  # one line per frame would flood the terminal
        pass


if __name__ == "__main__":
    print(f"model {WEIGHTS.name} loaded, {len(model.names)} classes. Listening on http://127.0.0.1:8000/detect")
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
