"""Loopback-only demo server; uses the project's installed dependencies."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import socket
import traceback
from urllib.parse import urlsplit

import torch
from PIL import Image

from web_visualization.inference import MAX_BYTES, Predictor, decode_image

STATIC = Path(__file__).parent / "static"
ASSETS = {"/": ("index.html", "text/html; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8")}


class DemoServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, predictor):
        self.predictor = predictor
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def reply(self, status, data, content_type="application/json; charset=utf-8"):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; "
                         "style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; "
                         "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(data)

    def valid_request(self):
        host = self.headers.get("Host", "")
        valid_hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        origin = self.headers.get("Origin")
        if host not in valid_hosts or (origin is not None and origin != f"http://{host}"):
            self.reply(403, dict(message="請從此電腦的本機網址開啟網站。"))
            return False
        return True

    def do_GET(self):
        if not self.valid_request():
            return
        path = urlsplit(self.path).path
        if path == "/api/status":
            self.reply(200, self.server.predictor.status())
        elif path in ASSETS:
            name, mime = ASSETS[path]
            self.reply(200, (STATIC / name).read_bytes(), mime)
        elif path.startswith("/samples/"):
            try:
                sample_id = path.removeprefix("/samples/").removesuffix(".jpg")
                if not sample_id.isdecimal():
                    raise ValueError("Invalid sample id")
                sample = self.server.predictor.examples[int(sample_id)]
                with Image.open(sample["path"]) as image:
                    output = io.BytesIO()
                    image.convert("RGB").save(output, "JPEG", quality=95)
                self.reply(200, output.getvalue(), "image/jpeg")
            except (ValueError, IndexError, OSError):
                self.reply(404, dict(message="找不到示範圖片。"))
        else:
            self.reply(404, dict(message="找不到頁面。"))

    def do_POST(self):
        if not self.valid_request():
            return
        if urlsplit(self.path).path != "/api/predict":
            self.reply(404, dict(message="找不到此 API。"))
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if self.headers.get("Transfer-Encoding") or not 0 < length <= MAX_BYTES:
            self.close_connection = True
            self.reply(413, dict(message="請上傳大小不超過 10 MB 的圖片。"))
            return
        predictor = self.server.predictor
        if not predictor.lock.acquire(blocking=False):
            self.close_connection = True
            self.reply(429, dict(message="模型正在處理另一張圖片，請稍後再試。"))
            return
        try:
            data = self.rfile.read(length)
            if len(data) != length:
                raise ValueError("圖片上傳不完整，請重新上傳。")
            image = decode_image(data)
            self.reply(200, predictor.predict(image))
        except ValueError as error:
            self.reply(400, dict(message=str(error)))
        except (TimeoutError, socket.timeout):
            self.close_connection = True
            self.reply(408, dict(message="上傳逾時，請重新上傳。"))
        except Exception:
            traceback.print_exc()
            self.reply(503, dict(message="模型暫時無法分析，請檢查終端機並重新啟動網站。"))
        finally:
            predictor.lock.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--checkpoint", type=Path,
                        help="Pin a trusted local checkpoint; default: automatically reload the newest release in weights/")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device
    torch.set_num_threads(2)
    predictor = Predictor(args.checkpoint, device)
    server = DemoServer(("127.0.0.1", args.port), predictor)
    print(f"Tomato Leaf Lab: http://127.0.0.1:{args.port}", flush=True)
    print(f"Checkpoint: {predictor.path}\n{predictor.status()['message']}\nPress Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
