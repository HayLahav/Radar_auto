import sys, pathlib, threading, io, zipfile, re
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from http.server import BaseHTTPRequestHandler, HTTPServer

from kradar_stream import open_zip

BUF = io.BytesIO()
with zipfile.ZipFile(BUF, "w") as z:
    z.writestr("a/x.txt", "hello"); z.writestr("a/y.txt", "world" * 1000)
DATA = BUF.getvalue()
SEEN = []


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_GET(self):
        SEEN.append(self.headers.get("Authorization"))
        m = re.match(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
        if not m: self.send_response(200); self.end_headers(); return
        a, b = int(m.group(1)), min(int(m.group(2)), len(DATA) - 1)
        self.send_response(206); self.send_header("Content-Range", f"bytes {a}-{b}/{len(DATA)}")
        self.send_header("Content-Length", str(b - a + 1)); self.end_headers(); self.wfile.write(DATA[a:b + 1])


def test_open_zip_sends_custom_headers_on_every_request():
    srv = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        z = open_zip(f"http://127.0.0.1:{srv.server_port}/f.zip", headers={"Authorization": "Bearer tok"})
        assert z.read("a/x.txt") == b"hello"
        assert SEEN and all(s == "Bearer tok" for s in SEEN)
    finally:
        srv.shutdown()
