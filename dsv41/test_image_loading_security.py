"""Regression tests: a prompt must not read server files or reach internal addresses through image loading.
Run: python -m dsv41.test_image_loading_security  (no GPU or model needed)."""
import base64, http.server, os, threading
from dsv41 import vision as v

def refused(rec, exc=ValueError):
    try:
        v.load_image_bytes(rec)
    except exc:
        return True
    return False

def serve(handler):
    srv = http.server.HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv

def test_paths_refused():
    open("/tmp/_dsv41_secret.png", "wb").write(b"SECRET")
    for u in ("/etc/passwd", "../../etc/passwd", "etc/passwd", "file:///etc/passwd", "file:///tmp/_dsv41_secret.png",
              "/tmp/_dsv41_secret.png", "~/.ssh/id_rsa"):
        assert refused({"url": u}), u
        assert refused({"type": "image_url", "url": u}), u

def test_tags_stay_text_for_paths():
    for u in ("/etc/passwd", "file:///etc/passwd", "http://127.0.0.1:1/x"):
        t = f"look <image>{u}</image> here"
        assert v.parse_tagged_text(t) == t, u

def test_internal_urls_refused():
    for u in ("http://127.0.0.1:8000/metrics", "http://localhost/x", "http://169.254.169.254/latest/meta-data/",
              "http://10.0.0.1/x", "http://192.168.2.111/x", "http://[::1]/x", "http://0.0.0.0/x"):
        assert refused({"url": u}), u

def test_redirect_to_internal_not_followed():
    os.environ["DSV41_ALLOW_INTERNAL_IMAGE_URLS"] = "1"          # allow the loopback test server itself, not the redirect target
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302); self.send_header("Location", "http://169.254.169.254/latest/meta-data/"); self.end_headers()
        def log_message(self, *a): pass
    srv = serve(H)
    try:
        assert refused({"url": f"http://127.0.0.1:{srv.server_port}/r"})
    finally:
        srv.shutdown(); os.environ.pop("DSV41_ALLOW_INTERNAL_IMAGE_URLS", None)

def test_huge_data_uri_refused():
    big = base64.b64encode(b"\0" * (v.MAX_IMAGE_BYTES + 1024)).decode()
    assert refused({"url": "data:image/png;base64," + big})
    assert refused({"data": big})
    assert refused({"source": {"data": big}})

def test_small_data_uri_ok():
    assert v.load_image_bytes({"url": "data:image/png;base64," + base64.b64encode(b"abc").decode()}) == b"abc"

def test_paths_opt_in():
    open("/tmp/_dsv41_secret.png", "wb").write(b"SECRET")
    os.environ["DSV41_ALLOW_IMAGE_PATHS"] = "1"
    try:
        assert v.load_image_bytes({"url": "/tmp/_dsv41_secret.png"}) == b"SECRET"
    finally:
        os.environ.pop("DSV41_ALLOW_IMAGE_PATHS", None)

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)
    os.remove("/tmp/_dsv41_secret.png")
