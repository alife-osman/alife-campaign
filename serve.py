#!/usr/bin/env python3
"""Minimal zero-dependency HTTP server for the ALife Campaign explorer & replay studio."""
import http.server
import json
import os
import socketserver
import sys
from urllib.parse import unquote

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(ROOT_DIR, "web")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB_DIR, **kwargs)

    def translate_path(self, path):
        clean = unquote(path.split("?", 1)[0].split("#", 1)[0])
        if clean.startswith("/results/"):
            rel = os.path.normpath(clean[len("/results/"):]).lstrip(os.sep)
            if rel.startswith(".."):
                return os.path.join(RESULTS_DIR, "__invalid__")
            return os.path.join(RESULTS_DIR, rel)
        return super().translate_path(path)

    def do_GET(self):
        clean = self.path.split("?", 1)[0]
        if clean == "/api/replays":
            items = []
            for base_dir, url_prefix in [(RESULTS_DIR, "/results"), (os.path.join(WEB_DIR, "replays"), "/replays")]:
                if not os.path.isdir(base_dir):
                    continue
                for fname in sorted(os.listdir(base_dir)):
                    if not (fname.endswith(".alife") or fname.endswith(".alife.gz")):
                        continue
                    fpath = os.path.join(base_dir, fname)
                    if not os.path.isfile(fpath):
                        continue
                    stem = fname[:-9] if fname.endswith(".alife.gz") else fname[:-6]
                    json_name = stem + ".json"
                    has_json = os.path.isfile(os.path.join(base_dir, json_name))
                    items.append({
                        "name": stem,
                        "alife": f"{url_prefix}/{fname}",
                        "json": f"{url_prefix}/{json_name}" if has_json else None,
                        "bytes": os.path.getsize(fpath),
                    })
            payload = json.dumps({"replays": items}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)
            return

        # Support Range requests for large binary .alife replay streaming
        range_hdr = self.headers.get("Range")
        if range_hdr and range_hdr.startswith("bytes="):
            fpath = self.translate_path(self.path)
            if os.path.isfile(fpath):
                fsize = os.path.getsize(fpath)
                spec = range_hdr[6:].split(",")[0].strip()
                parts = spec.split("-")
                start = int(parts[0]) if parts[0] else 0
                end = int(parts[1]) if len(parts) > 1 and parts[1] else fsize - 1
                start = max(0, min(start, fsize - 1))
                end = max(start, min(end, fsize - 1))
                length = end - start + 1
                self.send_response(206)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{fsize}")
                self.send_header("Content-Length", str(length))
                self.end_headers()
                with open(fpath, "rb") as fp:
                    fp.seek(start)
                    rem = length
                    while rem > 0:
                        chunk = fp.read(min(65536, rem))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        rem -= len(chunk)
                return

        super().do_GET()


if __name__ == "__main__":
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", PORT), Handler) as httpd:
        print(f"ALife Campaign Explorer running at http://127.0.0.1:{PORT}")
        print(f"  Live WebGL2 Explorer : http://127.0.0.1:{PORT}/")
        print(f"  Headless Replay Studio: http://127.0.0.1:{PORT}/replay.html")
        httpd.serve_forever()
