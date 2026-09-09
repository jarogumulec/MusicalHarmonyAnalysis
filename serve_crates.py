#!/usr/bin/env python3
"""
serve_crates.py - tiny local server for crates.html audio playback
==================================================================
The browser's <audio> cannot decode Apple Lossless (ALAC .m4a) or AIFF/AIFF-C,
and a plain file:// page can't play them at all. This server:

  - serves analysis_output/crates.html (open http://localhost:PORT/crates.html)
  - serves /audio?p=<abs path>:
      * .mp3            -> served directly (browser-native), with HTTP Range
      * everything else -> transcoded to mp3 via ffmpeg once, cached to a temp
                           file, then served with HTTP Range (full seeking +
                           progress bar work).

Usage:
    uv run python serve_crates.py [PORT]
    then open http://localhost:8017/crates.html  (default port 8017)
"""

import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
AUDIO_DIR = ROOT / "analysis_output" / "audio_cache"

CACHE = AUDIO_DIR / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

MP3_EXT = {".mp3"}


def cache_for(fp, mtime):
    key = re.sub(r"[^A-Za-z0-9_.-]", "_", fp) + f"_{int(mtime)}.mp3"
    return CACHE / key


def transcode(fp, mtime):
    """Return a cached mp3 path for fp, transcoding with ffmpeg if needed."""
    if Path(fp).suffix.lower() in MP3_EXT:
        return Path(fp)
    out = cache_for(fp, mtime)
    if out.exists():
        return out
    # temp + atomic rename so concurrent requests don't collide
    tmp = out.with_suffix(".part.mp3")
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-i", fp, "-vn", "-acodec", "libmp3lame", "-q:a", "2", str(tmp)],
        check=True)
    tmp.rename(out)
    return out


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT / "analysis_output"), **kw)

    def log_message(self, *a):
        sys.stderr.write("  " + self.command + " " + self.path + "\n")

    def send_bytes(self, status, ctype, data):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/crates.html" or parsed.path == "/":
            # point at the file on disk
            return super().do_GET()
        if parsed.path == "/audio":
            q = parse_qs(parsed.query)
            fp = q.get("p", [""])[0]
            if not fp or not Path(fp).exists():
                self.send_bytes(404, "text/plain", b"missing file")
                return
            try:
                mtime = Path(fp).stat().st_mtime
                src = transcode(fp, mtime)
            except Exception as e:
                self.send_bytes(500, "text/plain", str(e).encode())
                return
            return self._serve_audio(src)
        return super().do_GET()

    def _serve_audio(self, path):
        """Serve an audio file with HTTP Range support (for seeking/scrubbing)."""
        size = path.stat().st_size
        rng = self.headers.get("Range")
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)", rng)
            if m:
                start_s, end_s = m.group(1), m.group(2)
                start = int(start_s) if start_s else 0
                end = int(end_s) if end_s else size - 1
                end = min(end, size - 1)
                length = end - start + 1
                self.send_response(206)
                self.send_header("Content-Type", "audio/mpeg")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(length))
                self.end_headers()
                with open(path, "rb") as f:
                    f.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = f.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
                return
        self.send_response(200)
        self.send_header("Content-Type", "audio/mpeg")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(size))
        self.end_headers()
        with open(path, "rb") as f:
            shutil.copyfileobj(f, self.wfile)

    def do_HEAD(self):
        parsed = urlparse(self.path)
        if parsed.path == "/audio":
            fp = parse_qs(parsed.query).get("p", [""])[0]
            if not fp or not Path(fp).exists():
                self.send_bytes(404, "text/plain", b"")
                return
            try:
                src = transcode(fp, Path(fp).stat().st_mtime)
            except Exception:
                self.send_bytes(500, "text/plain", b"")
                return
            self.send_response(200)
            self.send_header("Content-Type", "audio/mpeg")
            self.end_headers()
            return
        super().do_HEAD()


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8017
    if not Path(ROOT / "analysis_output" / "crates.html").exists():
        sys.exit("crates.html not found - run crates_view.py first")
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print("Crate builder + audio server running:\n")
    print(f"  open  ->  http://localhost:{port}/crates.html\n")
    print("  transcoding ALAC/AIFF -> mp3 via ffmpeg (cached in analysis_output/audio_cache)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
