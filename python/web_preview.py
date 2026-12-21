"""Loopback MJPEG preview server with asynchronous frame encoding."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
import time
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

try:
    from .foundation import SCENE_TTL
except ImportError:
    from foundation import SCENE_TTL


class _LatestJpegFrame:
    def __init__(self, quality: int = 80) -> None:
        self._quality = quality
        self._condition = threading.Condition()
        self._frame: np.ndarray | None = None
        self._metadata = b'{}'
        self._encoded_metadata = b'{}'
        self._expiry = self._encoded_expiry = float('inf')
        self._frame_sequence = 0
        self._jpeg: bytes | None = None
        self._jpeg_sequence = 0
        self._closed = False
        self._encoder = threading.Thread(
            target=self._encode_loop, name="sight-web-preview-encoder", daemon=True
        )
        self._encoder.start()

    def publish(self, frame: np.ndarray, metadata: dict | None = None) -> None:
        encoded = json.dumps(metadata or {}, separators=(',', ':'), allow_nan=False).encode()
        with self._condition:
            if self._closed:
                return
            self._frame = frame
            self._metadata = encoded
            self._expiry = (metadata or {}).get('captured_at', float('inf')) + SCENE_TTL
            self._frame_sequence += 1
            self._condition.notify_all()

    def wait_for_frame(
        self, after_sequence: int, timeout: float = 1.0
    ) -> tuple[int, bytes, bytes] | None:
        with self._condition:
            def fresh():
                return self._jpeg_sequence > after_sequence and time.monotonic() <= self._encoded_expiry

            self._condition.wait_for(lambda: self._closed or fresh(), timeout=timeout)
            if fresh() and self._jpeg is not None:
                return self._jpeg_sequence, self._jpeg, self._encoded_metadata
            return None

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        self._encoder.join(timeout=2.0)
        if self._encoder.is_alive():
            print("preview_error=JPEG encoder did not stop before timeout", flush=True)

    def _encode_loop(self) -> None:
        encoded_sequence = 0
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._closed or self._frame_sequence > encoded_sequence
                )
                if self._closed:
                    return
                frame = self._frame
                metadata = self._metadata
                expiry = self._expiry
                sequence = self._frame_sequence
                encoded_sequence = sequence
            if frame is None:
                continue
            try:
                success, encoded = cv2.imencode(
                    ".jpg",
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, self._quality],
                )
            except cv2.error as error:
                print(f"preview_error=JPEG encoding failed: {error}", flush=True)
                continue
            if not success:
                print("preview_error=JPEG encoding failed", flush=True)
                continue
            with self._condition:
                if not self._closed and sequence == self._frame_sequence:
                    self._jpeg = encoded.tobytes()
                    self._encoded_metadata = metadata
                    self._encoded_expiry = expiry
                    self._jpeg_sequence = sequence
                    self._condition.notify_all()


class _PreviewHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self, address: tuple[str, int], frames: _LatestJpegFrame
    ) -> None:
        self.frames = frames
        super().__init__(address, _PreviewRequestHandler)


class _PreviewRequestHandler(BaseHTTPRequestHandler):
    server: _PreviewHTTPServer
    protocol_version = 'HTTP/1.1'

    def _next_frame(self) -> None:
        # A pull request waits for the newest pair, so a slow tab never builds a queue.
        origin = self.headers.get('Origin')
        port = os.environ.get('SIGHT_DASHBOARD_PORT')
        if origin and origin not in (f'http://127.0.0.1:{port}', f'http://localhost:{port}'):
            self.send_error(403)
            return
        try:
            after = int(parse_qs(urlsplit(self.path).query).get('after', ['0'])[0])
        except ValueError:
            self.send_error(400)
            return
        item = self.server.frames.wait_for_frame(after)
        self.send_response(200 if item else 204)
        if origin:
            self.send_header('Access-Control-Allow-Origin', origin)
        self.send_header('Cache-Control', 'no-store')
        if not item:
            self.end_headers()
            return
        sequence, jpeg, metadata = item
        # One JSON line followed by raw JPEG bytes, from the very same encode.
        header = b'[' + str(sequence).encode() + b',' + metadata + b']\n'
        self.send_header('Content-Type', 'application/octet-stream')
        self.send_header('Content-Length', str(len(header) + len(jpeg)))
        self.end_headers()
        self.wfile.write(header + jpeg)

    def do_GET(self) -> None:
        if urlsplit(self.path).path == '/frame':
            try:
                self._next_frame()
            except OSError:
                pass
            return
        if urlsplit(self.path).path != "/preview.mjpg":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        self.wfile.flush()

        sequence = 0
        try:
            while not self.server.frames.closed:
                item = self.server.frames.wait_for_frame(sequence)
                if item is None:
                    continue
                sequence, jpeg, _ = item
                self.wfile.write(
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                    + jpeg
                    + b"\r\n"
                )
                self.wfile.flush()
        except OSError:
            return

    def log_message(self, format: str, *args: object) -> None:
        return


class WebPreview:
    """Serve paired camera/overlay frames and a raw MJPEG feed on loopback."""

    def __init__(self, quality: int = 80) -> None:
        self._frames = _LatestJpegFrame(quality=quality)
        self._server = _PreviewHTTPServer(("127.0.0.1", 0), self._frames)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="sight-web-preview-server",
            daemon=True,
        )
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_port}/preview.mjpg"

    def publish(self, frame: np.ndarray, metadata: dict | None = None) -> None:
        self._frames.publish(frame, metadata)

    def close(self) -> None:
        self._frames.close()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)
        if self._thread.is_alive():
            print("preview_error=HTTP server did not stop before timeout", flush=True)
