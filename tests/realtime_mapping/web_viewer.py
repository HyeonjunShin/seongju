"""Local HTTP endpoint for a colored occupancy-map snapshot."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import queue
import json
import time
import threading
from urllib.parse import urlsplit
import numpy as np

HTML = (Path(__file__).parent / 'viewer.html').read_bytes()

class MapServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address):
        super().__init__(address, Handler)
        self.commands = queue.Queue(maxsize=16)
        self.lock = threading.Lock()
        self.snapshot = b''
        self.pose = None
        self.pose_updated = 0

    def set_snapshot(self, points, colors):
        data = np.empty(len(points), dtype=[('xyz', '<f4', 3), ('rgb', 'u1', 3)])
        data['xyz'] = points
        data['rgb'] = np.clip(colors * 255, 0, 255).astype(np.uint8)
        with self.lock:
            self.snapshot = data.tobytes()

    def set_pose(self, transform, sequence_id):
        with self.lock:
            self.pose = {'transform': np.asarray(transform).tolist(), 'sequence_id': int(sequence_id)}
            self.pose_updated = time.monotonic()

class Handler(BaseHTTPRequestHandler):
    def reply(self, status, content_type, data):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == '/':
            self.reply(200, 'text/html; charset=utf-8', HTML)
        elif path == '/points':
            with self.server.lock:
                data = self.server.snapshot
            self.reply(200, 'application/octet-stream', data)
        elif path == '/pose':
            with self.server.lock:
                pose = self.server.pose if time.monotonic() - self.server.pose_updated < 2 else None
            self.reply(200, 'application/json', json.dumps(pose).encode())
        else:
            self.send_error(404)

    def do_POST(self):
        origin = self.headers.get('Origin')
        host = self.headers.get('Host', '')
        if origin and origin != f'http://{host}':
            self.send_error(403)
            return
        path = urlsplit(self.path).path
        if path not in ('/command/reset', '/command/save', '/command/export-stl'):
            self.send_error(404)
            return
        try:
            self.server.commands.put_nowait(path.rsplit('/', 1)[-1])
        except queue.Full:
            self.send_error(503)
            return
        self.reply(204, 'text/plain', b'')

    def log_message(self, format, *args):
        pass
