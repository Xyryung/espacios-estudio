"""Node-side publisher for the 'Estado' port.

Sends state vectors in a background thread so a slow or absent server never blocks
inference. If the server is unreachable, vectors stay in a bounded queue and are
sent in order when it comes back (Hito 2, section 11.4: 'perdida de conexion').
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from typing import Deque, Dict, Optional


class Publisher:
    def __init__(self, base_url: str, node_id: str, max_queue: int = 2000, timeout: float = 2.0):
        self.url = base_url.rstrip("/") + f"/api/nodes/{node_id}/state"
        self.queue: Deque[Dict] = deque(maxlen=max_queue)
        self.timeout = timeout
        self.sent = 0
        self.failures = 0
        self.dropped = 0
        self.last_error: Optional[str] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def send(self, payload: Dict) -> None:
        with self._lock:
            if len(self.queue) == self.queue.maxlen:
                self.dropped += 1
            self.queue.append(payload)

    def _post(self, payload: Dict) -> None:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            resp.read()

    def _loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                item = self.queue[0] if self.queue else None
            if item is None:
                time.sleep(0.05)
                continue
            try:
                self._post(item)
                with self._lock:
                    if self.queue and self.queue[0] is item:
                        self.queue.popleft()
                self.sent += 1
            except (urllib.error.URLError, OSError, TimeoutError) as e:
                self.failures += 1
                self.last_error = str(e)
                time.sleep(1.0)

    def close(self, flush_s: float = 3.0) -> None:
        end = time.time() + flush_s
        while self.queue and time.time() < end:
            time.sleep(0.05)
        self._stop.set()
        self._thread.join(timeout=2.0)

    def stats(self) -> Dict:
        return {"sent": self.sent, "queued": len(self.queue), "failures": self.failures,
                "dropped": self.dropped, "last_error": self.last_error}
