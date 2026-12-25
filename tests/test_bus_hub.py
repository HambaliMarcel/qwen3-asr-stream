from __future__ import annotations

import io
import json
import socket
import threading
import time
import unittest
from contextlib import redirect_stderr

from qwen3_asr_stream import integrator
from qwen3_asr_stream.integrator import MAX_CLIENTS, JsonlHub


def wait_for(check, seconds: float = 3.0) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if check():
            return True
        time.sleep(0.01)
    return False


class HubTests(unittest.TestCase):
    def setUp(self):
        self.hub = JsonlHub("127.0.0.1", 0)
        self.hub.start()
        self.port = self.hub._sock.getsockname()[1]
        self.addCleanup(self.hub.close)

    def connect(self) -> socket.socket:
        before = len(self.hub._clients)
        conn = socket.create_connection(("127.0.0.1", self.port), timeout=5.0)
        self.addCleanup(conn.close)
        wait_for(lambda: len(self.hub._clients) > before, 1.0)
        return conn

    def test_stalled_client_does_not_block_publish(self):
        self.connect()  # never reads
        payload = {"type": "live", "text": "x" * 65536}

        def flood():
            for _ in range(2000):
                self.hub.publish(payload)

        t = threading.Thread(target=flood, daemon=True)
        t.start()
        t.join(5.0)
        self.assertFalse(t.is_alive(), "publish blocked on a client that does not read")
        self.assertEqual(self.hub._clients, [], "slow client was kept")

    def test_lines_from_two_threads_stay_whole(self):
        conn = self.connect()
        got = []
        reader = threading.Thread(
            target=lambda: got.extend(conn.makefile("rb").readlines()), daemon=True
        )
        reader.start()

        def send(tag: str):
            for i in range(100):
                self.hub.publish({"tag": tag, "i": i, "pad": tag * 4000})

        senders = [threading.Thread(target=send, args=(t,)) for t in ("a", "b")]
        for t in senders:
            t.start()
        for t in senders:
            t.join()
        self.hub.close()  # flushes what is queued
        reader.join(5.0)
        self.assertEqual(sorted({(json.loads(x)["tag"], json.loads(x)["i"]) for x in got}),
                         [(t, i) for t in "ab" for i in range(100)])

    def test_client_count_is_capped(self):
        for _ in range(MAX_CLIENTS):
            self.connect()
        extra = socket.create_connection(("127.0.0.1", self.port), timeout=5.0)
        self.addCleanup(extra.close)
        self.assertEqual(extra.recv(1), b"")
        self.assertEqual(len(self.hub._clients), MAX_CLIENTS)

    def test_second_hub_cannot_take_the_port(self):
        with self.assertRaises(OSError):
            JsonlHub("127.0.0.1", self.port).start()

    def test_port_can_be_reused_after_close(self):
        self.connect()
        self.hub.close()
        again = JsonlHub("127.0.0.1", self.port)
        again.start()
        again.close()


class BusHostTests(unittest.TestCase):
    def test_lan_bus_host_is_refused_without_opt_in(self):
        err = io.StringIO()
        with redirect_stderr(err):
            code = integrator.main(["--bus-host", "0.0.0.0"])
        self.assertEqual(code, 2)
        self.assertIn("--allow-lan", err.getvalue())


if __name__ == "__main__":
    unittest.main()
