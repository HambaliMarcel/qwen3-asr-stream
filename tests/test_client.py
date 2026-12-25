from __future__ import annotations

import io
import json
import socket
import tempfile
import threading
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

from qwen3_asr_stream import server
from qwen3_asr_stream.client import LlamaAsrClient


class StreamReadTests(unittest.TestCase):
    def test_partial_arrives_before_the_next_one_is_sent(self):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(5.0)
        self.addCleanup(listener.close)
        release = threading.Event()
        first = threading.Event()

        def serve():
            conn, _ = listener.accept()
            with conn:
                # Read the whole request: closing with unread bytes resets the connection.
                request = conn.makefile("rb")
                length = 0
                for header in iter(request.readline, b"\r\n"):
                    if header.lower().startswith(b"content-length:"):
                        length = int(header.split(b":")[1])
                request.read(length)
                line = json.dumps({"choices": [{"delta": {"content": "a"}}]})
                conn.sendall(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n")
                conn.sendall(f"data: {line}\n\n".encode())
                release.wait(5.0)
                conn.sendall(b"data: [DONE]\n\n")

        threading.Thread(target=serve, daemon=True).start()
        client = LlamaAsrClient(f"http://127.0.0.1:{listener.getsockname()[1]}", timeout=5.0)
        worker = threading.Thread(
            target=client._chat_stream,
            args=("", "", "", 4, 0.0, "input_audio"),
            kwargs={"on_partial": lambda _text: first.set()},
            daemon=True,
        )
        worker.start()
        prompt = first.wait(2.0)
        release.set()
        worker.join(5.0)
        self.assertTrue(prompt, "partial was held back until more bytes arrived")


class ServerDefaultsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for name in ("llama-server.exe", server.FALLBACK_MODEL, server.DEFAULT_MMPROJ):
            (self.dir / name).touch()
        env = mock.patch.dict(
            "os.environ",
            {"QWEN_ASR_MODELS_DIR": tmp.name, "LLAMA_SERVER": str(self.dir / "llama-server.exe")},
            clear=True,
        )
        env.start()
        self.addCleanup(env.stop)

    def test_fallback_model_is_announced(self):
        with redirect_stderr(io.StringIO()) as err:
            server.resolve_paths()
        self.assertIn(server.FALLBACK_MODEL, err.getvalue())

    def test_start_server_uses_the_same_context_as_the_command(self):
        with mock.patch("subprocess.Popen") as popen, redirect_stderr(io.StringIO()):
            server.start_server()
        cmd = popen.call_args.args[0]
        self.assertEqual(cmd[cmd.index("-c") + 1], "1536")


if __name__ == "__main__":
    unittest.main()
