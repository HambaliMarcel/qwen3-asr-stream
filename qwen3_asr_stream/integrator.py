"""Publish live STT to a localhost JSONL bus (one JSON object per line).

    python -m qwen3_asr_stream publish

`python -m qwen3_asr_stream.integrator` is the same command. A new subscriber
first gets a `state` event with the last sealed sentence and the open line.
"""

from __future__ import annotations

import ipaddress
import json
import queue
import socket
import sys
import threading
import time
from typing import Callable, Optional

from .parse import has_lexical_speech, strip_event_prefix
from .stream import StreamState
from .ui import LiveTranscript


DEFAULT_BUS_PORT = 18765
MAX_CLIENTS = 8
# A client this far behind is dropped. It can reconnect.
SEND_QUEUE_LINES = 256
SEND_TIMEOUT_SEC = 2.0


def is_loopback(host: str) -> bool:
    h = (host or "").strip().lower()
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


class _Client:
    """One subscriber. Its thread is the only writer on the socket."""

    def __init__(self, conn: socket.socket):
        self.conn = conn
        self.lines: queue.Queue[Optional[bytes]] = queue.Queue(maxsize=SEND_QUEUE_LINES)
        conn.settimeout(SEND_TIMEOUT_SEC)
        self.thread = threading.Thread(target=self._send, name="asr-bus-send", daemon=True)
        self.thread.start()

    def _send(self) -> None:
        try:
            while True:
                data = self.lines.get()
                if data is None:
                    return
                self.conn.sendall(data)
        except OSError:
            pass
        finally:
            self.close()

    def offer(self, data: Optional[bytes]) -> bool:
        """Queue a line without blocking. False when the client is gone or too slow."""
        if not self.thread.is_alive():
            return False
        try:
            self.lines.put_nowait(data)
        except queue.Full:
            return False
        return True

    def close(self) -> None:
        try:
            self.conn.close()
        except OSError:
            pass


def _line(payload: dict) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


class JsonlHub:
    def __init__(self, host: str = "127.0.0.1", port: int = DEFAULT_BUS_PORT):
        self.host = host
        self.port = port
        self._sock: Optional[socket.socket] = None
        self._clients: list[_Client] = []
        self._lock = threading.Lock()
        self._alive = False
        # What a new subscriber is told first; None or an empty result says nothing.
        self.greeting: Optional[Callable[[], Optional[dict]]] = None

    def start(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            # On Windows SO_REUSEADDR would let a second process take the same port.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((self.host, self.port))
            sock.listen(16)
        except OSError:
            sock.close()
            raise
        sock.settimeout(0.5)
        self._sock = sock
        self._alive = True
        threading.Thread(target=self._accept, name="asr-bus-accept", daemon=True).start()

    def close(self) -> None:
        self._alive = False
        with self._lock:
            clients = list(self._clients)
            self._clients.clear()
        for c in clients:
            c.offer(None)
        for c in clients:
            # Let a last commit leave before the socket goes.
            c.thread.join(timeout=0.5)
            c.close()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def publish(self, payload: dict) -> None:
        """Never blocks: the decode thread calls this."""
        data = _line(payload)
        with self._lock:
            keep: list[_Client] = []
            for c in self._clients:
                if c.offer(data):
                    keep.append(c)
                else:
                    c.close()
            self._clients = keep

    def _accept(self) -> None:
        sock = self._sock  # close() sets self._sock to None
        assert sock is not None
        while self._alive:
            try:
                conn, _addr = sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            try:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            with self._lock:
                self._clients = [c for c in self._clients if c.thread.is_alive()]
                if len(self._clients) >= MAX_CLIENTS or not self._alive:
                    conn.close()
                    continue
                client = _Client(conn)
                hello = self.greeting() if self.greeting else None
                if hello:
                    client.offer(_line(hello))
                self._clients.append(client)


def _event_from_raw(raw: str) -> str:
    t = (raw or "").strip()
    if t.startswith("[") and "]" in t:
        inner = t[1 : t.index("]")].strip()
        if inner:
            return inner
    return ""


def _event_label(st: StreamState) -> str:
    tagged = str(getattr(st, "event_label", "") or getattr(st, "sound_label", "") or "").strip()
    if tagged:
        return tagged
    return _event_from_raw(st.unfixed or st.text or "")


def _event_payload(st: StreamState) -> dict:
    event = _event_label(st)
    top = getattr(st, "event_top", ()) or ()
    return {
        "event": event,
        "event_score": float(getattr(st, "event_score", 0.0) or 0.0),
        "event_top": [str(x) for x in top[:4]],
        "companion": bool(getattr(st, "event_is_companion", False)),
        "sound_label": str(getattr(st, "sound_label", "") or ""),
    }


def _same_line(prev: str, new: str) -> bool:
    a = (prev or "").strip().lower()
    b = (new or "").strip().lower()
    if not a or not b:
        return False
    return a == b or b.startswith(a) or a.startswith(b)


class SttPublisher:
    """Map StreamingAsr on_update to live/commit/sound JSONL events."""

    def __init__(self, hub: JsonlHub, ui: Optional[LiveTranscript] = None):
        self.hub = hub
        self.ui = ui
        self._last_live = ""
        self._last_commit = ""
        self._last_commit_uid = -1
        self._sealed: Optional[dict] = None
        self._open: Optional[dict] = None
        self._last_event = ""
        self._last_emit = 0.0
        self._commit_lock = threading.Lock()
        self._pending_commit: Optional[dict] = None
        self._commit_seq = 0
        self._refining_uid = -1

    def _queue_commit(self, payload: dict, *, refining: bool) -> None:
        """Publish LAST as soon as it exists. Refine may replace the payload
        before a duplicate send, but it never blocks the first send."""
        uid = int(payload.get("utterance_id") or 0)
        text = str(payload.get("text") or "").strip()
        with self._commit_lock:
            if uid == self._last_commit_uid and _same_line(self._last_commit, text):
                if not text or len(text) <= len(self._last_commit):
                    return
            self._pending_commit = payload
            self._commit_seq += 1
            seq = self._commit_seq
            if refining:
                self._refining_uid = uid
        self._flush_commit(seq)

    def _flush_commit(self, seq: int) -> None:
        with self._commit_lock:
            if seq != self._commit_seq or self._pending_commit is None:
                return
            payload = self._pending_commit
            self._pending_commit = None
        text = str(payload.get("text") or "").strip()
        uid = int(payload.get("utterance_id") or 0)
        if not text:
            return
        if uid == self._last_commit_uid and _same_line(self._last_commit, text):
            if len(text) <= len(self._last_commit):
                return
        self._last_commit = text
        self._last_commit_uid = uid
        self._sealed = {k: payload.get(k) for k in ("text", "language", "utterance_id", "ts")}
        self.hub.publish(payload)

    def state_event(self) -> Optional[dict]:
        """The last sealed sentence and the open line, for a new subscriber.

        Its own type, so a subscriber never takes old words for new ones.
        """
        if self._sealed is None and self._open is None:
            return None
        return {"v": 1, "type": "state", "last": self._sealed, "open": self._open, "ts": time.time()}

    def on_update(self, st: StreamState) -> None:
        finalized = st.finalized or ""
        raw = (st.unfixed or st.text or "").strip()
        live = strip_event_prefix(raw)
        event = _event_label(st)
        if not live and event:
            live = f"[{event}]"
        display = raw if raw else (f"[{event}]" if event else "")
        now = time.monotonic()
        self._open = (
            {"text": live, "language": st.language or "", "utterance_id": int(st.utterance_id)}
            if live
            else None
        )
        extras = _event_payload(st)
        if live != self._last_live or event != self._last_event or (now - self._last_emit) >= 0.04:
            self._last_live = live
            self._last_emit = now
            self.hub.publish(
                {
                    "v": 1,
                    "type": "live",
                    "text": live,
                    "display": display,
                    "language": st.language or "",
                    "speaking": bool(st.speaking),
                    "decoding": bool(st.decoding),
                    "utterance_id": int(st.utterance_id),
                    "gap_sec": float(st.gap_sec),
                    "silence_sec": float(st.silence_sec),
                    "ts": time.time(),
                    **extras,
                }
            )
        if event and event != self._last_event:
            self._last_event = event
            sound = {
                "v": 1,
                "type": "sound",
                "text": f"[{event}]",
                "display": display or f"[{event}]",
                "language": st.language or "",
                "speaking": bool(st.speaking),
                "decoding": bool(st.decoding),
                "utterance_id": int(st.utterance_id),
                "gap_sec": float(st.gap_sec),
                "silence_sec": float(st.silence_sec),
                "ts": time.time(),
                **extras,
            }
            self.hub.publish(sound)
        elif not event:
            self._last_event = ""
        if finalized:
            text = strip_event_prefix(finalized)
            if has_lexical_speech(text):
                self._queue_commit(
                    {
                        "v": 1,
                        "type": "commit",
                        "text": text,
                        "display": finalized.strip() or text,
                        "language": st.language or "",
                        "speaking": False,
                        "decoding": False,
                        "utterance_id": int(st.utterance_id),
                        "ts": time.time(),
                        **extras,
                    },
                    refining=bool(getattr(st, "refining", False)),
                )
        if self.ui is not None:
            self.ui.render(st)
        else:
            st.finalized = ""


def main(argv: list[str] | None = None) -> int:
    from .cli import main as cli_main

    return cli_main(["publish", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    raise SystemExit(main())
