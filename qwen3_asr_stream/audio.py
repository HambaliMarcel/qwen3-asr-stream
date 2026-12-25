"""Microphone capture, resampling, and in-memory WAV encoding."""

from __future__ import annotations

import io
import os
import queue
import shutil
import subprocess
import threading
import wave
from math import gcd
from typing import Optional

import numpy as np

SAMPLE_RATE = 16000


def to_mono(audio: np.ndarray) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 1:
        return x
    if x.ndim == 2:
        if x.shape[0] <= 8 and x.shape[1] > x.shape[0]:
            x = x.T
        return np.mean(x, axis=-1).astype(np.float32)
    return x.reshape(-1).astype(np.float32)


def resample_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    x = to_mono(audio)
    if sr == SAMPLE_RATE or x.size == 0:
        return x.astype(np.float32, copy=False)
    try:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(int(sr), SAMPLE_RATE)
        return resample_poly(x, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    except ImportError:
        n = max(1, int(round(x.size * SAMPLE_RATE / float(sr))))
        old_idx = np.linspace(0.0, 1.0, x.size, endpoint=False)
        new_idx = np.linspace(0.0, 1.0, n, endpoint=False)
        return np.interp(new_idx, old_idx, x).astype(np.float32)


class StreamResampler:
    """Block-by-block resampling to 16 kHz with no seam between blocks.

    Output is held back until the filter has the input it needs on both
    sides, so the result equals resampling the whole signal at once.
    """

    def __init__(self, sr: int):
        g = gcd(int(sr), SAMPLE_RATE)
        self.up = SAMPLE_RATE // g
        self.down = int(sr) // g
        try:
            from scipy.signal import resample_poly
        except ImportError:
            resample_poly = None
        self._poly = resample_poly
        # resample_poly's filter reaches 10 * max(up, down) upsampled samples.
        self._margin = 10 * max(self.up, self.down) // self.up + 2
        self._buf = np.zeros((0,), dtype=np.float32)
        self._start = 0  # input position of _buf[0], a multiple of down
        self._out = 0  # output samples returned so far

    def push(self, block: np.ndarray) -> np.ndarray:
        self._buf = np.concatenate([self._buf, to_mono(block)])
        end = self._start + self._buf.size
        ready = max(self._out, (end - self._margin) * self.up // self.down)
        if ready == self._out:
            return np.zeros((0,), dtype=np.float32)
        if self._poly is not None:
            offset = self._start * self.up // self.down
            out = self._poly(self._buf, self.up, self.down)[self._out - offset : ready - offset]
        else:
            at = np.arange(self._out, ready) * (self.down / self.up) - self._start
            out = np.interp(at, np.arange(self._buf.size), self._buf)
        self._out = ready
        keep = max(0, ready * self.down // self.up - self._margin) // self.down * self.down
        if keep > self._start:
            self._buf = self._buf[keep - self._start :]
            self._start = keep
        return out.astype(np.float32)


def float_pcm(audio: np.ndarray) -> np.ndarray:
    x = np.asarray(audio)
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    else:
        x = x.astype(np.float32, copy=False)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 1.0:
        x = x / peak
    return np.clip(x, -1.0, 1.0)


def pcm_to_wav_bytes(pcm: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    x = float_pcm(pcm)
    i16 = np.clip(np.rint(x * 32767.0), -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(i16.tobytes())
    return buf.getvalue()


def load_wav_file(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw}")
    if nch > 1:
        x = x.reshape(-1, nch).mean(axis=1)
    return resample_16k(x, sr)


def load_audio(path: str) -> np.ndarray:
    """16 kHz mono from a PCM WAV file, or from any audio or video file through ffmpeg."""
    name = os.path.basename(path)
    ffmpeg = shutil.which("ffmpeg")
    if path.lower().endswith(".wav"):
        try:
            return load_wav_file(path)
        except (wave.Error, ValueError, EOFError) as e:
            if not ffmpeg:
                raise ValueError(
                    f"{name}: this is not a plain PCM WAV ({e}). Install ffmpeg and put it on PATH to read it."
                ) from e
    if not ffmpeg:
        raise ValueError(
            f"{name}: only WAV files can be read without ffmpeg. Install ffmpeg and put it on PATH."
        )
    done = subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-i", path, "-vn"]
        + ["-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "pipe:1"],
        capture_output=True,
    )
    if done.returncode:
        reason = done.stderr.decode("utf-8", errors="replace").strip().splitlines()
        raise ValueError(f"{name}: ffmpeg could not read it: {reason[-1] if reason else 'unknown error'}")
    return np.frombuffer(done.stdout, dtype=np.int16).astype(np.float32) / 32768.0


class MicStream:
    """Shared-mode capture into a bounded PCM queue, always 16 kHz mono."""

    def __init__(self, device: Optional[int] = None, block_ms: int = 20):
        self.device = device
        self.block_ms = max(10, int(block_ms))
        self._q: queue.Queue[np.ndarray] = queue.Queue(maxsize=256)
        self._stream = None
        self._in_sr = SAMPLE_RATE
        self._resampler: Optional[StreamResampler] = None
        self._lock = threading.Lock()
        self._lost = 0

    def start(self) -> None:
        import sounddevice as sd

        device = self.device
        info = sd.query_devices(device, "input")
        native_sr = int(info.get("default_samplerate") or SAMPLE_RATE)
        # Prefer native 16 kHz; otherwise capture at device rate and resample.
        try:
            sd.check_input_settings(device=device, channels=1, samplerate=SAMPLE_RATE)
            self._in_sr = SAMPLE_RATE
        except Exception:
            self._in_sr = native_sr
        self._resampler = None if self._in_sr == SAMPLE_RATE else StreamResampler(self._in_sr)

        blocksize = max(64, int(self._in_sr * self.block_ms / 1000.0))

        def callback(indata, frames, time_info, status):  # noqa: ARG001
            self._enqueue(np.asarray(indata[:, 0] if indata.ndim > 1 else indata, dtype=np.float32).copy())

        self._stream = sd.InputStream(
            device=device,
            channels=1,
            samplerate=self._in_sr,
            dtype="float32",
            blocksize=blocksize,
            latency="low",
            callback=callback,
        )
        self._stream.start()

    def _enqueue(self, block: np.ndarray) -> None:
        """Called by the capture thread. When full, the oldest block makes room."""
        while True:
            try:
                self._q.put_nowait(block)
                return
            except queue.Full:
                try:
                    oldest = self._q.get_nowait()
                except queue.Empty:
                    continue
                with self._lock:
                    self._lost += oldest.size

    def _to_16k(self, block: np.ndarray) -> np.ndarray:
        return block if self._resampler is None else self._resampler.push(block)

    def read(self, timeout: float = 0.2) -> np.ndarray:
        try:
            block = self._q.get(timeout=timeout)
        except queue.Empty:
            return np.zeros((0,), dtype=np.float32)
        return self._to_16k(block)

    def take_lost(self) -> float:
        """Seconds of audio thrown away since the last call, because reading fell behind."""
        with self._lock:
            lost, self._lost = self._lost, 0
        return lost / float(self._in_sr)

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None

    def __enter__(self) -> "MicStream":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


def list_input_devices() -> list[tuple[int, str, int]]:
    import sounddevice as sd

    out: list[tuple[int, str, int]] = []
    for i, dev in enumerate(sd.query_devices()):
        if int(dev.get("max_input_channels") or 0) <= 0:
            continue
        # Some Windows drivers put line breaks in the name.
        name = " ".join(str(dev.get("name") or f"device-{i}").split())
        sr = int(dev.get("default_samplerate") or 0)
        out.append((i, name, sr))
    return out
