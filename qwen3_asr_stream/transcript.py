"""Save sealed sentences as text, subtitles or JSON lines, as they arrive."""

from __future__ import annotations

import json
import math
import sys
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Optional, TextIO

from .sealing import Sentence

FORMATS = (".txt", ".srt", ".vtt", ".jsonl")
APPENDABLE = (".txt", ".jsonl")
SUBTITLES = (".srt", ".vtt")
LINE_CHARS = 42
MIN_CUE_SEC = 1.0
MAX_CUE_SEC = 7.0


def plan_saves(
    names: list[str], overwrite: bool = False, append: bool = False, now: Optional[datetime] = None
) -> list[Path]:
    """Turn --save values into file paths, refusing the ones that cannot be written."""
    if overwrite and append:
        raise ValueError("--overwrite and --append cannot be used together.")
    paths: list[Path] = []
    for name in names:
        path = Path(name)
        if path.is_dir() or name.endswith(("/", "\\")):
            path = path / f"{(now or datetime.now()):%Y-%m-%d %H-%M}.txt"
        suffix = path.suffix.lower()
        if suffix not in FORMATS:
            raise ValueError(f"--save {name}: the name must end in {', '.join(FORMATS)}, or be a folder.")
        if append and suffix not in APPENDABLE:
            raise ValueError(f"--save {name}: only .txt and .jsonl can be continued with --append.")
        if path.exists() and not (overwrite or append):
            hint = "--overwrite or --append" if suffix in APPENDABLE else "--overwrite"
            raise ValueError(f"{path} already exists. Add {hint}, or choose another name.")
        paths.append(path)
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("--save names the same file twice.")
    return paths


def _clock(seconds: float, mark: str) -> str:
    ms = int(round(seconds * 1000))
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{mark}{ms:03d}"


def _wrap(text: str) -> list[str]:
    return textwrap.wrap(text, LINE_CHARS, break_on_hyphens=False)


def _split_words(words: list[str], parts: int) -> list[str]:
    """`words` as about `parts` pieces of similar length."""
    total = sum(len(w) + 1 for w in words)
    out: list[list[str]] = [[] for _ in range(parts)]
    pos = 0
    for word in words:
        out[min(parts - 1, int((pos + len(word) / 2) * parts / total))].append(word)
        pos += len(word) + 1
    return [" ".join(p) for p in out if p]


def subtitle_cues(text: str, start: float, end: float) -> list[tuple[float, float, list[str]]]:
    """Cues of at most two lines, 1 to 7 seconds, time shared by length."""
    lines = _wrap(text)
    pieces = [lines[i : i + 2] for i in range(0, len(lines), 2)]
    needed = math.ceil((end - start) / MAX_CUE_SEC)
    words = text.split()
    if len(pieces) < needed and len(words) > len(pieces):
        pieces = []
        for part in _split_words(words, min(needed, len(words))):
            lines = _wrap(part)
            pieces += [lines[i : i + 2] for i in range(0, len(lines), 2)]
    total = sum(len(" ".join(p)) for p in pieces)
    cues = []
    done = 0
    free = start
    for piece in pieces:
        begin = max(free, start + (end - start) * done / total)
        done += len(" ".join(piece))
        stop = start + (end - start) * done / total
        stop = min(max(stop, begin + MIN_CUE_SEC), begin + MAX_CUE_SEC)
        cues.append((begin, stop, piece))
        free = stop
    return cues


class TranscriptWriter:
    """Writes one format to an open text stream and flushes after every sentence."""

    def __init__(self, stream: TextIO, suffix: str, lead: str = "", name_files: bool = False):
        self.stream = stream
        self.suffix = suffix
        self.name_files = name_files
        self._paragraph: Optional[tuple] = None
        self._lead = lead  # written once before the first paragraph, when appending
        self._cue = 0
        self._free = 0.0
        if suffix == ".vtt":
            stream.write("WEBVTT\n\n")
            stream.flush()

    def write(self, sentence: Sentence, source: str = "") -> None:
        if self.suffix == ".txt":
            self._write_text(sentence, source)
        elif self.suffix == ".jsonl":
            self._write_json(sentence, source)
        else:
            self._write_cues(sentence)
        self.stream.flush()

    def _write_text(self, sentence: Sentence, source: str) -> None:
        paragraph = (source, sentence.utterance)
        if self._paragraph == paragraph:
            self.stream.write(" ")
        elif self._paragraph is not None:
            self.stream.write("\n\n")
        else:
            self.stream.write(self._lead)
        self._paragraph = paragraph
        self.stream.write(sentence.text)

    def _write_json(self, sentence: Sentence, source: str) -> None:
        row = {
            "start": round(sentence.start, 2),
            "end": round(sentence.end, 2),
            "language": sentence.language,
            "sound": sentence.sound,
            "text": sentence.text,
        }
        if self.name_files:
            row["file"] = source
        self.stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _write_cues(self, sentence: Sentence) -> None:
        mark = "," if self.suffix == ".srt" else "."
        start = max(sentence.start, self._free)
        for begin, stop, lines in subtitle_cues(sentence.text, start, max(sentence.end, start)):
            body = "\n".join(lines)
            if self.suffix == ".vtt":
                body = body.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            else:
                self._cue += 1
                self.stream.write(f"{self._cue}\n")
            self.stream.write(f"{_clock(begin, mark)} --> {_clock(stop, mark)}\n{body}\n\n")
            self._free = stop

    def close(self) -> None:
        """End the last line of a text file."""
        if self.suffix == ".txt" and self._paragraph is not None:
            self.stream.write("\n")
        self.stream.flush()


def _open(path: Path, overwrite: bool, append: bool, name_files: bool) -> TranscriptWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    old = path.read_bytes() if append and path.is_file() else b""
    stream = open(path, "a" if append else "w" if overwrite else "x", encoding="utf-8")
    if suffix == ".jsonl" and old and not old.endswith(b"\n"):
        stream.write("\n")  # the last run stopped in the middle of a line
    lead = "" if not old else "\n" if old.endswith(b"\n") else "\n\n"
    return TranscriptWriter(stream, suffix, lead=lead, name_files=name_files)


class Saves:
    """All the --save files of one run."""

    def __init__(
        self, paths: list[Path], overwrite: bool = False, append: bool = False, name_files: bool = False
    ):
        self.paths = paths
        self.writers = [_open(p, overwrite, append, name_files) for p in paths]

    def write(self, sentence: Sentence, source: str = "") -> None:
        for writer in self.writers:
            writer.write(sentence, source)

    def close(self) -> None:
        for writer, path in zip(self.writers, self.paths):
            writer.close()
            writer.stream.close()
            print(f"Saved {path}", file=sys.stderr)
        self.writers = []

    def __enter__(self) -> "Saves":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
