"""Transcribe a whole recording: cut it at pauses, decode each piece once.

With nobody watching there is no use for the live decodes: the live engine
replaces their text with one full decode of the finished window, which is the
only decode made here.
"""

from __future__ import annotations

import sys
from typing import Iterator, NamedTuple

import numpy as np

from .audio import SAMPLE_RATE
from .client import LlamaAsrClient
from .language_lock import shown_language
from .parse import collapse_loops, has_lexical_speech, infer_languages, parse_asr_output, strip_event_prefix
from .sealing import Sentence
from .state import StreamConfig
from .stream import CUT_GAP_SEC, CUT_MIN_SEC, HARD_CUT_SEC, MID_CUT_GAP_SEC, MID_CUT_SEC

FRAME = SAMPLE_RATE // 50
# Extra audio around the speech, so soft first and last sounds are kept.
PAD = SAMPLE_RATE // 5
MIN_SPEECH_SEC = 0.1
# A piece that must be cut without a pause is cut at its quietest point this
# close to the limit.
CUT_SEARCH_SEC = 3.0


class Piece(NamedTuple):
    start: int  # first sample of speech
    end: int
    utterance: int  # pieces with no real pause between them share one


def _frames(seconds: float) -> int:
    return int(seconds * SAMPLE_RATE / FRAME)


def speech_pieces(pcm: np.ndarray, max_sec: float, pause_sec: float) -> list[Piece]:
    """Where the speech is, cut the way the live engine cuts it."""
    count = pcm.size // FRAME
    if count == 0:
        return []
    rms = np.sqrt(np.mean(np.square(pcm[: count * FRAME].reshape(count, FRAME)), axis=1))
    # Relative to the loud parts, so a quiet recording is not thrown away.
    threshold = float(np.clip(0.1 * np.percentile(rms, 95), 0.0015, 0.02))
    loud = np.flatnonzero(rms >= threshold)
    if loud.size == 0:
        return []
    runs = np.split(loud, np.flatnonzero(np.diff(loud) > 1) + 1)

    spans: list[list[int]] = []  # [first frame, frame after the last, utterance]
    utterance = 0
    for run in runs:
        first, stop = int(run[0]), int(run[-1]) + 1
        if spans:
            length = spans[-1][1] - spans[-1][0]
            gap = first - spans[-1][1]
            paused = gap >= _frames(pause_sec)
            breath = length >= _frames(CUT_MIN_SEC) and gap >= _frames(CUT_GAP_SEC)
            dip = length >= _frames(MID_CUT_SEC) and gap >= _frames(MID_CUT_GAP_SEC)
            if not (paused or breath or dip):
                spans[-1][1] = stop
                continue
            utterance += paused
        spans.append([first, stop, utterance])

    pieces: list[Piece] = []
    longest = _frames(max_sec)
    for first, stop, utterance in spans:
        if stop - first < _frames(MIN_SPEECH_SEC):
            continue
        while stop - first > longest:
            search = first + longest - _frames(CUT_SEARCH_SEC)
            cut = search + int(np.argmin(rms[search : first + longest]))
            pieces.append(Piece(first * FRAME, cut * FRAME, utterance))
            first = cut
        pieces.append(Piece(first * FRAME, stop * FRAME, utterance))
    return pieces


def _decode(client: LlamaAsrClient, audio: np.ndarray, cfg: StreamConfig) -> tuple[str, str]:
    """(language tag, text) of one piece; damped second try if the decoder looped."""
    seconds = audio.size / SAMPLE_RATE
    for anti_loop in (False, True):
        result = client.transcribe(
            audio,
            context=cfg.context,
            force_language=cfg.language,
            max_tokens=min(256, max(128, 128 + int((seconds - 1.0) * 16))),
            temperature=cfg.temperature,
            anti_loop=anti_loop,
        )
        _, text = parse_asr_output(result.text, user_language=cfg.language)
        text, looped = collapse_loops(strip_event_prefix(text))
        if not looped:
            break
    return result.language, text


def transcribe_file(
    client: LlamaAsrClient, pcm: np.ndarray, cfg: StreamConfig, tagger=None
) -> Iterator[Sentence]:
    """Sentences of a whole recording, in order, each decoded once."""
    max_sec = cfg.max_audio_sec if cfg.max_audio_sec > 0 else HARD_CUT_SEC
    if cfg.vad:
        pieces = speech_pieces(pcm, max_sec, cfg.silence_commit_sec)
    else:
        step = int(max_sec * SAMPLE_RATE)
        pieces = [Piece(i, min(pcm.size, i + step), 0) for i in range(0, pcm.size, step)]
    shortest = int(cfg.min_audio_sec * SAMPLE_RATE)
    for index, piece in enumerate(pieces):
        after = pieces[index - 1].end if index else 0
        before = pieces[index + 1].start if index + 1 < len(pieces) else pcm.size
        audio = pcm[max(after, piece.start - PAD) : min(before, piece.end + PAD)]
        audio = np.pad(audio, (0, max(0, shortest - audio.size)))
        tagged, text = _decode(client, audio, cfg)
        if not has_lexical_speech(text):
            continue
        sound = ""
        if tagger is not None:
            try:
                tag = tagger.tag(audio)
                sound = tag.label if tag and tag.is_companion else ""
            except Exception as e:
                print(f"sound tags off: {type(e).__name__}: {e}", file=sys.stderr)
                tagger = None
        yield Sentence(
            start=piece.start / SAMPLE_RATE,
            end=piece.end / SAMPLE_RATE,
            language=cfg.language or shown_language(tagged, infer_languages(text, tagged)),
            sound=sound,
            text=text,
            utterance=piece.utterance,
        )
