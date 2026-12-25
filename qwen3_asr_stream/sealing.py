"""Sealing: LIVE text becomes LAST, is refined behind, and is handed on as sentences."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .audio import SAMPLE_RATE
from .client import StopDecode
from .parse import (
    collapse_loops,
    combine_event_and_transcript,
    has_lexical_speech,
    join_segments,
    merge_languages,
    parse_asr_output,
    prefer_transcript,
    strip_event_prefix,
)

# LAST seal: one full re-decode of the finished window (no prefix), in the
# background, so early frozen-prefix mistakes get a second look.
SEAL_MAX_TOKENS = 128
# How long the end of a session waits for refinements still running.
FINISH_TIMEOUT_SEC = 8.0


@dataclass
class Sentence:
    """One sealed window of speech. Times are seconds into the audio."""

    start: float
    end: float
    language: str
    sound: str
    text: str
    utterance: int = 0
    # False while a refinement may still replace the text.
    final: bool = True


class SentenceLog:
    """Hands sentences on in spoken order, each once, with its final text."""

    def __init__(self, sink: Optional[Callable[[Sentence], None]] = None):
        self._sink = sink
        self._waiting: list[Sentence] = []
        self._changed = threading.Condition(threading.RLock())

    def add(self, sentence: Sentence) -> None:
        with self._changed:
            self._waiting.append(sentence)
            self._flush()

    def settle(self, sentence: Sentence, text: str) -> None:
        with self._changed:
            if not sentence.final:
                sentence.text = text
                sentence.final = True
                self._flush()

    def finish(self, timeout: float = FINISH_TIMEOUT_SEC) -> None:
        """Wait for open refinements, then hand on whatever is left as it is."""
        with self._changed:
            self._changed.wait_for(lambda: not self._waiting, timeout)
            for sentence in self._waiting:
                sentence.final = True
            self._flush()

    def _flush(self) -> None:
        while self._waiting and self._waiting[0].final:
            sentence = self._waiting.pop(0)
            if self._sink is not None:
                self._sink(sentence)
        self._changed.notify_all()


class SealingMixin:
    """The part of StreamingAsr that turns LIVE windows into LAST."""

    def _take_sentence(self, text: str, final: bool) -> Optional[Sentence]:
        """Close the open window's time span and log `text` as its sentence."""
        st = self.state
        start, st.window_start = st.window_start, None
        if start is None or not has_lexical_speech(text):
            return None
        sound = st.event_label if st.event_is_companion and self._event_fresh() else ""
        sentence = Sentence(
            start=start / SAMPLE_RATE,
            end=st.window_end / SAMPLE_RATE,
            language=st.cfg.language or merge_languages(st.utterance_langs) or st.language,
            sound=sound,
            text=text,
            utterance=st.utterance_id,
            final=final,
        )
        self._log.add(sentence)
        return sentence

    def _cut_window(self, flush: bool = True, min_words: int = 0) -> None:
        """Seal the current LIVE window into LAST and start a fresh one.

        No audio is carried over, so the next window can never re-transcribe
        (echo) words that are already in LAST.
        """
        st = self.state
        if flush:
            self._flush_buffer_decode()
        seg = strip_event_prefix(st.text or "")
        if min_words and len(seg.split()) < min_words:
            seg = ""
        if has_lexical_speech(seg):
            with self._emit_lock:
                if self._seal_alive():
                    # An older seal must not paint its paragraph over this one.
                    self._refine_gen += 1
                st.committed = join_segments(st.committed, seg)
                st.finalized = self._with_event(st.committed)
        self._take_sentence(seg, final=True)
        st.audio_accum = np.zeros((0,), dtype=np.float32)
        st.raw_decoded = ""
        st.text = ""
        st.unfixed = ""
        st.chunk_id = 0
        st.window_lang = ""
        st.pann_last_sec = 0.0
        self._emit()

    def commit(self, wait: bool = False, timeout: float = 6.0) -> str:
        """End utterance: LAST shows the live draft instantly, seal re-checks it behind."""
        st = self.state
        # Last word may still be in the buffer: one short decode (~150 ms).
        self._flush_buffer_decode()
        head = st.committed
        seg = strip_event_prefix(st.text or "")
        draft = self._with_event(join_segments(head, seg))
        st.language = merge_languages(st.utterance_langs) or st.language
        if not has_lexical_speech(strip_event_prefix(draft)):
            # Hush / `language None` is not a line: keep LAST as it was.
            st.refining = False
            self._emit()
            return ""
        with self._emit_lock:
            if self._seal_alive():
                # Older seal still in flight: it must not paint over this LAST.
                self._refine_gen += 1
            st.finalized = draft
            st.refining = False
            self._emit()
        utterance_sec = st.audio_accum.size / float(SAMPLE_RATE)
        self._tuner.record_commit(utterance_sec, st.silence_sec)
        self._last_commit_at = time.monotonic()
        self._last_commit_silence = float(st.silence_sec)
        refine = (
            has_lexical_speech(seg)
            and self._tuner.should_refine(utterance_sec, seg, has_tail=False)
            and st.audio_accum.size >= int(self.cfg.min_audio_sec * SAMPLE_RATE)
        )
        sentence = self._take_sentence(seg, final=not refine)
        if refine:
            self._start_refine_background(st.audio_accum.copy(), head, seg, sentence)
        if wait:
            self.join_refine(timeout)
            return self.state.finalized or draft
        return draft

    def finish(self, timeout: float = FINISH_TIMEOUT_SEC) -> None:
        """Call once at the end: every sealed sentence reaches on_sentence."""
        self._log.finish(timeout)

    def join_refine(self, timeout: float = 6.0) -> str:
        t = self._refine_thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)
        return self.state.finalized or ""

    def _seal_alive(self) -> bool:
        t = self._refine_thread
        alive = t is not None and t.is_alive()
        if not alive and self.state.refining:
            self.state.refining = False
        return alive

    def _start_refine_background(
        self, audio: np.ndarray, head: str, seg: str, sentence: Optional[Sentence]
    ) -> None:
        """Full re-decode of the last window in a thread.

        Live hops are never held back for it: the slot is idle anyway during
        the pause that triggered the commit, and the result only replaces the
        last segment of LAST when it is at least as complete as the draft.
        """
        self._refine_gen += 1
        gen = self._refine_gen
        st = self.state
        event_label = (
            st.event_label
            if st.event_is_companion and st.event_label and self._event_fresh()
            else ""
        )
        st.refining = True
        self._emit()

        def paint(seg_text: str) -> None:
            body = strip_event_prefix(seg_text)
            merged = join_segments(head, prefer_transcript(seg, body))
            if event_label:
                merged = combine_event_and_transcript(event_label, merged)
            self.state.finalized = merged

        def run() -> None:
            try:
                sealed = self._refine_audio_snapshot(audio, seg, gen, paint)
            except Exception as e:
                sealed = seg
                self._note_error("LAST seal failed", e)
            # The sentence gets the refined text even when the screen has moved on.
            if sentence is not None:
                self._log.settle(sentence, prefer_transcript(seg, strip_event_prefix(sealed)))
            with self._emit_lock:
                if gen != self._refine_gen:
                    return
                paint(sealed)
                self.state.refining = False
                self._emit()

        self._refine_thread = threading.Thread(target=run, daemon=True)
        self._refine_thread.start()

    def _refine_audio_snapshot(
        self,
        audio: np.ndarray,
        seg: str,
        gen: int,
        paint: Callable[[str], None],
    ) -> str:
        """LAST seal: one full-window decode (no prefix) of the finished segment."""
        body = strip_event_prefix(seg)
        max_tok = self._token_budget(audio, SEAL_MAX_TOKENS, 256)

        def on_partial(_lang: str, text: str) -> None:
            if gen != self._refine_gen:
                return
            _, clean = parse_asr_output(text, user_language=self.cfg.language)
            clean = strip_event_prefix(clean)
            if collapse_loops(clean)[1]:
                raise StopDecode()
            if not clean.strip():
                return
            dw, cw = body.split(), clean.split()
            if len(cw) < max(4, int(len(dw) * 0.72)):
                return
            with self._emit_lock:
                if gen == self._refine_gen:
                    paint(clean)
                    self._emit()

        result = self.client.transcribe(
            audio,
            raw_prefix="",
            context=self.cfg.context,
            force_language=self.cfg.language,
            max_tokens=max_tok,
            temperature=0.01,
            on_partial=on_partial if self.cfg.stream_tokens else None,
        )
        _, clean = parse_asr_output(result.text, user_language=self.cfg.language)
        clean = strip_event_prefix(clean)
        clean, looped = collapse_loops(clean)
        if looped:
            # A looping seal is worse than the live draft it would replace.
            return seg
        if has_lexical_speech(clean):
            return clean
        return seg
