"""Sound tags (music, singing, cough) for StreamingAsr, tagged off the mic thread."""

from __future__ import annotations

import threading
import time
from typing import Optional

import numpy as np

from .audio import SAMPLE_RATE
from .parse import combine_event_and_transcript, has_lexical_speech, strip_event_prefix

# Companion tags go stale fast (music stops, cough ends). Never prefix a
# transcript with a tag older than this.
EVENT_TTL_SEC = 4.0


class TagWorker:
    """Runs PANNs off the mic thread. Only the newest submitted clip is tagged."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._job: Optional[tuple] = None
        self._done: Optional[tuple] = None
        self._thread: Optional[threading.Thread] = None

    def submit(self, tagger, audio: np.ndarray, utterance_id: int) -> None:
        with self._cond:
            self._job = (tagger, audio, utterance_id)
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="asr-pann", daemon=True)
                self._thread.start()
            self._cond.notify()

    def take(self) -> Optional[tuple]:
        """(utterance_id, tag, error) of the newest finished clip, once."""
        with self._cond:
            done, self._done = self._done, None
            return done

    def _run(self) -> None:
        while True:
            with self._cond:
                while self._job is None:
                    self._cond.wait()
                tagger, audio, utterance_id = self._job
                self._job = None
            tag, error = None, None
            try:
                tag = tagger.tag(audio)
            except Exception as e:
                error = e
            with self._cond:
                self._done = (utterance_id, tag, error)


class SoundTagMixin:
    """The part of StreamingAsr that picks, runs and applies the sound tagger."""

    def _effective_sound_model(self) -> str:
        if self._tuner.enabled and "sound_model" not in self._tuner.locked:
            return self._tuner.sound_model
        return self.cfg.sound_model

    def _sync_pann_model(self) -> None:
        mode = self._effective_sound_model()
        if mode != self._sound_model_live:
            self._sound_model_live = mode
            self._pann = self._init_pann(mode)
        self.state.adapt_hint = self._tuner.hint

    def _init_pann(self, mode: str):
        if self._pann_failed or mode == "off":
            return None
        from .pann_cnn6 import get_tagger

        if self._pann_ready is None:
            self._pann_ready = get_tagger(min_score=self.cfg.pann_min_score)
        return self._pann_ready

    def _pann_interval(self) -> float:
        if self._tuner.enabled and "pann_interval_sec" not in self._tuner.locked:
            return self._tuner.pann_interval_sec
        return self.cfg.pann_interval_sec

    def _event_fresh(self) -> bool:
        st = self.state
        return bool(st.event_label) and (time.monotonic() - st.event_updated_at) < EVENT_TTL_SEC

    def _refresh_event_tag(self, audio: np.ndarray) -> None:
        """Hand the newest audio to the tag worker. _collect_tag applies the result."""
        if self._pann is None or audio.size < int(0.8 * SAMPLE_RATE):
            return
        st = self.state
        now = time.monotonic()
        # PANNs is a slow clip tagger; 1.5 s cadence is plenty for display tags.
        if st.pann_last_sec and (now - st.pann_last_sec) < self._pann_interval():
            return
        st.pann_last_sec = now
        self._tag_worker.submit(self._pann, audio[-int(6.0 * SAMPLE_RATE) :].copy(), st.utterance_id)

    def _collect_tag(self) -> None:
        done = self._tag_worker.take()
        if done is None:
            return
        utterance_id, tag, error = done
        st = self.state
        if error is not None:
            # Sound tags are optional: drop them and keep transcribing.
            self._pann_failed = True
            self._pann = self._pann_ready = None
            self._note_error("sound tags off", error)
            self._emit()
            return
        if utterance_id != st.utterance_id:
            return
        if tag is None or not tag.label:
            if not self._event_fresh():
                # Expired: a stale "[musik]" must not stick to unrelated speech.
                st.event_label = ""
                st.event_score = 0.0
                st.event_top = ()
                st.event_is_companion = False
            return
        st.event_label = tag.label
        st.event_score = tag.score
        st.event_top = tag.top_labels
        st.event_is_companion = bool(tag.is_companion)
        st.event_updated_at = time.monotonic()
        if st.speech_seen and not has_lexical_speech(strip_event_prefix(st.unfixed or st.text or "")):
            st.unfixed = f"[{tag.label}]"
        self._emit()

    def _with_event(self, text: str) -> str:
        st = self.state
        body = strip_event_prefix(text)
        # Only fresh *companion* tags (music/singing) are prefixed onto real
        # speech. Informational labels must never rewrite the transcript.
        if (
            has_lexical_speech(body)
            and st.event_is_companion
            and self._event_fresh()
            and st.event_label
        ):
            return combine_event_and_transcript(st.event_label, body)
        if body:
            return body
        if st.event_label and self._event_fresh():
            return f"[{st.event_label}]"
        return text
