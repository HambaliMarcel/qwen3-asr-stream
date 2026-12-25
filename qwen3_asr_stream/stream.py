"""Qwen3-ASR streaming loop aligned with the official SDK + paper.

Official references
- SDK (`qwen_asr/inference/qwen3_asr.py`):
    chunk_size_sec=2.0, unfixed_chunk_num=2, unfixed_token_num=5
    force_language → assistant prefill `language X<asr_text>` (text-only)
- Paper (arXiv:2601.21337 §streaming): 2 s chunks, 5-token fallback,
    last 4 chunks unfixed
- LID is evaluated on full utterances, not 400 ms slices. Guessing on
    padded short hops is why language ID looked chaotic.
"""

from __future__ import annotations

import sys
import threading
import time
from typing import Callable, Optional

import numpy as np

from .adaptive import RuntimeTuner
from .audio import SAMPLE_RATE
from .client import LlamaAsrClient, StopDecode
from .language_lock import LanguageMixin
from .parse import (
    classify_sound_event_text,
    collapse_loops,
    continuation_language,
    has_lexical_speech,
    language_plausible,
    parse_asr_output,
    prefer_transcript,
    strip_event_prefix,
)
from .sealing import Sentence, SealingMixin, SentenceLog
from .sound_tags import SoundTagMixin, TagWorker
from .state import StreamConfig, StreamState, profile_config
from .vad import EnergyVAD

# Minimum speech-like energy in the leftover buffer to count as an undecoded tail.
TAIL_MIN_SEC = 0.08
TAIL_MIN_RMS = 0.006
# LIVE to LAST batching. A window this long is sealed into LAST at the next
# breath gap, and LIVE starts a fresh window: no overlap, so no echo.
CUT_MIN_SEC = 6.0
CUT_GAP_SEC = 0.35
# No breath gap at all (fast rap): cut anyway so the window never grows past
# what the model decodes in ~200 ms.
HARD_CUT_SEC = 16.0
# Between the two: a long window may cut on any short energy dip (word
# boundary) instead of waiting for a real breath or splitting a word at 16 s.
MID_CUT_SEC = 11.0
MID_CUT_GAP_SEC = 0.15
# A window that has produced no words yet (beat intro, hush the VAD let
# through) is trimmed to this much audio so `language None` can never lock it.
IDLE_TRIM_SEC = 1.0
# Live hops only write the new tail after the prefill, so they never need a
# long budget. A runaway loop is what used to fill 150+ tokens per hop.
LIVE_MAX_TOKENS_CAP = 128
# After a loop is caught, send DRY sampling for this long so the decoder does
# not spiral again on the same beat.
ANTI_LOOP_SEC = 8.0

OnUpdate = Callable[[StreamState], None]


class StreamingAsr(SealingMixin, SoundTagMixin, LanguageMixin):
    def __init__(
        self,
        client: LlamaAsrClient,
        cfg: StreamConfig,
        on_update: Optional[OnUpdate] = None,
        on_sentence: Optional[Callable[[Sentence], None]] = None,
    ):
        self.client = client
        self.cfg = cfg
        self.on_update = on_update
        self.state = StreamState(cfg=cfg)
        self._log = SentenceLog(on_sentence)
        # Samples of audio seen so far: the clock for sentence times.
        self._pos = 0
        self.vad = EnergyVAD() if cfg.vad else None
        self._pann = None
        self._pann_ready = None
        self._pann_failed = False
        self._tag_worker = TagWorker()
        # One on_update at a time: the seal thread emits too.
        self._emit_lock = threading.RLock()
        self._refine_gen = 0
        self._refine_thread: Optional[threading.Thread] = None
        self._last_commit_at = 0.0
        self._last_commit_silence = 0.0
        self._last_loop_at = 0.0
        self._tuner = RuntimeTuner.from_config(cfg)
        self._sound_model_live: Optional[str] = None
        self._sync_pann_model()
        if cfg.language:
            self.state.locked_language = cfg.language
            self.state.language = cfg.language
            self.state.language_status = "forced"

    def _live_hop(self) -> float:
        return self._tuner.hop_sec if self._tuner.enabled else self.cfg.hop_sec

    def _live_pause(self) -> float:
        return (
            self._tuner.silence_commit_sec
            if self._tuner.enabled
            else self.cfg.silence_commit_sec
        )

    def _live_hangover(self) -> float:
        return (
            self._tuner.silence_hangover_sec
            if self._tuner.enabled
            else self.cfg.silence_hangover_sec
        )

    def reset_utterance(self, unlock: bool = False) -> None:
        st = self.state
        st.buffer = np.zeros((0,), dtype=np.float32)
        st.audio_accum = np.zeros((0,), dtype=np.float32)
        st.window_start = None
        st.raw_decoded = ""
        st.text = ""
        st.unfixed = ""
        st.committed = ""
        st.chunk_id = 0
        st.lid_rounds = 0
        st.utterance_langs = []
        # `refining` is owned by the seal thread (see _seal_alive), so the
        # LAST · sealing label survives the reset into the next LIVE line.
        st.sound_label = ""
        st.event_label = ""
        st.event_score = 0.0
        st.event_top = ()
        st.event_is_companion = False
        st.event_updated_at = 0.0
        st.pann_last_sec = 0.0
        st.speech_seen = False
        st.silence_sec = 0.0
        st.silence_flushed = False
        st.gap_sec = 0.0
        st.window_lang = ""
        st.speaking = False
        st.decoding = False
        st.utterance_id += 1
        if unlock and not self.cfg.language:
            st.locked_language = ""
            st.language = ""
            st.language_status = "waiting"
            st.lid_votes = []
        elif self.cfg.language:
            st.language = self.cfg.language
            st.language_status = "forced"
        elif st.locked_language and not unlock:
            st.language = st.locked_language
            st.language_status = "locked"
        else:
            st.language = ""
            st.language_status = "waiting"

    def _clear_sound_tag(self) -> None:
        """Speech resumed after a sound tag: drop the tag and a tag-only line."""
        st = self.state
        if not st.sound_label:
            return
        st.sound_label = ""
        line = (st.unfixed or st.text or "").strip()
        if line.startswith("[") and "]" in line and not has_lexical_speech(strip_event_prefix(line)):
            st.unfixed = ""
            st.text = ""

    def skip(self, seconds: float) -> None:
        """Audio that was recorded but never reached push still takes time."""
        self._pos += int(round(seconds * SAMPLE_RATE))

    def push(self, pcm16k: np.ndarray) -> None:
        x = np.asarray(pcm16k, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return
        st = self.state
        pos = self._pos
        self._pos += x.size
        self._collect_tag()
        st.level = (
            float(self.vad.rms(x))
            if self.vad is not None
            else float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0
        )
        speaking = True
        now = time.monotonic()
        if self.vad is not None:
            speaking = self.vad.is_speech(x)
            dt = x.size / float(SAMPLE_RATE)
            if speaking:
                if (
                    not st.speech_seen
                    and self._last_commit_at > 0
                    and (now - self._last_commit_at) < 0.40
                    and self._live_pause() < 1.45
                    and self._last_commit_silence <= (self._live_pause() + 0.15)
                ):
                    self._tuner.record_early_resume()
                st.speech_seen = True
                st.silence_sec = 0.0
                st.silence_flushed = False
                st.gap_sec = 0.0
                self._clear_sound_tag()
            else:
                # Audio-time, not wall-clock: file mode and a busy decode
                # thread must not stretch or shrink the pause.
                st.gap_sec += dt
                if st.speech_seen and st.gap_sec >= self._live_hangover():
                    st.silence_sec += dt
                if not st.speech_seen:
                    st.speaking = False
                    self._emit()
                    return
        else:
            if speaking:
                st.speech_seen = True
                self._clear_sound_tag()
        st.speaking = bool(speaking)

        hangover = st.speech_seen and not speaking and st.gap_sec < self._live_hangover()
        if speaking or hangover:
            st.buffer = np.concatenate([st.buffer, x], axis=0)
            if st.window_start is None:
                st.window_start = pos
                st.window_end = self._pos
            elif speaking:
                st.window_end = self._pos
        elif st.speech_seen and not st.silence_flushed:
            # Breath gap confirmed. Decode the leftover once (it holds the end
            # of the last word) and then stop feeding silence to the GPU —
            # silence hops only re-emit the line and stall the mic loop.
            st.silence_flushed = True
            self._flush_buffer_decode()

        hop_sec = self._live_hop()
        hop = int(round(hop_sec * SAMPLE_RATE))
        if st.chunk_id == 0 and st.audio_accum.size == 0:
            hop = min(hop, int(max(0.24, self.cfg.min_audio_sec) * SAMPLE_RATE))
        if (speaking or hangover) and st.buffer.size >= hop:
            chunk = st.buffer
            st.buffer = np.zeros((0,), dtype=np.float32)
            self._consume_chunk(chunk)

        # Batching: a long window is moved to LAST at the first breath gap and
        # LIVE keeps going in a fresh window. LAST grows while the speaker
        # never really stops (long rap), and each hop stays ~200 ms.
        if self.vad is not None and st.speech_seen and not speaking:
            win = st.audio_accum.size + st.buffer.size
            breath = st.silence_flushed and st.gap_sec >= max(CUT_GAP_SEC, self._live_hangover())
            dip = st.gap_sec >= MID_CUT_GAP_SEC and win >= int(MID_CUT_SEC * SAMPLE_RATE)
            if (
                (breath and win >= int(CUT_MIN_SEC * SAMPLE_RATE)) or dip
            ) and has_lexical_speech(strip_event_prefix(st.text)):
                self._cut_window()

        commit_after = self._live_pause()
        if (
            self.vad is not None
            and st.speech_seen
            and st.silence_sec >= commit_after
        ):
            live = strip_event_prefix(st.unfixed or st.text or st.committed or "")
            if has_lexical_speech(live) or st.committed:
                self.commit()
                unlock = bool(self.cfg.unlock_on_utterance) and not self.cfg.language
                self.reset_utterance(unlock=unlock)
            elif st.silence_sec >= commit_after + 0.6:
                # False VAD start (hush decoded as language none) — drop it.
                unlock = bool(self.cfg.unlock_on_utterance) and not self.cfg.language
                self.reset_utterance(unlock=unlock)
            self._emit()

    def _flush_buffer_decode(self) -> None:
        """Decode whatever is left in the hop buffer (end of the last word)."""
        st = self.state
        if st.buffer.size == 0:
            return
        chunk = st.buffer
        st.buffer = np.zeros((0,), dtype=np.float32)
        if st.audio_accum.size == 0 and not self._buffer_has_speech_in(chunk):
            return
        self._consume_chunk(chunk, allow_short=True)

    def _buffer_has_speech_in(self, buf: np.ndarray) -> bool:
        n = buf.size
        if n < int(TAIL_MIN_SEC * SAMPLE_RATE):
            return False
        tail = buf[-int(min(n, 0.6 * SAMPLE_RATE)) :]
        if tail.size == 0:
            return False
        rms = float(np.sqrt(np.mean(np.square(tail), dtype=np.float32)))
        if rms < TAIL_MIN_RMS:
            return False
        if self.vad is not None:
            if not self.vad.would_be_speech(tail):
                # One VAD frame can miss soft endings; fall back to RMS.
                return rms >= TAIL_MIN_RMS * 2.0
        return True

    def _note_error(self, what: str, error: Exception) -> None:
        self.state.notice = f"{what}: {type(error).__name__}: {error}"[:200]
        sys.stderr.write(f"{self.state.notice}\n")

    def _show_sound(self, label: str) -> None:
        """A live decode heard only a sound: show it, never drop the transcript."""
        st = self.state
        st.sound_label = label
        if not has_lexical_speech(strip_event_prefix(st.unfixed or st.text or "")):
            st.unfixed = f"[{label}]"

    def _ready_for_decode(self, allow_short: bool) -> bool:
        st = self.state
        audio_sec = st.audio_accum.size / float(SAMPLE_RATE)
        if st.audio_accum.size == 0:
            return False
        min_s = self.cfg.min_audio_sec
        if allow_short:
            return audio_sec >= min_s * 0.6
        # Open LID and locked text both start as soon as the encoder minimum
        # is met, so LIVE is not blank while SPEAKING.
        return audio_sec >= min_s

    def _token_budget(self, audio: np.ndarray, base: int, cap: int) -> int:
        """Keep live hops at the requested cap; grow only for long windows."""
        sec = float(getattr(audio, "size", 0) or 0) / float(SAMPLE_RATE)
        extra = int(max(0.0, sec - 1.0) * 16)
        return min(int(cap), max(int(base), int(base) + extra))

    def _consume_chunk(self, chunk: np.ndarray, allow_short: bool = False) -> None:
        st = self.state
        self._sync_pann_model()
        if st.audio_accum.size == 0:
            st.audio_accum = chunk
        else:
            st.audio_accum = np.concatenate([st.audio_accum, chunk], axis=0)
        self._seal_alive()

        if not self._ready_for_decode(allow_short):
            if not st.force_language:
                st.language_status = "waiting" if not st.lid_votes else "guessing"
            self._emit()
            return

        audio = st.audio_accum
        min_n = int(self.cfg.min_audio_sec * SAMPLE_RATE)
        if audio.size < min_n:
            if not allow_short:
                self._emit()
                return
            audio = np.pad(audio, (0, min_n - int(audio.size)))

        force = st.force_language
        # Official streaming: the window's fixed text (minus the last K
        # tokens) is prefilled and the model only writes the new tail. That
        # is what makes a hop ~150 ms instead of a full re-transcription.
        prefix = ""
        prev_clean = strip_event_prefix(st.text or "")
        # Official mix: first N hops keep an empty prefix so LID can run.
        if st.chunk_id >= int(self.cfg.unfixed_chunk_num) and has_lexical_speech(prev_clean):
            prefix = self.client.rollback_prefix(prev_clean, self.cfg.unfixed_token_num)

        def on_partial(lang: str, text: str) -> None:
            _, clean = parse_asr_output(text, user_language=force or None)
            clean, looped = collapse_loops(clean)
            if looped:
                # Stop paying for the rest of the loop; the final result is
                # collapsed again below and the window is reset.
                raise StopDecode()
            if classify_sound_event_text(clean) and not has_lexical_speech(clean):
                st.sound_label = classify_sound_event_text(clean) or ""
                st.unfixed = f"[{st.sound_label}]"
                self._emit()
                return
            if not clean.strip() or not has_lexical_speech(clean):
                return
            if prefix and len(clean) < len(prev_clean) and prev_clean.startswith(clean):
                # First streamed delta is just the rolled-back prefill —
                # repainting it would make the last words blink every hop.
                return
            st.sound_label = ""
            if not force:
                st.language = lang or st.language
            else:
                st.language = force
            st.unfixed = self._with_event(clean)
            self._emit()

        st.decoding = True
        if not force:
            st.language_status = (
                "mix" if has_lexical_speech(st.unfixed or st.text) else "guessing"
            )
        self._emit()
        anti_loop = (time.monotonic() - self._last_loop_at) < ANTI_LOOP_SEC
        try:
            result = self.client.transcribe(
                audio,
                raw_prefix=prefix,
                context=self.cfg.context,
                force_language=force,
                max_tokens=self._token_budget(audio, self.cfg.max_tokens, LIVE_MAX_TOKENS_CAP),
                temperature=self.cfg.temperature,
                on_partial=on_partial if self.cfg.stream_tokens else None,
                prefill_language=(
                    st.window_lang
                    if st.window_lang and language_plausible(st.window_lang, prev_clean)
                    else None
                ),
                anti_loop=anti_loop,
            )
        finally:
            st.decoding = False

        _, clean = parse_asr_output(result.text, user_language=force or None)
        clean, looped = collapse_loops(clean)
        if looped:
            # Decoder spiral ("black on black on …"). Keep the words before the
            # loop, drop the audio that produced it, and start a fresh window
            # so the continuation prefill cannot carry the loop forward.
            st.loop_hits += 1
            self._last_loop_at = time.monotonic()
            st.last = result
            st.text = self._with_event(clean) if has_lexical_speech(clean) else ""
            st.unfixed = st.text
            self._cut_window(flush=False, min_words=6)
            return
        if has_lexical_speech(clean):
            st.sound_label = ""
        elif classify_sound_event_text(clean) and not has_lexical_speech(clean):
            # LIVE hop: show tag but keep listening.
            self._show_sound(classify_sound_event_text(clean) or "suara non-bicara")
            st.chunk_id += 1
            self._emit()
            return
        else:
            # `language None` / empty. If this window has no words yet, keep
            # only a short tail so a beat intro or hush never becomes a 10 s
            # window the model keeps calling non-speech.
            st.last = result
            self._tuner.record_decode(result)
            if not has_lexical_speech(strip_event_prefix(st.text or "")):
                keep = int(IDLE_TRIM_SEC * SAMPLE_RATE)
                if st.audio_accum.size > keep:
                    st.audio_accum = st.audio_accum[-keep:]
                    if st.window_start is not None:
                        st.window_start = max(st.window_start, st.window_end - keep)
                st.chunk_id = 0
                st.raw_decoded = ""
                if self._pann is not None:
                    self._refresh_event_tag(audio)
                    if st.event_label and self._event_fresh():
                        st.unfixed = f"[{st.event_label}]"
            else:
                st.chunk_id += 1
            self._emit()
            return

        st.last = result
        st.raw_decoded = result.text
        guessed = (result.language or "").strip()
        # Official mix: continue with the model's own tag, never a lexicon guess.
        st.window_lang = continuation_language(guessed, clean)
        merged = self._with_event(clean)
        if st.text and prefix:
            # Continuation must never come back shorter than what LIVE
            # already showed (token cap / early EOS).
            merged = prefer_transcript(st.text, merged)
        st.text = merged
        st.unfixed = merged
        st.chunk_id += 1
        self._tuner.record_decode(result)
        self._sync_pann_model()
        if st.chunk_id % 2 == 0:
            self._refresh_event_tag(audio)
        hard_cut = self.cfg.max_audio_sec if self.cfg.max_audio_sec > 0 else HARD_CUT_SEC
        if st.audio_accum.size >= int(hard_cut * SAMPLE_RATE):
            self._cut_window()
            return

        self._note_language(result.language or "", clean)
        self._emit()

    def _emit(self) -> None:
        with self._emit_lock:
            st = self.state
            st.tune_hop_sec = self._live_hop()
            st.tune_pause_sec = self._live_pause()
            st.adapt_hint = self._tuner.hint if self._tuner.enabled else ""
            if self.on_update is not None:
                self.on_update(st)
