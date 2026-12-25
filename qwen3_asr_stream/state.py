"""Settings and live state of the streaming engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .client import DecodeResult


@dataclass
class StreamConfig:
    hop_sec: float = 0.40
    unfixed_chunk_num: int = 2
    unfixed_token_num: int = 5
    max_audio_sec: float = 24.0
    min_audio_sec: float = 0.50
    max_tokens: int = 128
    temperature: float = 0.01
    language: Optional[str] = None
    context: str = ""
    vad: bool = True
    # 0.7 s was cutting utterances on normal word gaps. Official streaming
    # uses ~2 s chunks; end-of-utterance needs a longer trailing silence.
    silence_commit_sec: float = 1.50
    # Ignore brief energy dips between syllables when counting commit silence.
    silence_hangover_sec: float = 0.45
    stream_tokens: bool = True
    # MIX default: never force language. Official force_language is
    # text-only for ONE language and breaks campur Indo/English.
    # LIVE hops are drafts. LAST is a full official offline pass.
    lid_chunk_sec: float = 1.0
    lid_confirm_chunks: int = 1
    lid_lock: bool = False
    unlock_on_utterance: bool = True
    refine_on_commit: bool = True
    # auto = PANNs CNN6 if torch is installed, off = no sound tags
    sound_model: str = "auto"
    pann_interval_sec: float = 1.5
    pann_min_score: float = 0.45
    auto_tune: bool = True
    manual_fields: set[str] = field(default_factory=set)


def profile_config(name: str) -> StreamConfig:
    name = (name or "auto").strip().lower()
    if name in ("auto", "adaptive", "smart"):
        return StreamConfig(
            hop_sec=0.6,
            unfixed_chunk_num=2,
            unfixed_token_num=5,
            max_audio_sec=24.0,
            min_audio_sec=0.50,
            max_tokens=128,
            silence_commit_sec=1.50,
            silence_hangover_sec=0.45,
            lid_chunk_sec=1.0,
            lid_confirm_chunks=1,
            lid_lock=False,
            unlock_on_utterance=True,
            refine_on_commit=True,
            auto_tune=True,
        )
    if name in ("official", "sdk", "vllm"):
        return StreamConfig(
            hop_sec=2.0,
            unfixed_chunk_num=2,
            unfixed_token_num=5,
            max_audio_sec=0.0,
            min_audio_sec=0.50,
            max_tokens=128,
            silence_commit_sec=1.50,
            lid_chunk_sec=2.0,
            lid_confirm_chunks=1,
            lid_lock=False,
            unlock_on_utterance=True,
            refine_on_commit=True,
            auto_tune=False,
        )
    if name in ("paper",):
        return StreamConfig(
            hop_sec=2.0,
            unfixed_chunk_num=4,
            unfixed_token_num=5,
            max_audio_sec=0.0,
            min_audio_sec=0.50,
            max_tokens=128,
            silence_commit_sec=1.50,
            lid_chunk_sec=2.0,
            lid_confirm_chunks=1,
            lid_lock=False,
            unlock_on_utterance=True,
            refine_on_commit=True,
            auto_tune=False,
        )
    if name in ("balanced", "mid"):
        return StreamConfig(
            hop_sec=1.0,
            unfixed_chunk_num=2,
            unfixed_token_num=5,
            max_audio_sec=24.0,
            min_audio_sec=0.50,
            max_tokens=128,
            silence_commit_sec=1.50,
            lid_chunk_sec=1.0,
            lid_confirm_chunks=1,
            lid_lock=False,
            unlock_on_utterance=True,
            refine_on_commit=True,
            auto_tune=False,
        )
    return StreamConfig(
        hop_sec=0.32,
        unfixed_chunk_num=2,
        unfixed_token_num=5,
        max_audio_sec=24.0,
        min_audio_sec=0.28,
        max_tokens=48,
        silence_commit_sec=0.45,
        silence_hangover_sec=0.16,
        lid_chunk_sec=1.0,
        lid_confirm_chunks=1,
        lid_lock=False,
        unlock_on_utterance=True,
        refine_on_commit=False,
        auto_tune=False,
    )


@dataclass
class StreamState:
    cfg: StreamConfig
    chunk_id: int = 0
    buffer: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    audio_accum: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    raw_decoded: str = ""
    language: str = ""
    locked_language: str = ""
    language_status: str = "waiting"
    lid_votes: list[str] = field(default_factory=list)
    lid_rounds: int = 0
    text: str = ""
    committed: str = ""
    unfixed: str = ""
    finalized: str = ""
    last: Optional[DecodeResult] = None
    utterance_id: int = 0
    speech_seen: bool = False
    silence_sec: float = 0.0
    silence_flushed: bool = False
    # Audio-time since the last speech frame (unlike silence_sec, not gated by
    # the syllable hangover). It drives the step from LIVE to LAST at breath gaps.
    gap_sec: float = 0.0
    # Language tag the model itself emitted for the current window; used to
    # keep the continuation prefill in the model's own format.
    window_lang: str = ""
    # Sample positions of the open window in the audio, for sentence times.
    window_start: Optional[int] = None
    window_end: int = 0
    speaking: bool = False
    decoding: bool = False
    level: float = 0.0
    languages_seen: list[str] = field(default_factory=list)
    utterance_langs: list[str] = field(default_factory=list)
    refining: bool = False
    sound_label: str = ""
    event_label: str = ""
    event_score: float = 0.0
    event_top: tuple[str, ...] = ()
    event_is_companion: bool = False
    event_updated_at: float = 0.0
    pann_last_sec: float = 0.0
    # Last background failure, shown in the dashboard.
    notice: str = ""
    adapt_hint: str = ""
    tune_hop_sec: float = 0.0
    tune_pause_sec: float = 0.0
    # Decoder spirals ("black on black on ...") caught and cut this session.
    loop_hits: int = 0

    @property
    def display_text(self) -> str:
        return ((self.committed + " " if self.committed else "") + self.unfixed).strip()

    @property
    def force_language(self) -> Optional[str]:
        if self.cfg.language:
            return self.cfg.language
        if self.cfg.lid_lock and self.locked_language:
            return self.locked_language
        return None
