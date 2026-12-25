"""Where a sealed sentence starts and ends, and which text it is saved with."""

from __future__ import annotations

import io
import threading
import unittest
from contextlib import redirect_stderr

import numpy as np

from qwen3_asr_stream.client import DecodeResult
from qwen3_asr_stream.stream import StreamConfig, StreamingAsr

RATE = 16000
BLOCK = 320


class Client:
    """Live decodes (with on_partial) say `draft`; seals (no prefix, after) say `final`."""

    def __init__(self, draft="we are going home", final=None):
        self.draft = draft
        self.final = final
        self.sealing = threading.Event()
        self.release = threading.Event()
        self.release.set()

    def rollback_prefix(self, text, _k):
        return text

    def transcribe(self, audio, **kwargs):
        text = self.draft
        if threading.current_thread() is not threading.main_thread():
            self.sealing.set()
            self.release.wait(5.0)
            if isinstance(self.final, Exception):
                raise self.final
            text = self.final or self.draft
        return DecodeResult(raw=text, language="English", text=text, latency_ms=10.0, audio_sec=1.0)


def engine(client, **values):
    values.setdefault("refine_on_commit", False)
    cfg = StreamConfig(hop_sec=1.0, auto_tune=False, sound_model="off", stream_tokens=False, **values)
    saved = []
    return StreamingAsr(client, cfg, on_sentence=saved.append), saved


def speak(asr, seconds, level=0.05):
    block = np.full(BLOCK, level, dtype=np.float32)
    for _ in range(int(round(seconds * RATE / BLOCK))):
        asr.push(block)


def quiet(asr, seconds):
    speak(asr, seconds, level=0.0)


class SentenceTimeTests(unittest.TestCase):
    def test_times_are_the_position_of_the_speech_in_the_samples(self):
        asr, saved = engine(Client())
        quiet(asr, 1.0)
        speak(asr, 2.0)
        quiet(asr, 2.0)
        speak(asr, 1.0)
        quiet(asr, 2.0)
        self.assertEqual([(s.start, s.end) for s in saved], [(1.0, 3.0), (5.0, 6.0)])
        self.assertEqual([s.text for s in saved], ["we are going home"] * 2)
        self.assertEqual([s.language for s in saved], ["English"] * 2)

    def test_a_cut_window_is_a_sentence_of_its_own(self):
        asr, saved = engine(Client(), max_audio_sec=2.0)
        speak(asr, 3.0)
        quiet(asr, 2.0)
        self.assertEqual([(s.start, s.end) for s in saved], [(0.0, 2.5), (2.5, 3.0)])
        self.assertEqual(saved[0].utterance, saved[1].utterance)

    def test_audio_lost_before_the_engine_still_counts(self):
        asr, saved = engine(Client())
        asr.skip(10.0)
        speak(asr, 1.0)
        asr.commit()
        self.assertEqual((saved[0].start, saved[0].end), (10.0, 11.0))

    def test_an_intro_without_words_is_not_part_of_the_sentence(self):
        client = Client(draft="")
        asr, saved = engine(client, vad=False)
        speak(asr, 5.0)
        client.draft = "now the words start"
        speak(asr, 1.0)
        asr.commit()
        self.assertEqual((saved[0].start, saved[0].end), (3.5, 6.0))

    def test_committing_twice_saves_the_sentence_once(self):
        asr, saved = engine(Client())
        speak(asr, 1.0)
        asr.commit()
        asr.commit()
        self.assertEqual(len(saved), 1)


class FinalTextTests(unittest.TestCase):
    def test_the_refined_text_is_saved_once(self):
        client = Client(final="we are going home now")
        asr, saved = engine(client, refine_on_commit=True)
        speak(asr, 1.0)
        asr.commit(wait=True)
        asr.finish()
        self.assertEqual([s.text for s in saved], ["we are going home now"])

    def test_a_later_sentence_waits_for_the_one_still_being_refined(self):
        client = Client(final="we are going home now")
        client.release.clear()
        asr, saved = engine(client, refine_on_commit=True, silence_commit_sec=0.5)
        speak(asr, 1.0)
        quiet(asr, 1.5)
        self.assertTrue(client.sealing.wait(5.0))
        asr.cfg.refine_on_commit = asr._tuner.refine_on_commit = False
        client.draft = "and then we sleep"
        speak(asr, 1.0)
        quiet(asr, 1.5)
        self.assertEqual(saved, [])
        client.release.set()
        asr.finish()
        self.assertEqual([s.text for s in saved], ["we are going home now", "and then we sleep"])

    def test_a_failed_refinement_saves_the_live_text(self):
        asr, saved = engine(Client(final=RuntimeError("server gone")), refine_on_commit=True)
        speak(asr, 1.0)
        with redirect_stderr(io.StringIO()):
            asr.commit(wait=True)
        asr.finish()
        self.assertEqual([s.text for s in saved], ["we are going home"])

    def test_a_refinement_that_never_ends_does_not_lose_the_sentence(self):
        client = Client(final="too late")
        client.release.clear()
        self.addCleanup(client.release.set)
        asr, saved = engine(client, refine_on_commit=True)
        speak(asr, 1.0)
        asr.commit()
        asr.finish(timeout=0.1)
        client.release.set()
        asr.join_refine()
        self.assertEqual([s.text for s in saved], ["we are going home"])


if __name__ == "__main__":
    unittest.main()
