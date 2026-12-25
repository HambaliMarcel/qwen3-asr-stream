"""StreamingAsr commit, loop cut and background tagging with a scripted client."""

from __future__ import annotations

import io
import threading
import time
import unittest
from contextlib import redirect_stderr
from unittest import mock

import numpy as np

from qwen3_asr_stream import stream
from qwen3_asr_stream.client import DecodeResult, StopDecode
from qwen3_asr_stream.pann_cnn6 import EventTag
from qwen3_asr_stream.stream import StreamConfig, StreamingAsr

SECOND = np.full(16000, 0.05, dtype=np.float32)


class ScriptedClient:
    """Answers each decode with the next line; the last one repeats."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def rollback_prefix(self, text, _k):
        return text

    def transcribe(self, audio, **kwargs):
        self.calls.append({"samples": audio.size, **kwargs})
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        on_partial = kwargs.get("on_partial")
        if on_partial is not None:
            try:
                on_partial("English", reply)
            except StopDecode:
                pass
        return DecodeResult(raw=reply, language="English", text=reply, latency_ms=10.0, audio_sec=1.0)


def engine(client, **values) -> StreamingAsr:
    cfg = StreamConfig(hop_sec=1.0, vad=False, auto_tune=False, sound_model="off", **values)
    asr = StreamingAsr(client, cfg)
    asr.lasts = []
    asr.on_update = lambda st: asr.lasts.append(st.finalized)
    return asr


class CommitTests(unittest.TestCase):
    def test_commit_shows_the_draft_then_the_sealed_line(self):
        client = ScriptedClient("we are going home", "we are going home now")
        asr = engine(client)
        asr.push(SECOND)
        self.assertEqual(asr.state.text, "we are going home")
        self.assertEqual(asr.commit(wait=True), "we are going home now")
        self.assertIn("we are going home", asr.lasts)
        self.assertFalse(asr.state.refining)

    def test_commit_decodes_the_leftover_buffer(self):
        client = ScriptedClient("first words here", "first words here and more")
        asr = engine(client, refine_on_commit=False)
        asr.push(SECOND)
        asr.push(SECOND[:8000])
        self.assertEqual(asr.commit(), "first words here and more")
        self.assertEqual(client.calls[-1]["samples"], 24000)

    def test_reset_starts_a_clean_utterance(self):
        asr = engine(ScriptedClient("hello there my friend"), refine_on_commit=False)
        asr.push(SECOND)
        asr.commit()
        uid = asr.state.utterance_id
        asr.reset_utterance()
        self.assertEqual(asr.state.utterance_id, uid + 1)
        self.assertEqual((asr.state.text, asr.state.committed, asr.state.audio_accum.size), ("", "", 0))

    def test_cut_window_moves_live_into_last(self):
        client = ScriptedClient("this is the first part", "this is the second part")
        asr = engine(client, refine_on_commit=False)
        asr.push(SECOND)
        asr._cut_window()
        self.assertEqual(asr.state.committed, "this is the first part")
        self.assertEqual((asr.state.text, asr.state.audio_accum.size), ("", 0))
        asr.push(SECOND)
        self.assertEqual(asr.commit(), "this is the first part this is the second part")

    def test_failed_seal_keeps_the_draft_and_says_so(self):
        asr = engine(ScriptedClient("we are going home", RuntimeError("server gone")))
        asr.push(SECOND)
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(asr.commit(wait=True), "we are going home")
        self.assertIn("server gone", err.getvalue())
        self.assertIn("server gone", asr.state.notice)


class LoopCutTests(unittest.TestCase):
    def test_loop_is_cut_and_the_next_decode_is_damped(self):
        loop = "one two three four five six " + "black on " * 20
        client = ScriptedClient(loop, "a new line after it")
        asr = engine(client)
        asr.push(SECOND)
        st = asr.state
        self.assertEqual(st.loop_hits, 1)
        self.assertEqual(st.committed, "one two three four five six black on black on")
        self.assertEqual((st.text, st.audio_accum.size, st.chunk_id), ("", 0, 0))
        asr.push(SECOND)
        self.assertTrue(client.calls[-1]["anti_loop"])
        self.assertEqual(client.calls[-1]["samples"], 16000)


class Tagger:
    def __init__(self, result):
        self.result = result
        self.gate = threading.Event()
        self.seen: list[int] = []

    def tag(self, audio):
        self.seen.append(audio.size)
        self.gate.wait(5.0)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def collect(asr, check) -> bool:
    deadline = time.time() + 3.0
    while time.time() < deadline:
        asr._collect_tag()
        if check():
            return True
        time.sleep(0.01)
    return False


class TagWorkerTests(unittest.TestCase):
    def test_slow_tagger_does_not_hold_up_push(self):
        asr = engine(ScriptedClient("we are going home"))
        asr._pann = tagger = Tagger(EventTag(label="musik", score=0.9, is_companion=True))
        self.addCleanup(tagger.gate.set)
        started = time.monotonic()
        asr.push(SECOND)
        asr.push(SECOND)
        self.assertLess(time.monotonic() - started, 2.0)
        tagger.gate.set()
        self.assertTrue(collect(asr, lambda: asr.state.event_label == "musik"))

    def test_only_the_newest_clip_waits(self):
        worker = stream._TagWorker()
        tagger = Tagger(None)
        worker.submit(tagger, np.zeros(1), 0)
        deadline = time.time() + 3.0
        while not tagger.seen and time.time() < deadline:
            time.sleep(0.01)
        worker.submit(tagger, np.zeros(2), 0)
        worker.submit(tagger, np.zeros(3), 0)
        tagger.gate.set()
        while len(tagger.seen) < 2 and time.time() < deadline:
            time.sleep(0.01)
        time.sleep(0.05)
        self.assertEqual(tagger.seen, [1, 3])

    def test_tagger_error_turns_tags_off_and_keeps_the_session(self):
        asr = engine(ScriptedClient("we are going home"))
        asr._pann = tagger = Tagger(OSError("download failed"))
        tagger.gate.set()
        with redirect_stderr(io.StringIO()):
            asr.push(SECOND)
            asr.push(SECOND)
            self.assertTrue(collect(asr, lambda: asr._pann is None))
        self.assertIn("download failed", asr.state.notice)
        self.assertIsNone(asr._init_pann("pann"))
        asr.push(SECOND)
        self.assertEqual(asr.state.text, "we are going home")


class SoundGateWindowTests(unittest.TestCase):
    def test_only_the_last_second_is_analyzed(self):
        asr = engine(ScriptedClient("we are going home"))
        with mock.patch.object(stream, "analyze_sound", wraps=stream.analyze_sound) as analyze:
            for level in (0.01, 0.02, 0.03):
                asr.push(np.full(16000, level, dtype=np.float32))
        sizes = [call.args[0].size for call in analyze.call_args_list]
        self.assertEqual(sizes, [16000, 16000, 16000])
        self.assertAlmostEqual(float(analyze.call_args.args[0][0]), 0.03, places=6)


class VadProbeTests(unittest.TestCase):
    def test_leftover_check_does_not_move_the_noise_floor(self):
        asr = StreamingAsr(ScriptedClient(""), StreamConfig(sound_model="off"))
        asr.vad.is_speech(np.full(320, 0.004, dtype=np.float32))
        floor = asr.vad.noise_rms
        asr._buffer_has_speech_in(np.full(16000, 0.0062, dtype=np.float32))
        self.assertEqual(asr.vad.noise_rms, floor)


if __name__ == "__main__":
    unittest.main()
