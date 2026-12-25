"""file --quiet, names and terms, ffmpeg input."""

from __future__ import annotations

import io
import json
import shutil
import sys
import tempfile
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

from qwen3_asr_stream import audio, cli
from qwen3_asr_stream.client import DecodeResult, LlamaServerError
from qwen3_asr_stream.offline import speech_pieces
from qwen3_asr_stream.terms import build_context, load_terms

RATE = 16000


def tone(seconds, level=0.1):
    t = np.arange(int(seconds * RATE)) / RATE
    return (level * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds):
    return np.zeros(int(seconds * RATE), dtype=np.float32)


class Client:
    def __init__(self, *replies):
        self.replies = list(replies or ["we are going home"])
        self.calls = []

    def transcribe(self, samples, **kwargs):
        self.calls.append({"samples": samples.size, **kwargs})
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return DecodeResult(raw=reply, language="English", text=reply, latency_ms=1.0, audio_sec=1.0)

    def tokenize(self, text):
        return text.split()


def seconds(pieces):
    return [(round(p.start / RATE, 2), round(p.end / RATE, 2), p.utterance) for p in pieces]


class PieceTests(unittest.TestCase):
    def test_pauses_cut_the_recording(self):
        pcm = np.concatenate([silence(1), tone(2), silence(2), tone(1), silence(0.5), tone(1)])
        self.assertEqual(seconds(speech_pieces(pcm, 24.0, 1.5)), [(1.0, 3.0, 0), (5.0, 7.5, 1)])

    def test_quiet_recordings_are_not_dropped(self):
        pcm = np.concatenate([silence(1), tone(1, level=0.004)])
        self.assertEqual(seconds(speech_pieces(pcm, 24.0, 1.5)), [(1.0, 2.0, 0)])

    def test_long_speech_is_cut_at_its_quietest_point(self):
        pcm = np.concatenate([tone(8.5), tone(0.2, level=0.02), tone(5)])
        first, second = speech_pieces(pcm, 10.0, 1.5)
        self.assertEqual(first.end, second.start)
        self.assertTrue(8.5 <= first.end / RATE <= 8.7, first.end / RATE)

    def test_silence_only_has_no_pieces(self):
        self.assertEqual(speech_pieces(silence(3), 24.0, 1.5), [])


class QuietFileTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def wav(self, name, pcm):
        path = self.folder / name
        path.write_bytes(audio.pcm_to_wav_bytes(pcm))
        return str(path)

    def run_cli(self, client, *argv):
        out, err = io.StringIO(), io.StringIO()
        out.reconfigure = lambda **_: None
        with mock.patch.object(cli, "_connect", return_value=client):
            with redirect_stdout(out), redirect_stderr(err):
                code = cli.main(["file", "--quiet", "--sound-model", "off", *argv])
        return code, out.getvalue(), err.getvalue()

    def test_transcript_on_stdout_progress_on_stderr_one_decode_per_sentence(self):
        client = Client("first line here", "second line here")
        clip = self.wav("a.wav", np.concatenate([tone(2), silence(2), tone(1)]))
        saved = self.folder / "a.jsonl"
        code, out, err = self.run_cli(client, clip, "--save", str(saved))
        self.assertEqual((code, out), (0, "first line here\n\nsecond line here\n"))
        self.assertIn("a.wav: 5.0 of 5.0 s", err)
        self.assertEqual(len(client.calls), 2)
        self.assertEqual([c.get("raw_prefix", "") for c in client.calls], ["", ""])
        rows = [json.loads(line) for line in saved.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(r["start"], r["end"]) for r in rows], [(0.0, 2.0), (4.0, 5.0)])

    def test_several_files_and_a_missing_one(self):
        one, two = self.wav("one.wav", tone(1)), self.wav("two.wav", tone(1))
        code, out, err = self.run_cli(Client(), one, str(self.folder / "gone.wav"), two)
        self.assertEqual(code, 2)
        self.assertEqual(out, "we are going home\n\nwe are going home\n")
        self.assertIn("File not found", err)

    def test_subtitles_take_one_file(self):
        clip = self.wav("a.wav", tone(1))
        code, _, err = self.run_cli(Client(), clip, clip, "--save", str(self.folder / "a.srt"))
        self.assertEqual(code, 2)
        self.assertIn("one file", err)
        self.assertFalse((self.folder / "a.srt").exists())

    def test_a_looping_decode_is_tried_again_damped(self):
        client = Client("black on " * 20, "black on black tonight")
        code, out, _ = self.run_cli(client, self.wav("a.wav", tone(2)))
        self.assertEqual(out, "black on black tonight\n")
        self.assertEqual([c["anti_loop"] for c in client.calls], [False, True])

    def test_terms_reach_the_model(self):
        client = Client()
        terms = self.folder / "names.txt"
        terms.write_text("# people\nSiti\n", encoding="utf-8")
        self.run_cli(client, "--terms", str(terms), "--context", "standup", self.wav("a.wav", tone(1)))
        self.assertEqual(client.calls[0]["context"], "standup\nSiti")

    def test_live_replay_with_save_seals_at_pauses(self):
        clip = self.wav("a.wav", np.concatenate([tone(2), silence(3), tone(2), silence(1)]))
        saved = self.folder / "a.srt"
        client = Client()
        client.rollback_prefix = lambda text, _k: text
        with mock.patch.object(cli, "_connect", return_value=client), mock.patch.object(cli, "LiveTranscript"):
            with redirect_stderr(io.StringIO()):
                code = cli.main(["file", "--sound-model", "off", clip, "--save", str(saved)])
        self.assertEqual(code, 0)
        text = saved.read_text(encoding="utf-8")
        self.assertIn("00:00:00,000 --> 00:00:02,000", text)
        self.assertIn("00:00:05,000 --> 00:00:07,000", text)


class TermsTests(unittest.TestCase):
    def test_one_per_line_with_comments(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t.txt"
            path.write_text("\ufeff# team\nSiti\n\n  Budi Santoso  # lead\nC#\nSiti\n", encoding="utf-8")
            self.assertEqual(load_terms(str(path)), ["Siti", "Budi Santoso", "C#"])

    def test_missing_file_is_a_clear_error(self):
        with self.assertRaisesRegex(ValueError, "Cannot read the terms file"):
            load_terms("no-such-terms.txt")

    def test_the_list_is_cut_to_what_fits_the_context(self):
        terms = [f"name{i}" for i in range(100)]
        with redirect_stderr(io.StringIO()) as err:
            context = build_context(Client(), "", terms, ctx=1024 + 10)
        self.assertEqual(context, ", ".join(terms[:10]))
        self.assertIn("first 10 of 100", err.getvalue())

    def test_an_estimate_is_used_when_the_server_cannot_count(self):
        class NoCount:
            def tokenize(self, _text):
                raise LlamaServerError("no /tokenize")

        with redirect_stderr(io.StringIO()):
            context = build_context(NoCount(), "", ["abcdefgh"] * 50, ctx=1024 + 20)
        self.assertLessEqual(len(context), 60)


class LoadAudioTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_without_ffmpeg_other_files_say_what_is_missing(self):
        with mock.patch("shutil.which", return_value=None):
            with self.assertRaisesRegex(ValueError, "Install ffmpeg"):
                audio.load_audio(str(self.folder / "clip.mp4"))

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not on PATH")
    def test_ffmpeg_reads_what_the_wav_reader_cannot(self):
        path = self.folder / "24bit.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(3)
            w.setframerate(8000)
            w.writeframes(b"\x00\x00\x10" * 8000)
        pcm = audio.load_audio(str(path))
        self.assertEqual(pcm.size, RATE)
        self.assertAlmostEqual(float(pcm[RATE // 2]), 0.125, places=3)


if __name__ == "__main__":
    unittest.main()
