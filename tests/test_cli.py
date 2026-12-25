"""Command line, the microphone loop and doctor, with stand-ins for both ends."""

from __future__ import annotations

import io
import json
import socket
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

from qwen3_asr_stream import cli, doctor, server
from qwen3_asr_stream.audio import MicStream
from qwen3_asr_stream.client import DecodeResult
from qwen3_asr_stream.integrator import JsonlHub, SttPublisher

# What the sister project's start script passes.
BRAIN_FLAGS = (
    "--bus-host 127.0.0.1 --bus-port 18765 --profile ultralow --hop 0.50 --max-tokens 32 "
    "--unfixed-chunks 2 --unfixed-tokens 5 --min-audio 0.40 --pann-interval 0.8 --language mix "
    "--no-lid-lock --silence-commit 1.50 --silence-hangover 0.32 --no-auto-tune --no-refine"
).split()


def parse(*argv):
    return cli.build_parser().parse_args(list(argv))


class ParserTests(unittest.TestCase):
    def test_publish_accepts_the_start_script_flags(self):
        cfg = cli._apply_cli_overrides(cli.profile_config("ultralow"), parse("publish", *BRAIN_FLAGS))
        self.assertEqual((cfg.hop_sec, cfg.max_tokens, cfg.pann_interval_sec), (0.5, 32, 0.8))
        self.assertFalse(cfg.refine_on_commit)

    def test_publish_takes_every_mic_flag(self):
        mic, publish = vars(parse("mic")), vars(parse("publish"))
        self.assertLessEqual(set(mic), set(publish))

    def test_server_flags_work_before_and_after_the_command(self):
        for argv in (("--port", "1", "mic"), ("mic", "--port", "1")):
            self.assertEqual(parse(*argv).port, 1)
        self.assertTrue(parse("mic", "--start-server").start_server)

    def test_flags_that_did_nothing_are_gone(self):
        for flag in ("--sound-gate-conf=1", "--pann-block-score=1", "--no-sound-gate", "--relid-after=1"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse("mic", flag)

    def test_help_groups_the_flags(self):
        with redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit):
            parse("mic", "--help")
        for group in ("server:", "audio:", "language:", "output:", "sound tags:", "advanced:"):
            self.assertIn(group, out.getvalue())

    def test_terms_default_comes_from_the_environment(self):
        with mock.patch.dict("os.environ", {"QWEN_ASR_TERMS": "names.txt"}):
            self.assertEqual(parse("mic").terms, "names.txt")


class Mic:
    """Half a second of silence, two of speech, then Ctrl+C."""

    def __init__(self, **_):
        blocks = [np.zeros(320, np.float32)] * 25 + [np.full(320, 0.05, np.float32)] * 100
        self.blocks = iter(blocks)

    def start(self):
        pass

    def stop(self):
        pass

    def take_lost(self):
        return 0.0

    def read(self, timeout=0.0):
        block = next(self.blocks, None)
        if block is None:
            raise KeyboardInterrupt
        return block


class Client:
    def rollback_prefix(self, text, _k):
        return text

    def transcribe(self, _audio, **_):
        text = "we are going home"
        return DecodeResult(raw=text, language="English", text=text, latency_ms=10.0, audio_sec=1.0)


class MicLoopTests(unittest.TestCase):
    def test_ctrl_c_seals_and_saves_the_open_sentence(self):
        with tempfile.TemporaryDirectory() as folder:
            saved = Path(folder) / "talk.jsonl"
            with mock.patch.object(cli, "MicStream", Mic), mock.patch.object(cli, "_connect", return_value=Client()):
                with mock.patch.object(cli, "LiveTranscript"), redirect_stderr(io.StringIO()):
                    code = cli.main(["mic", "--sound-model", "off", "--save", str(saved)])
            row = json.loads(saved.read_text(encoding="utf-8"))
        self.assertEqual((code, row["start"], row["end"]), (0, 0.5, 2.5))

    def test_a_microphone_that_cannot_open_is_one_line(self):
        with mock.patch.object(cli, "MicStream", side_effect=RuntimeError("no device")):
            with mock.patch.object(cli, "_connect", return_value=Client()):
                with mock.patch.object(cli, "LiveTranscript"), redirect_stderr(io.StringIO()) as err:
                    code = cli.main(["mic"])
        self.assertEqual(code, 2)
        self.assertIn("Cannot open the microphone: no device", err.getvalue())

    def test_audio_dropped_by_a_slow_reader_is_counted(self):
        mic = MicStream()
        for _ in range(mic._q.maxsize + 50):
            mic._enqueue(np.zeros(320, np.float32))
        self.assertEqual(mic.take_lost(), 1.0)
        self.assertEqual(mic.take_lost(), 0.0)


class PublishTests(unittest.TestCase):
    def test_publish_runs_the_microphone_and_the_bus(self):
        sent = []
        with mock.patch.object(cli, "MicStream", Mic), mock.patch.object(cli, "_connect", return_value=Client()):
            with mock.patch.object(JsonlHub, "publish", lambda _hub, payload: sent.append(payload)):
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    code = cli.main(["publish", "--no-ui", "--bus-port", "0", "--sound-model", "off"])
        self.assertEqual(code, 0)
        self.assertEqual([e["text"] for e in sent if e["type"] == "commit"], ["we are going home"])


class NewSubscriberTests(unittest.TestCase):
    def test_gets_the_last_sentence_and_the_open_line_at_once(self):
        hub = JsonlHub("127.0.0.1", 0)
        publisher = SttPublisher(hub)
        hub.greeting = publisher.state_event
        hub.start()
        self.addCleanup(hub.close)
        publisher._queue_commit(
            {"type": "commit", "text": "done line", "language": "English", "utterance_id": 1, "ts": 1.0},
            refining=False,
        )

        class State:
            finalized = ""
            unfixed = text = "still talking"
            language = "English"
            speaking = decoding = False
            utterance_id = 2
            gap_sec = silence_sec = 0.0

        publisher.on_update(State())
        conn = socket.create_connection(("127.0.0.1", hub._sock.getsockname()[1]), timeout=5.0)
        self.addCleanup(conn.close)
        event = json.loads(conn.makefile("rb").readline())
        self.assertEqual(event["type"], "state")
        self.assertEqual(event["last"]["text"], "done line")
        self.assertEqual(event["open"]["text"], "still talking")
        self.assertNotIn("text", event)

    def test_nothing_said_yet_sends_nothing(self):
        self.assertIsNone(SttPublisher(JsonlHub()).state_event())


class DoctorTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.files = []
        for name in ("llama-server.exe", "model.gguf", "mmproj.gguf"):
            path = Path(folder.name) / name
            path.write_bytes(b"x")
            self.files.append(str(path))

    def check(self, up=True, props=None, files=None, devices=((1, "Desk mic", 48000),), argv=()):
        exe, model, mmproj = files or self.files
        args = parse("doctor", "--llama-server", exe, "--model", model, "--mmproj", mmproj, *argv)
        client = mock.Mock()
        client.health.return_value = up
        client.props.return_value = props or {"model_path": "C:/m/Qwen3-ASR-1.7B-Q4_K_M.gguf"}
        with mock.patch.object(doctor, "LlamaAsrClient", return_value=client):
            with mock.patch.object(doctor, "list_input_devices", return_value=list(devices)):
                with redirect_stdout(io.StringIO()) as out:
                    code = doctor.run(args, "http://127.0.0.1:1")
        return code, out.getvalue()

    def test_all_well(self):
        code, out = self.check()
        self.assertEqual(code, 0, out)
        for name in ("server", "llama-server", "model", "projector", "microphones"):
            self.assertIn(f"{name}: OK", out)

    def test_no_server(self):
        code, out = self.check(up=False)
        self.assertEqual(code, 1)
        self.assertIn("serve", out)

    def test_wrong_model_or_no_audio(self):
        self.assertEqual(self.check(props={"model_path": "gemma.gguf"})[0], 1)
        self.assertEqual(self.check(props={"modalities": {"audio": False}})[0], 1)

    def test_missing_files_matter_only_without_a_server(self):
        gone = [self.files[0], "gone.gguf", self.files[2]]
        self.assertEqual(self.check(files=gone)[0], 0)
        code, out = self.check(up=False, files=gone)
        self.assertIn("model: not found", out)
        self.assertEqual(code, 1)

    def test_no_microphone(self):
        self.assertEqual(self.check(devices=())[0], 1)

    def test_listen_tells_a_muted_microphone(self):
        class Muted(Mic):
            def __init__(self, **_):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def read(self, timeout=0.0):
                return np.zeros(320, np.float32)

        with mock.patch.object(doctor, "MicStream", Muted):
            code, out = self.check(argv=("--listen", "0.05"))
        self.assertEqual(code, 1)
        self.assertIn("no signal: muted?", out)


class LlamaServerPathTests(unittest.TestCase):
    def test_llama_server_is_found_on_path(self):
        with mock.patch.dict("os.environ", clear=True):
            with mock.patch.object(server, "DEFAULT_LLAMA_DIR", Path("no-such-dir")):
                with mock.patch("shutil.which", return_value="found/llama-server"):
                    self.assertEqual(server.resolve_paths()[0], Path("found/llama-server").absolute())


if __name__ == "__main__":
    unittest.main()
