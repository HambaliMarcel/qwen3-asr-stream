"""`doctor`: check each thing that is needed and say what to do. Starts nothing."""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import time
from pathlib import Path

from .audio import MicStream, list_input_devices
from .client import LlamaAsrClient
from .pann_cnn6 import checkpoint_path
from .server import MODEL_PAGE, resolve_paths
from .terms import load_terms

# Loudest 20 ms block below this is digital silence or close to it.
NO_SIGNAL_RMS = 0.0015
QUIET_RMS = 0.006


class Report:
    def __init__(self) -> None:
        self.failed = False

    def ok(self, name: str, detail: str) -> None:
        print(f"{name}: OK, {detail}")

    def note(self, name: str, text: str) -> None:
        """Something optional or worth knowing. Does not fail the check."""
        print(f"{name}: {text}")

    def fail(self, name: str, text: str) -> None:
        self.failed = True
        print(f"{name}: {text}")


def _check_server(report: Report, url: str) -> bool:
    client = LlamaAsrClient(url)
    if not client.health():
        report.fail(
            "server",
            f"no answer at {url}. Run `python -m qwen3_asr_stream serve`, or add --start-server.",
        )
        return False
    props = client.props()
    model = Path(str(props.get("model_path") or "")).name
    if model and not ("qwen3" in model.lower() and "asr" in model.lower()):
        report.fail("server", f"answers at {url} but has {model} loaded. Start it with a Qwen3-ASR model.")
    elif (props.get("modalities") or {}).get("audio") is False:
        report.fail("server", f"answers at {url} but takes no audio. Start it with the projector (--mmproj).")
    else:
        report.ok("server", f"answers at {url} with {model or 'an unnamed model'}")
    return True


def _check_files(report: Report, args: argparse.Namespace, server_up: bool) -> None:
    exe, model, mmproj = resolve_paths(args.llama_server, args.model, args.mmproj)
    # A server that already answers does not need these files here.
    missing = report.note if server_up else report.fail
    only = " Only needed to start a server here." if server_up else ""
    for name, path, fix in (
        ("llama-server", exe, "Set LLAMA_SERVER or --llama-server, or put it on PATH."),
        ("model", model, f"Set QWEN_ASR_MODEL, QWEN_ASR_MODELS_DIR or --model, or get it from {MODEL_PAGE}."),
        ("projector", mmproj, f"Set QWEN_ASR_MMPROJ, QWEN_ASR_MODELS_DIR or --mmproj, or get it from {MODEL_PAGE}."),
    ):
        if path.is_file():
            report.ok(name, str(path))
        else:
            missing(name, f"not found at {path}. {fix}{only}")


def _check_extras(report: Report, args: argparse.Namespace) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        report.ok("ffmpeg", ffmpeg)
    else:
        report.note("ffmpeg", "not found, so only WAV files can be read. Install it and put it on PATH.")
    if importlib.util.find_spec("torch") is None:
        report.note("sound tagger", "torch is not installed, so no sound tags. pip install -r requirements-pann.txt")
    elif checkpoint_path().is_file():
        report.ok("sound tagger", "torch and the model file are present")
    else:
        report.ok("sound tagger", "torch is present; the model (about 24 MB) is downloaded on first use")
    if args.terms:
        try:
            report.ok("terms", f"{len(load_terms(args.terms))} in {args.terms}")
        except ValueError as e:
            report.fail("terms", str(e))


def _listen(report: Report, device, seconds: float) -> None:
    print(f"Listening for {seconds:g} seconds, say something...", flush=True)
    loudest = 0.0
    try:
        with MicStream(device=device, block_ms=20) as mic:
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                block = mic.read(timeout=0.15)
                if block.size:
                    loudest = max(loudest, float((block**2).mean() ** 0.5))
    except Exception as e:
        report.fail("input level", f"cannot open the microphone: {e}")
        return
    if loudest < NO_SIGNAL_RMS:
        report.fail("input level", "no signal: muted? Check the mute switch and the input device (--device).")
    elif loudest < QUIET_RMS:
        report.note("input level", f"very quiet ({loudest:.4f}). Raise the input volume or move closer.")
    else:
        report.ok("input level", f"{loudest:.4f}")


def _check_microphone(report: Report, args: argparse.Namespace) -> None:
    try:
        devices = list_input_devices()
    except Exception as e:
        report.fail("microphones", f"cannot list them ({e}). pip install -r requirements.txt")
        return
    if not devices:
        report.fail("microphones", "none found. Plug one in and allow microphone access in Windows.")
        return
    # Windows lists one microphone once per driver type; show each name once.
    first: dict[str, int] = {}
    for index, name, _ in devices:
        first.setdefault(name, index)
    report.ok("microphones", "; ".join(f"[{index}] {name}" for name, index in first.items()))
    if args.listen:
        _listen(report, args.device, args.listen)


def run(args: argparse.Namespace, url: str) -> int:
    report = Report()
    server_up = _check_server(report, url)
    _check_files(report, args, server_up)
    _check_extras(report, args)
    _check_microphone(report, args)
    return 1 if report.failed else 0
