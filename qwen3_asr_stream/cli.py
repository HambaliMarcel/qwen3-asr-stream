"""Command line."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from . import doctor
from .audio import SAMPLE_RATE, MicStream, list_input_devices, load_audio
from .client import LlamaAsrClient, LlamaServerError
from .integrator import DEFAULT_BUS_PORT, JsonlHub, SttPublisher, is_loopback
from .offline import transcribe_file
from .parse import SUPPORTED_LANGUAGES, canonicalize_language
from .server import DEFAULT_PORT, build_server_cmd, ensure_server, start_server
from .stream import StreamingAsr, StreamConfig, profile_config
from .terms import build_context, load_terms
from .transcript import SUBTITLES, Saves, TranscriptWriter, plan_saves
from .ui import LiveTranscript

# StreamConfig field set by each flag. A value given by hand is also kept
# away from the auto-tuner.
_OVERRIDES = {
    "hop": "hop_sec",
    "unfixed_chunks": "unfixed_chunk_num",
    "unfixed_tokens": "unfixed_token_num",
    "max_audio": "max_audio_sec",
    "min_audio": "min_audio_sec",
    "max_tokens": "max_tokens",
    "silence_commit": "silence_commit_sec",
    "silence_hangover": "silence_hangover_sec",
    "sound_model": "sound_model",
    "pann_interval": "pann_interval_sec",
    "pann_min_score": "pann_min_score",
}
# The live replay of a file is fed in blocks the size the microphone gives.
BLOCK = SAMPLE_RATE // 50


def _url(host: str, port: int) -> str:
    if host.startswith("http://") or host.startswith("https://"):
        return host
    return f"http://{host}:{port}"


def _apply_cli_overrides(cfg: StreamConfig, args: argparse.Namespace) -> StreamConfig:
    for flag, name in _OVERRIDES.items():
        value = getattr(args, flag)
        if value is not None:
            setattr(cfg, name, value)
            cfg.manual_fields.add(name)
    cfg.language = canonicalize_language(args.language)
    if args.language.strip().lower() in {"mix", "mixed", "campuran", "multi", "auto", "detect"}:
        # Multilingual: never force a language tag. The lock is opt-in.
        cfg.lid_lock = False
    if args.lid_lock_on:
        cfg.lid_lock = True
        cfg.lid_chunk_sec = max(cfg.lid_chunk_sec, 2.0)
        cfg.lid_confirm_chunks = max(cfg.lid_confirm_chunks, 2)
    if args.no_lid_lock:
        cfg.lid_lock = False
    if args.keep_lock:
        cfg.unlock_on_utterance = False
    if args.no_vad:
        cfg.vad = False
    if args.no_refine:
        cfg.refine_on_commit = False
        cfg.manual_fields.add("refine_on_commit")
    if args.no_auto_tune:
        cfg.auto_tune = False
    if args.no_token_stream:
        cfg.stream_tokens = False
    return cfg


def _connect(args: argparse.Namespace) -> LlamaAsrClient:
    url = _url(args.host, args.port)
    if args.start_server:
        ensure_server(
            url,
            start=True,
            port=urlparse(url).port or args.port,
            llama_server=args.llama_server,
            model=args.model,
            mmproj=args.mmproj,
            ngl=args.ngl,
            ctx=args.ctx,
        )
        return LlamaAsrClient(url)
    client = LlamaAsrClient(url)
    if not client.health():
        raise LlamaServerError(
            f"No llama-server at {url}. Run `python -m qwen3_asr_stream serve` "
            "in another terminal, or add --start-server."
        )
    return client


def _prepare(args: argparse.Namespace) -> tuple[StreamConfig, LlamaAsrClient, list[Path]]:
    """Everything that can be wrong is checked before the first word is heard."""
    cfg = _apply_cli_overrides(profile_config(args.profile), args)
    paths = plan_saves(args.save, args.overwrite, args.append)
    terms = load_terms(args.terms) if args.terms else []
    client = _connect(args)
    cfg.context = build_context(client, args.context, terms, args.ctx)
    return cfg, client, paths


def _describe(args: argparse.Namespace, cfg: StreamConfig) -> str:
    mode = "auto-tune" if cfg.auto_tune else "fixed"
    language = cfg.language or ("LOCK · one language per sentence" if cfg.lid_lock else "MIX · multilingual")
    return f"{args.profile} · {mode}   hop {cfg.hop_sec:.2f}s   {language}"


def _finish(engine: StreamingAsr) -> None:
    try:
        engine.finish()
    except KeyboardInterrupt:
        engine.finish(timeout=0)


def _listen(args, cfg, client, paths, on_update, ui) -> int:
    """Feed the microphone to the engine until Ctrl+C."""
    sealed = ""
    try:
        try:
            mic = MicStream(device=args.device, block_ms=20)
            mic.start()
        except Exception as e:
            raise ValueError(
                f"Cannot open the microphone: {e}. Run `python -m qwen3_asr_stream doctor`."
            ) from e
        try:
            with Saves(paths, args.overwrite, args.append) as saves:
                engine = StreamingAsr(client, cfg, on_update=on_update, on_sentence=saves.write)
                try:
                    while True:
                        pcm = mic.read(timeout=0.15)
                        engine.skip(mic.take_lost())
                        if pcm.size:
                            engine.push(pcm)
                except KeyboardInterrupt:
                    sealed = engine.commit(wait=True) or engine.state.text or engine.state.unfixed
                finally:
                    _finish(engine)
        finally:
            mic.stop()
    finally:
        if ui is not None:
            ui.close(sealed)
    return 0


def cmd_mic(args: argparse.Namespace) -> int:
    cfg, client, paths = _prepare(args)
    ui = LiveTranscript()
    ui.banner("Qwen3-ASR  ·  live multilingual stream", f"{_url(args.host, args.port)}   {_describe(args, cfg)}")
    return _listen(args, cfg, client, paths, ui.render, ui)


def cmd_publish(args: argparse.Namespace) -> int:
    if not args.allow_lan and not is_loopback(args.bus_host):
        raise ValueError(
            f"--bus-host {args.bus_host} is not loopback and the bus has no auth. "
            "Add --allow-lan to expose it."
        )
    cfg, client, paths = _prepare(args)
    ui = None if args.no_ui else LiveTranscript()
    hub = JsonlHub(args.bus_host, args.bus_port)
    publisher = SttPublisher(hub, ui)
    hub.greeting = publisher.state_event
    hub.start()
    try:
        banner = f"{_url(args.host, args.port)}   bus {args.bus_host}:{args.bus_port}   {_describe(args, cfg)}"
        if ui is None:
            print(banner, flush=True)
        else:
            ui.banner("Qwen3-ASR  ·  live bus to brain", banner)
        return _listen(args, cfg, client, paths, publisher.on_update, ui)
    finally:
        hub.close()


def _replay(args, cfg, client, path: Path, pcm, on_sentence) -> bool:
    """Show a file as a live stream. False when stopped with Ctrl+C."""
    ui = LiveTranscript()
    engine = StreamingAsr(client, cfg, on_update=ui.render, on_sentence=on_sentence)
    ui.banner(
        "Qwen3-ASR  ·  file stream",
        f"{path.name}  {pcm.size / SAMPLE_RATE:.1f}s  {_describe(args, cfg)}",
    )
    started = time.perf_counter()
    sealed = ""
    completed = True
    try:
        for pos in range(0, pcm.size, BLOCK):
            if args.realtime:
                delay = started + (pos + BLOCK) / SAMPLE_RATE - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            engine.push(pcm[pos : pos + BLOCK])
        sealed = engine.commit(wait=True)
    except KeyboardInterrupt:
        completed = False
        sealed = engine.commit(wait=True)
    finally:
        _finish(engine)
        ui.close(sealed)
    return completed


def _transcribe(client, cfg, path: Path, pcm, on_sentence, tagger) -> None:
    """Quiet mode: progress on stderr, sentences to `on_sentence`."""
    total = pcm.size / SAMPLE_RATE
    print(f"{path.name}: {total:.1f} s", file=sys.stderr, flush=True)
    for sentence in transcribe_file(client, pcm, cfg, tagger):
        on_sentence(sentence)
        print(f"{path.name}: {sentence.end:.1f} of {total:.1f} s", file=sys.stderr, flush=True)


def cmd_file(args: argparse.Namespace) -> int:
    if args.quiet and args.realtime:
        raise ValueError("--realtime shows the live screen, so it cannot be used with --quiet.")
    several = len(args.files) > 1
    if several and any(Path(name).suffix.lower() in SUBTITLES for name in args.save):
        raise ValueError("Subtitle times belong to one recording: give one file with .srt or .vtt.")
    cfg, client, paths = _prepare(args)
    # A live replay keeps quiet speech unless sentence times are wanted.
    cfg.vad = not args.no_vad and (args.quiet or args.vad or bool(paths))

    tagger = None
    stdout = None
    if args.quiet:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        stdout = TranscriptWriter(sys.stdout, ".txt")
        if cfg.sound_model != "off" and any(p.suffix.lower() == ".jsonl" for p in paths):
            from .pann_cnn6 import get_tagger

            tagger = get_tagger(min_score=cfg.pann_min_score)

    status = 0
    saves = None
    try:
        for name in args.files:
            path = Path(name)
            try:
                if not path.is_file():
                    raise ValueError(f"File not found: {path}")
                pcm = load_audio(str(path))
            except (ValueError, OSError) as e:
                print(f"error: {e}", file=sys.stderr)
                status = 2
                continue
            if saves is None:
                saves = Saves(paths, args.overwrite, args.append, name_files=several)

            def on_sentence(sentence, source=path.name):
                saves.write(sentence, source)
                if stdout is not None:
                    stdout.write(sentence, source)

            if args.quiet:
                _transcribe(client, cfg, path, pcm, on_sentence, tagger)
            elif not _replay(args, cfg, client, path, pcm, on_sentence):
                break
    finally:
        if stdout is not None:
            stdout.close()
        if saves is not None:
            saves.close()
    return status


def cmd_devices(_: argparse.Namespace) -> int:
    print("Input devices:")
    for idx, name, sr in list_input_devices():
        print(f"  [{idx:3d}] {name}  ({sr} Hz)")
    return 0


def cmd_languages(_: argparse.Namespace) -> int:
    print("Default is multilingual auto-detect (no language is forced).")
    print("Force one language with --language Indonesian (or English, Chinese, ...).")
    print("Official one-language-per-sentence lock: --lid-lock")
    print("Supported:")
    for name in SUPPORTED_LANGUAGES:
        print(f"  {name}")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    return doctor.run(args, _url(args.host, args.port))


def cmd_serve(args: argparse.Namespace) -> int:
    launch = dict(
        port=args.port,
        llama_server=args.llama_server,
        model=args.model,
        mmproj=args.mmproj,
        ngl=args.ngl,
        ctx=args.ctx,
    )
    print("Starting llama-server:")
    print(" ", " ".join(build_server_cmd(**launch)))
    proc = start_server(**launch, new_console=not args.same_console)
    if args.same_console:
        try:
            return int(proc.wait() or 0)
        except KeyboardInterrupt:
            proc.terminate()
            return 0
    url = _url(args.host, args.port)
    LlamaAsrClient(url).wait_until_ready(timeout=240.0)
    print(f"Ready at {url}  (PID {proc.pid})")
    print("Leave this process running, or close the server console to stop.")
    try:
        while proc.poll() is None:
            time.sleep(0.5)
    except KeyboardInterrupt:
        proc.terminate()
    return 0


def _server_flags(parser: argparse.ArgumentParser, top: bool = False) -> None:
    """Accepted before and after the command; the one after it wins."""
    group = parser.add_argument_group("server")

    def add(flag: str, default, **options) -> None:
        group.add_argument(flag, default=default if top else argparse.SUPPRESS, **options)

    add("--host", os.environ.get("QWEN_ASR_HOST", "127.0.0.1"), help="server address (QWEN_ASR_HOST)")
    add("--port", int(os.environ.get("QWEN_ASR_PORT", DEFAULT_PORT)), type=int, help="server port (QWEN_ASR_PORT)")
    add("--start-server", False, action="store_true", help="start llama-server if it is not running")
    add("--llama-server", os.environ.get("LLAMA_SERVER"), help="llama-server program (LLAMA_SERVER)")
    add("--model", os.environ.get("QWEN_ASR_MODEL"), help="model file (QWEN_ASR_MODEL)")
    add("--mmproj", os.environ.get("QWEN_ASR_MMPROJ"), help="projector file (QWEN_ASR_MMPROJ)")
    add("--ngl", 99, type=int, help="layers on the GPU")
    add("--ctx", 1536, type=int, help="server context size")


def _terms_flag(group) -> None:
    group.add_argument(
        "--terms",
        metavar="FILE",
        default=os.environ.get("QWEN_ASR_TERMS"),
        help="names and terms to expect, one per line, # for comments (QWEN_ASR_TERMS)",
    )


def _stream_flags(parser: argparse.ArgumentParser) -> argparse._ArgumentGroup:
    """Flags of mic, publish and file. Returns the audio group."""
    audio = parser.add_argument_group("audio")
    audio.add_argument("--no-vad", action="store_true", help="no pause detection")
    audio.add_argument("--silence-commit", type=float, help="seconds of silence that seal a sentence (1.5)")
    audio.add_argument("--silence-hangover", type=float, help="ignore dips shorter than this (0.45)")
    audio.add_argument("--max-audio", type=float, help="cut a window after this many seconds (0 = 16)")

    language = parser.add_argument_group("language")
    language.add_argument("--language", default="mix", help="mix (default), or force one: Indonesian, English, ...")
    language.add_argument("--context", default="", help="what the talk is about, to bias the words")
    _terms_flag(language)
    language.add_argument("--lid-lock", dest="lid_lock_on", action="store_true", help="lock one language per sentence")
    language.add_argument("--no-lid-lock", action="store_true", help="never force a language tag")
    language.add_argument("--keep-lock", action="store_true", help="keep the lock for the next sentences")

    output = parser.add_argument_group("output")
    output.add_argument(
        "--save",
        action="append",
        default=[],
        metavar="PATH",
        help="save the transcript: .txt, .srt, .vtt, .jsonl or a folder; may be repeated",
    )
    output.add_argument("--overwrite", action="store_true", help="replace existing files")
    output.add_argument("--append", action="store_true", help="continue an existing .txt or .jsonl")

    sound = parser.add_argument_group("sound tags")
    sound.add_argument("--sound-model", choices=("auto", "off"), help="auto (default) tags music and noises")
    sound.add_argument("--pann-interval", type=float, help="seconds between tag scans (1.5)")
    sound.add_argument("--pann-min-score", type=float, help="lowest score for a noise tag (0.45)")

    advanced = parser.add_argument_group("advanced")
    advanced.add_argument(
        "--profile",
        choices=("auto", "ultralow", "balanced", "official", "paper"),
        default="auto",
        help="auto (default) adapts hop, pause, refine and tags while running",
    )
    advanced.add_argument("--hop", type=float, help="seconds of new audio per live decode")
    advanced.add_argument("--min-audio", type=float, help="seconds of speech before the first decode")
    advanced.add_argument("--max-tokens", type=int, help="token limit of a live decode")
    advanced.add_argument("--unfixed-chunks", type=int, help="first decodes without a prefix")
    advanced.add_argument("--unfixed-tokens", type=int, help="tokens the next decode may rewrite")
    advanced.add_argument("--no-refine", action="store_true", help="do not decode a sealed sentence again")
    advanced.add_argument("--no-auto-tune", action="store_true", help="keep the profile values")
    advanced.add_argument("--no-token-stream", action="store_true", help="show a decode only when it is done")
    return audio


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qwen3_asr_stream",
        description="Realtime streaming STT for Qwen3-ASR using llama.cpp.",
    )
    _server_flags(parser, top=True)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def command(name: str, func, text: str, server: bool = True) -> argparse.ArgumentParser:
        made = sub.add_parser(name, help=text, description=text)
        made.set_defaults(func=func)
        if server:
            _server_flags(made)
        return made

    serve = command("serve", cmd_serve, "Start llama-server with low-latency ASR flags")
    serve.add_argument("--same-console", action="store_true", help="do not open a second console window")

    def microphone(made: argparse.ArgumentParser) -> None:
        _stream_flags(made).add_argument("--device", type=int, help="input device number, see `devices`")

    microphone(command("mic", cmd_mic, "Stream from the microphone"))

    publish = command("publish", cmd_publish, "Stream from the microphone and publish on a local socket")
    microphone(publish)
    bus = publish.add_argument_group("bus")
    bus.add_argument("--bus-host", default="127.0.0.1")
    bus.add_argument("--bus-port", type=int, default=DEFAULT_BUS_PORT)
    bus.add_argument("--allow-lan", action="store_true", help="allow a non-loopback --bus-host (no auth)")
    bus.add_argument("--no-ui", action="store_true", help="publish only, no dashboard")

    file = command("file", cmd_file, "Transcribe audio or video files")
    audio = _stream_flags(file)
    audio.add_argument("--vad", action="store_true", help="seal at pauses in the live screen (--save does this)")
    audio.add_argument("--realtime", action="store_true", help="play at wall-clock speed")
    file.add_argument("--quiet", action="store_true", help="no live screen: transcript on stdout")
    file.add_argument("files", nargs="+", metavar="FILE", help="WAV, or anything ffmpeg reads")

    check = command("doctor", cmd_doctor, "Check what is needed and say what is wrong")
    check.add_argument("--listen", type=float, nargs="?", const=3.0, metavar="SECONDS", help="measure the input level")
    check.add_argument("--device", type=int, help="input device number for --listen")
    _terms_flag(check)

    command("devices", cmd_devices, "List microphone devices", server=False)
    command("languages", cmd_languages, "List the languages Qwen3-ASR can detect", server=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (LlamaServerError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
