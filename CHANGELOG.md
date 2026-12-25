# Changelog

## 1.1.0, 25 December 2026

### Added

- `--save` writes text, subtitles or JSON lines with times.
- `file` reads any audio or video through ffmpeg, takes several recordings, and has a `--quiet` mode without the live screen.
- `--terms` for names and terms.
- `doctor` checks the setup and the microphone.
- `publish` is a command. New listeners first get the last sentence and the open line.
- The `Q8_0` model is found without further settings, and llama-server is found on PATH.
- Package metadata, so the program can be installed with pip.

### Changed

- Python 3.12 is the oldest version. The minimum versions of numpy, scipy, sounddevice and PyTorch are current.
- Sound tags no longer need torchlibrosa and run beside the recognition.
- `publish` listens on this PC only, unless `--allow-lan` is given.
- Options go before or after the command.

### Removed

- Options that had no effect or were a second name for another: `--no-sound-gate`, `--sound-gate-conf`, `--pann-block-score`, `--relid-after`, `--serve`, `--serve-with`.
- Internal thresholds: `--lid-wait`, `--lid-confirm`, `--pann-companion-score`, `--pann-speech-score`.
- `--sound-model` is `auto` or `off`.

### Fixed

- A slow listener could stop the recognition.
- Clicks between blocks of sound when the microphone did not run at 16 kHz.
- Words such as "language English" disappeared from sentences.
- An error in the sound tags or in the second pass ended the session.
- `--start-server` was rejected after the command.
- Model paths relative to the current folder did not work.
