# Overview

Last updated: 25 December 2026

## What this is

Qwen3-ASR is an open speech recognition model. Its official live mode is written for vLLM. llama.cpp runs the same model on ordinary graphics cards, but it takes one finished piece of sound at a time. This project adds the live mode as a client of llama.cpp, with a terminal screen, transcripts and a way for other programs to follow along.

## How it works

1. **Listen.** Sound from the microphone is converted to 16 kHz mono. A detector tells speech from silence by its level and follows the noise in the room.
2. **Live steps.** Every 0.3 to 2 seconds the sound of the current window goes to the model, together with the text so far without its last five tokens. The model continues from there. That makes a step short, and it can still correct the last words.
3. **Windows.** In long speech the window is closed at a breath after 6 seconds, or at the next short dip after 11. Without either, it is closed after 24 seconds. No sound is sent twice, so no word appears twice.
4. **Sealing.** After 1.5 seconds of silence the sentence is finished. It is decoded once more as a whole in the background, and the better text replaces the draft.
5. **Loops.** On singing or noise the model can repeat a few words without end. The program notices this in the middle of an answer, stops the request and makes repeats less likely for the next 8 seconds.
6. **Speed.** The default profile measures how long the GPU needs. It then adapts the steps, the pause and the extra work.

The screen shows two boxes. **LIVE** is the current window: white words are settled, yellow ones can still change. **LAST** is the finished text.

### Files

`file` plays a recording through the same live engine. With `--quiet` it is cut at pauses, and each piece is decoded once, which is faster.

### Sound tags

If PyTorch is installed, a small second model (PANNs CNN6) listens for music, singing and other sounds. It runs on the CPU, next to the recognition. Its 24 MB file is downloaded from Zenodo the first time and checked against a fixed SHA-256 value.

## Files in this repo

| Path | Content |
| --- | --- |
| `qwen3_asr_stream/stream.py` | The live engine |
| `sealing.py`, `sound_tags.py`, `language_lock.py`, `state.py` | Its parts: finished sentences, sounds, languages, settings |
| `client.py`, `server.py` | Talking to llama.cpp and starting it |
| `audio.py`, `vad.py` | Microphone, files, speech detection |
| `parse.py` | Reading what the model writes, finding loops |
| `adaptive.py` | Adapting to the speed of the GPU |
| `offline.py`, `transcript.py`, `terms.py` | Quiet mode, saved transcripts, names and terms |
| `integrator.py` | The live text for other programs |
| `ui.py`, `cli.py`, `doctor.py` | Screen, commands, checks |
| `panns/` | The sound tagging network, taken from [audioset_tagging_cnn](https://github.com/qiuqiangkong/audioset_tagging_cnn) under its MIT licence |
| `bench/quant/` | Compares two versions of the model on the same clips |

All of them except `bench/` are in `qwen3_asr_stream/`.

## Privacy and safety

- Sound and text stay on this PC. The only download is the sound tag model, and only when PyTorch is installed.
- Sound is never saved. Text is saved only with `--save`.
- The model server listens on 127.0.0.1.
- `publish` gives the live text to every program on this PC that asks for it. Another address needs `--allow-lan`, because there is no password.
- A transcript is not overwritten without `--overwrite`.

## Limits

- Used and tested on Windows. Other systems may work, but nobody has tried.
- It does not tell speakers apart.
- Times belong to a sentence or window, not to single words.
- Loud music and singing cause more mistakes than plain speech.
