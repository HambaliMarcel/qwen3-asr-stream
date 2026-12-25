# Settings

Last updated: 25 December 2026

`python -m qwen3_asr_stream mic --help` lists every option. These are the ones worth knowing.

## Options of `mic`, `publish` and `file`

| Option | Meaning |
| --- | --- |
| `--start-server` | Start the model server when it is not running |
| `--language NAME` | Force one language. The default, `mix`, detects it again and again |
| `--context TEXT` | What the talk is about |
| `--terms FILE` | Names and terms, one per line. `#` starts a comment |
| `--save PATH` | Write a transcript. The ending decides the format: `.txt`, `.srt`, `.vtt` or `.jsonl`. For a folder, the file is named after the date and time. Can be given several times |
| `--overwrite`, `--append` | Replace an existing transcript, or continue a `.txt` or `.jsonl` |
| `--silence-commit SECONDS` | How long a pause has to be to finish a sentence |
| `--device NUMBER` | The microphone, as listed by `devices` |
| `--sound-model off` | No sound tags |
| `--profile NAME` | See below |

`file` has two more: `--quiet` prints only the transcript, and `--realtime` plays the recording at its own speed.

## Transcripts

- `.txt` has one paragraph per stretch of speech.
- `.srt` and `.vtt` have at most two lines of 42 characters, shown for 1 to 7 seconds.
- `.jsonl` has one object per sentence with `start` and `end` in seconds, `language`, `sound` and `text`. With several recordings, `file` is added.

Each sentence is written as soon as it is finished, so a transcript survives a crash.

## Profiles

| Profile | Live step | Pause | Second pass | Adapts |
| --- | --- | --- | --- | --- |
| `auto` | 0.6 s, then 0.32 to 2 s | 1.5 s, then 0.45 to 2.2 s | yes | yes |
| `ultralow` | 0.32 s | 0.45 s | no | no |
| `balanced` | 1 s | 1.5 s | yes | no |
| `official` | 2 s, as in Qwen's own code | 1.5 s | yes | no |
| `paper` | 2 s, with the last four steps open, as in the paper | 1.5 s | yes | no |

`auto` keeps a value that you set yourself, for example with `--hop 0.5`.

## Environment

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLAMA_SERVER` | `llama-server` on PATH, then `C:\AI\llama.cpp\llama-server.exe` | The program |
| `QWEN_ASR_MODELS_DIR` | `C:\AI\models` | Folder of the models |
| `QWEN_ASR_MODEL` | the first 1.7B file found there: Q4_K_M, Q8_0, Q4_0 | The model |
| `QWEN_ASR_MMPROJ` | `mmproj-Qwen3-ASR-1.7B-Q8_0.gguf` in that folder | The projector |
| `QWEN_ASR_HOST`, `QWEN_ASR_PORT` | `127.0.0.1`, `9999` | The model server |
| `QWEN_ASR_TERMS` | empty | A file for `--terms` |
| `QWEN_ASR_CACHE` | `~\.cache\qwen3_asr_stream` | Where the sound tag model is kept |

## Which version of the model

`Q4_K_M` needs the least memory. `Q8_0` is the version that is easiest to find. Avoid `Q4_0`: it gets stuck in repeats more often on singing.

## Optional packages

| Package | Gives |
| --- | --- |
| `scipy` | Cleaner conversion of microphones that do not run at 16 kHz. Part of `requirements.txt` |
| `torch` | Sound tags. `python -m pip install -r requirements-pann.txt` |
| [ffmpeg](https://ffmpeg.org) on PATH | Everything other than plain WAV files |
