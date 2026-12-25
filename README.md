# Qwen3 ASR Stream

Live speech to text on your own PC. Speak, and the words appear while you talk, in 30 languages that you can mix freely. It runs [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) in llama.cpp. No cloud and no account.

- **Live, then corrected.** Words show up while you speak. After a pause, the whole sentence is decoded once more and replaces the draft.
- **Mixed languages.** Switch between Indonesian and English in the middle of a sentence, or force one language.
- **Files.** Transcribe any audio or video that ffmpeg can read.
- **Transcripts and subtitles.** Save as text, SRT, VTT or JSON lines with times.
- **Your names and terms.** Give it a list, and it spells them your way more often.
- **Sounds.** Music, singing or a cough can be shown next to the text.
- **For other programs.** `publish` sends the live text to a local port. [Qwen Brain](https://github.com/HambaliMarcel/qwen-brain) is built on it.

## Quick start

You need Windows 10 or 11, Python 3.12, [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) and a GPU with about 3 GB of free memory.

```powershell
git clone https://github.com/HambaliMarcel/qwen3-asr-stream
cd qwen3-asr-stream
python -m pip install -r requirements.txt
```

Download `Qwen3-ASR-1.7B-Q8_0.gguf` and `mmproj-Qwen3-ASR-1.7B-Q8_0.gguf` from [ggml-org](https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF) into one folder. Then tell the program where that folder and llama.cpp are:

```powershell
setx QWEN_ASR_MODELS_DIR "D:\models"
setx LLAMA_SERVER "D:\llama.cpp\llama-server.exe"
```

Open a new terminal, and talk:

```powershell
python -m qwen3_asr_stream mic --start-server
```

`python -m qwen3_asr_stream doctor --listen` checks the setup, the microphone included, and says how to fix what is missing.

## Commands

| Command | What it does |
| --- | --- |
| `mic` | Transcribe the microphone |
| `file talk.mp4` | Transcribe recordings |
| `publish` | Transcribe the microphone and send the text to other programs |
| `serve` | Start the model server and keep it running |
| `doctor` | Check the setup |
| `devices`, `languages` | List the microphones and the languages |

```powershell
# Keep a transcript of a meeting
python -m qwen3_asr_stream mic --save notes\

# Subtitles for a video, without the live screen
python -m qwen3_asr_stream file talk.mp4 --quiet --save talk.srt

# One language, and the names that will come up
python -m qwen3_asr_stream mic --language Indonesian --terms names.txt
```

## Development

The tests need no GPU, model or microphone:

```powershell
python -m unittest discover -s tests
```

Work happens on `development`.

## Documentation

- [Overview](docs/overview.md): how live decoding works, what the files do, and where the limits are
- [Settings](docs/settings.md): profiles, options and environment variables
- [Live text](docs/live-text.md): the events that `publish` sends
- [Roadmap](docs/roadmap.md)
- [Changelog](CHANGELOG.md)
