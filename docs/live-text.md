# Live text for other programs

Last updated: 25 December 2026

```powershell
python -m qwen3_asr_stream publish
```

`publish` works like `mic` and also sends the text to every program that connects to port 18765 on 127.0.0.1. It takes the options of `mic`, plus:

| Option | Meaning |
| --- | --- |
| `--bus-port PORT` | Another port |
| `--bus-host HOST` | Another address. One outside this PC also needs `--allow-lan`: there is no password |
| `--no-ui` | No screen |

## Reading it

Connect with plain TCP and read lines. Each line is one JSON object in UTF-8. Nothing has to be sent.

```python
import json, socket

with socket.create_connection(("127.0.0.1", 18765)) as conn:
    for line in conn.makefile(encoding="utf-8"):
        event = json.loads(line)
        if event["type"] == "commit":
            print(event["text"])
```

Up to 8 programs can listen. One that falls 256 lines behind is disconnected and can connect again.

## Events

Every event has `v` (the version, 1), `type` and `ts` (Unix time).

| `type` | Sent | Content |
| --- | --- | --- |
| `state` | once, to a new listener, if something was said before | `last`: the last finished sentence. `open`: the line that is open right now. Either can be `null` |
| `live` | all the time, about 25 times a second | `text` can still change, and is empty in silence |
| `commit` | when a sentence is finished, and again when the second pass corrects it | `text` is the whole utterance so far, not only the new part |
| `sound` | when a new sound is recognised | `text` is the tag, for example `[cough]` |

Fields of `live`, `commit` and `sound`:

| Field | Meaning |
| --- | --- |
| `text`, `display` | The words, and the words with their sound tag |
| `utterance_id` | The same number for all events of one stretch of speech |
| `language` | One language, or several for mixed speech |
| `speaking`, `decoding` | Whether somebody speaks, and whether the model is working |
| `gap_sec`, `silence_sec` | How long the current pause is. The second one ignores short dips. Not in `commit` |
| `event`, `event_score`, `event_top` | The recognised sound, how certain it is, and the runners-up |
| `companion` | `true` for sounds that go together with words, such as music |
