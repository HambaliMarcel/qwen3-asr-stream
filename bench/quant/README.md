# Compare two versions of the model

Runs the same clips through `Qwen3-ASR-1.7B-Q8_0.gguf` and `Qwen3-ASR-1.7B-bf16.gguf`, one after the other, on its own llama-server at port 19999. A server on the usual port is left alone.

```powershell
python bench\quant\run_quant_bench.py
```

`config.json` holds the paths of llama.cpp and the models. The clips are downloaded on the first run. The results are written to `bench\quant\results\compare.md` and `compare.json`.
