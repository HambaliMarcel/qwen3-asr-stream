$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

# Flags, model paths and QWEN_ASR_* variables are handled by the package.
# Extra arguments go before `serve`, for example: --port 9998
python -m qwen3_asr_stream @args serve --same-console
