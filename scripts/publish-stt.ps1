$ErrorActionPreference = "Stop"
chcp 65001 > $null
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
Set-Location (Split-Path $PSScriptRoot -Parent)
python -m qwen3_asr_stream.integrator @args
