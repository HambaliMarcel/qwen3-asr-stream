"""python -m qwen3_asr_stream <serve|mic|file|publish|doctor|devices|languages>"""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
