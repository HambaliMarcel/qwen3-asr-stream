"""Names and terms that Qwen3-ASR should expect, sent as its biasing context."""

from __future__ import annotations

import re
import sys
from pathlib import Path

from .client import LlamaAsrClient, LlamaServerError

# Server context kept free for the audio of a full window, the text carried
# over and the answer. The rest is left for the names.
RESERVED_TOKENS = 1024
_COMMENT = re.compile(r"(^|\s)#.*")


def load_terms(path: str) -> list[str]:
    """One name or term per line; `#` at the start or after a space is a comment."""
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeDecodeError) as e:
        raise ValueError(f"Cannot read the terms file {path}: {e}") from e
    terms = (_COMMENT.sub("", line).strip() for line in lines)
    return list(dict.fromkeys(t for t in terms if t))


def _tokens(client: LlamaAsrClient, text: str) -> int:
    try:
        return len(client.tokenize(text))
    except LlamaServerError:
        return len(text.encode("utf-8")) // 3 + 1


def build_context(client: LlamaAsrClient, context: str, terms: list[str], ctx: int) -> str:
    """The system prompt: the --context text, then as many terms as fit."""

    def compose(count: int) -> str:
        return "\n".join(part for part in (context, ", ".join(terms[:count])) if part)

    if not terms:
        return context
    budget = ctx - RESERVED_TOKENS
    low, high = 0, len(terms)
    while low < high:
        middle = (low + high + 1) // 2
        if _tokens(client, compose(middle)) <= budget:
            low = middle
        else:
            high = middle - 1
    if low < len(terms):
        print(
            f"Names and terms: using the first {low} of {len(terms)}, the rest do not fit the "
            f"server context of {ctx}. Shorten the list, or restart the server with a larger --ctx "
            "and pass the same --ctx here.",
            file=sys.stderr,
        )
    return compose(low)
