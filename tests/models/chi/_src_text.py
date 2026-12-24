# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source-text checks that do not depend on layout: comments dropped, whitespace removed."""

from __future__ import annotations

import io
import re
import tokenize

_DROP = (
    tokenize.COMMENT,
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.ENCODING,
    tokenize.ENDMARKER,
)


def code_only(text: str) -> str:
    """``text`` (a whole module or a fragment of statements) as its tokens joined without whitespace, comments dropped, round
    brackets dropped and a trailing comma before a closing bracket dropped (the formatter's wrapping and magic comma)."""
    try:
        toks = [
            t.string
            for t in tokenize.generate_tokens(io.StringIO(text).readline)
            if t.type not in _DROP
        ]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        # a fragment that does not tokenise on its own (an unclosed bracket): whitespace only
        flat = re.sub(r"\s+", "", re.sub(r"#[^\n]*", "", text))
        return re.sub(r",(?=[)\]}])", "", flat).replace("(", "").replace(")", "")
    # the formatter's wrapping parentheses (``X = (\n    a if b else c\n)``) and magic trailing comma are layout too: round brackets
    # are dropped and a comma before a closing bracket goes (a fragment's grouping is still told apart by its other tokens)
    joined = re.sub(r",(?=[)\]}])", "", "".join(toks))
    return joined.replace("(", "").replace(")", "")


def contains(text: str, fragment: str) -> bool:
    return code_only(fragment) in code_only(text)


def count(text: str, fragment: str) -> int:
    return code_only(text).count(code_only(fragment))
