from __future__ import annotations

import re

# Streamlit's markdown (KaTeX via remark-math) only renders $...$ and $$...$$;
# \( \) and \[ \] show up as literal text, so rewrite them for display only.
_FENCE = re.compile(r"(```.*?(?:```|\Z))", re.DOTALL)
_BLOCK = re.compile(r"\\\[(.+?)\\\]", re.DOTALL)
_INLINE = re.compile(r"\\\((.+?)\\\)", re.DOTALL)


def _convert(text: str) -> str:
    text = _BLOCK.sub(lambda m: f"$${m.group(1)}$$", text)
    return _INLINE.sub(lambda m: f"${m.group(1)}$", text)


def display_math(text: str) -> str:
    """Rewrite \\(..\\) / \\[..\\] to $..$ / $$..$$ outside fenced code blocks."""
    parts = _FENCE.split(text)
    return "".join(p if i % 2 else _convert(p) for i, p in enumerate(parts))
