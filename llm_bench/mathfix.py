from __future__ import annotations

import re

# Streamlit's markdown (KaTeX via remark-math) only renders $...$ and $$...$$;
# \( \) and \[ \] show up as literal text, so rewrite them for display only.
_FENCE = re.compile(r"(```.*?(?:```|\Z))", re.DOTALL)
_BLOCK = re.compile(r"\\\[(.+?)\\\]", re.DOTALL)
_INLINE = re.compile(r"\\\((.+?)\\\)", re.DOTALL)
_DISPLAY = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)


def _fence_display(text: str) -> str:
    """Put $$ of multi-line display math on their own lines.

    remark-math parses $$ like a code fence: text after the opening $$ is
    meta (dropped) and only a line that is just $$ closes the block, so
    `$$a\\n=b$$ text` would swallow the rest of the answer.
    """

    def repl(m: re.Match[str]) -> str:
        body = m.group(1)
        if "\n" not in body:
            return m.group(0)
        before = "" if m.start() == 0 or text[m.start() - 1] == "\n" else "\n"
        after = "" if text[m.end() : m.end() + 1] == "\n" else "\n"
        return f"{before}$$\n{body.strip()}\n$${after}"

    return _DISPLAY.sub(repl, text)


def _convert(text: str) -> str:
    text = _BLOCK.sub(lambda m: f"$${m.group(1)}$$", text)
    text = _INLINE.sub(lambda m: f"${m.group(1)}$", text)
    return _fence_display(text)


def display_math(text: str) -> str:
    """Rewrite \\(..\\) / \\[..\\] to $..$ / $$..$$ outside fenced code blocks."""
    parts = _FENCE.split(text)
    return "".join(p if i % 2 else _convert(p) for i, p in enumerate(parts))
