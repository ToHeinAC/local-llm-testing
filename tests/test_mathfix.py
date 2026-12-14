from llm_bench.mathfix import display_math


def test_inline_parens_become_dollars():
    assert display_math(r"Energy \(E = mc^2\) holds.") == "Energy $E = mc^2$ holds."


def test_brackets_become_display_math_across_lines():
    src = "Lagrangian:\n\\[\nL = T - V\n\\]\ndone"
    assert display_math(src) == "Lagrangian:\n$$\nL = T - V\n$$\ndone"


def test_dollar_math_is_left_alone():
    src = r"Inline $\omega^2 R$ and $$x = 1$$"
    assert display_math(src) == src


def test_fenced_code_is_not_converted():
    src = "```latex\n\\(a\\) \\[b\\]\n```\noutside \\(c\\)"
    assert display_math(src) == "```latex\n\\(a\\) \\[b\\]\n```\noutside $c$"


def test_unclosed_delimiter_while_streaming_is_kept():
    assert display_math(r"so \[ x = ") == r"so \[ x = "
