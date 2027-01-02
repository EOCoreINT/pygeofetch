"""Make plain-text docstrings render well in the API reference.

Many docstrings in pygeofetch are laid out for reading in a terminal: an
indented formula straight after a colon, single backticks around code, ``|x|``
in an equation. reStructuredText reads those differently. ``tidy`` adjusts the
layout before Sphinx parses it. It changes no wording and no source file.
"""
from __future__ import annotations

import re

SECTIONS = {
    "args", "arguments", "attributes", "attention", "caution", "danger", "error", "example", "examples",
    "hint", "important", "keyword args", "keyword arguments", "methods", "note", "notes", "other parameters",
    "parameters", "raises", "receive", "receives", "references", "return", "returns", "see also", "tip", "todo",
    "warning", "warnings", "warn", "warns", "yield", "yields",
}
_LIST = re.compile(r"([-*+•]|\(?\d+[.)]|\(?[a-z][.)])\s")
_CODE = re.compile(r"[$#@]|(from|import|pygeofetch|pip|client|with|for|def)\b|\w[\w.\[\], ]*\s*=|[\w.]+\(")
_SPAN = re.compile(r"(``.*?``|:[\w:]+:`[^`]*`|`[^`]+`_{0,2})")
_BORDER = re.compile(r"=+( +=+)+")
_ARG = re.compile(r"\*{0,2}[\w.]+(, \*{0,2}[\w.]+)*(\s*\([^)]*\))?:")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _inline(line: str) -> str:
    """Escape characters that start rST markup, and show `code` as code."""
    if line.lstrip().startswith(("|", "+-", "..", ">>>")):
        return line
    parts = _SPAN.split(line)
    for i, part in enumerate(parts):
        if i % 2 == 0:
            part = part.replace("|", r"\|")
            parts[i] = re.sub(r"(?<=\w)_(?=[^\w]|$)", r"\\_", part)
        elif part[0] == "`" and part[1] != "`" and part[-1] == "`" and "<" not in part:
            parts[i] = f"`{part}`"
    return "".join(parts)


def tidy(lines: list[str]) -> list[str]:
    """Return the docstring lines with layout that rST understands."""
    out: list[str] = []
    literal: int | None = None  # indent of the line that opened a literal block
    section: int | None = None  # indent of the current Google section header
    table = False
    for i, line in enumerate(lines):
        if not line.strip():
            out.append(line)
            continue
        if _BORDER.fullmatch(line.strip()):  # a table: copy it unchanged
            table = not (table and not (lines[i + 1 : i + 2] or [""])[0].strip())
            out.append(line)
            continue
        if table:
            out.append(line)
            continue
        if line.strip() == "\b":  # click's "do not rewrap" mark
            after = (lines[i + 1 : i + 2] or [""])[0]
            if after.strip() and _indent(after) > _indent(line):
                out += ["::", ""]
                literal = _indent(line)
            continue
        if re.fullmatch(r"([=-])\1{3,}", line.strip()) and out and out[-1].strip():
            out.append(line + line.strip()[0] * max(0, len(out[-1]) - len(line)))
            continue
        ind, text = _indent(line), line.strip()
        if literal is not None:
            if ind > literal:
                out.append(line)
                continue
            literal = None
            if out and out[-1].strip():
                out.append("")
        if section is not None and ind <= section:
            section = None

        rest = lines[i + 1 :]
        nxt = next((x for x in rest if x.strip()), "")
        touching = bool(rest and rest[0].strip())
        marker = _LIST.match(text)
        body = ind + (marker.end() if marker else 0)  # where a list item's own text starts
        deeper = bool(nxt) and _indent(nxt) > body
        is_list = bool(_LIST.match(nxt.strip()))
        name = text[:-1].strip().lower()

        if text.endswith("::"):
            out.append(line)
            if deeper and not text.startswith(".."):
                literal = ind
                if touching:
                    out.append("")
            continue
        if text.endswith(":"):
            if name in SECTIONS:
                if name.startswith("example") and deeper and _CODE.match(nxt.strip()):
                    out += [line + ":"] + ([""] if touching else [])
                    literal = ind
                else:
                    section = ind
                    out.append(line)
                continue
            if section is not None and _ARG.fullmatch(text):
                out.append(line)
                continue
            if nxt and is_list and touching:
                out += [_inline(line), ""]
                continue
            if deeper and not is_list and not nxt.strip().startswith(">>>"):
                out += [_inline(line) + ":"] + ([""] if touching else [])
                literal = ind
                continue
        out.append(_inline(line))
    return out


def process(app, what, name, obj, options, lines):  # noqa: ARG001
    """Sphinx ``autodoc-process-docstring`` hook; runs before napoleon."""
    lines[:] = tidy(lines)
