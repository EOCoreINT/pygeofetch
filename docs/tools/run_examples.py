"""Run the notebook-style examples of a page and write their real output under them.

    python docs/tools/run_examples.py docs/getting-started/quickstart.md

An example is a ``code-block`` with the class ``gf-in``. The examples of a page run in order, in one Python
session, in an empty temporary folder. Printed text, the value of the last line and any matplotlib figure replace
what the page had under that example. The page is only written when every example ran without an error.

Needs the network and the packages the examples import. It is run by hand, not when the documentation is built.
"""

from __future__ import annotations

import ast
import contextlib
import io
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path

INPUT = re.compile(
    r"```\{code-block\} python\n:class: gf-in\n\n(?P<code>.*?)\n```\n"
    r"(?P<old>(?:\n(?:```\{code-block\} text\n:class: gf-(?:print|out)\n.*?\n```"
    r"|```\{image\} [^\n]*\n:class: gf-shot\n.*?\n```)\n)*)",
    re.S,
)


def run(code: str, session: dict, screen: io.StringIO) -> tuple[str, str]:
    """Run one example; return what it printed and the value of its last line."""
    tree = ast.parse(code)
    last = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = ast.Expression(tree.body.pop().value)
    value, start = None, len(screen.getvalue())
    with contextlib.redirect_stdout(screen):
        exec(compile(tree, "<example>", "exec"), session)
        if last is not None:
            value = eval(compile(last, "<example>", "eval"), session)
    if code.rstrip().endswith(";"):  # as in a notebook: do not show the value
        value = None
    printed = screen.getvalue()[start:].replace(os.getcwd(), ".").strip("\n")
    return printed, "" if value is None else repr(value)


def figure(image: Path) -> bool:
    """Save the open matplotlib figure, if the example drew one."""
    plt = sys.modules.get("matplotlib.pyplot")
    if plt is None or not plt.get_fignums():
        return False
    image.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(image, dpi=90, bbox_inches="tight", pil_kwargs={"quality": 88})
    plt.close("all")
    return True


def update(page: Path) -> int:
    """Run every example of ``page`` and rewrite their outputs; return how many ran."""
    docs = Path(__file__).resolve().parents[1]
    session: dict = {"__name__": "__main__"}
    screen = (
        io.StringIO()
    )  # one for the page: log handlers keep the stream they were created with
    count = 0
    broken: list[str] = []

    def replace(match: re.Match) -> str:
        nonlocal count
        count += 1
        code = match["code"]
        try:
            printed, value = run(code, session, screen)
        except Exception as error:  # go on, to report every broken example in one run
            broken.append(f"example {count}: {type(error).__name__}: {error}")
            return match[0]
        if (
            "Traceback (most recent call last)" in printed
        ):  # pygeofetch logs some errors and goes on
            broken.append(f"example {count}: {printed.splitlines()[-1]}")
            return match[0]
        out = f"```{{code-block}} python\n:class: gf-in\n\n{code}\n```\n"
        for name, text in (("print", printed), ("out", value)):
            if text:
                out += f"\n```{{code-block}} text\n:class: gf-{name}\n\n{text}\n```\n"
        name = f"_static/img/examples/{page.stem}-{count}.webp"
        if figure(docs / name):
            alt = f"Figure drawn by example {count}"
            out += f"\n```{{image}} /{name}\n:class: gf-shot\n:alt: {alt}\n```\n"
        return out

    text = page.read_text(encoding="utf-8")
    home = os.getcwd()
    keep = os.environ.get("EXAMPLES_FOLDER")  # reuse downloaded files between runs
    with tempfile.TemporaryDirectory() as folder:
        if keep:
            folder = str(Path(keep) / page.stem)
            os.makedirs(folder, exist_ok=True)
        os.chdir(folder)
        try:
            text = INPUT.sub(replace, text)
        finally:
            os.chdir(home)
    if broken:
        raise SystemExit(f"{page.name} not changed\n" + "\n".join(broken))
    page.write_text(text, encoding="utf-8")
    for image in (docs / "_static/img/examples").glob(f"{page.stem}-*.webp"):
        if image.name not in text:
            image.unlink()
    return count


if __name__ == "__main__":
    os.environ.setdefault("MPLBACKEND", "Agg")
    warnings.simplefilter("ignore")
    for name in sys.argv[1:]:
        print(f"{name}: {update(Path(name).resolve())} examples", file=sys.stderr)
