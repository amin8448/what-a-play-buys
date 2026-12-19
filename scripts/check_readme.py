"""Check README.md against the competition limits: at most 1,000 words and 2 figures or tables.

Counting follows the organizers' answer of 4 October 2026: headings, captions
and code blocks count; the references section does not (from the "References"
heading to the end of the file). Everything else counts, including image alt
text and paths. A word is a whitespace-separated token containing at least one
letter or digit, so table pipes and heading markers are not words but everything
else is. A figure is an
image of any kind (Markdown image or HTML img, a GIF included); a table is a
Markdown table (a header row followed by a separator row).

A second, stricter count guards against a different reading of the rule: the
raw number of whitespace-separated tokens before the References heading,
symbols included, at most `RAW_LIMIT`.

Run: uv run python scripts/check_readme.py [path]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

WORD_LIMIT = 1000
RAW_LIMIT = 998
FIGURE_LIMIT = 2
PROJECT_ROOT = Path(__file__).resolve().parents[1]

_TOKEN_HAS_ALNUM = re.compile(r"[A-Za-z0-9]")
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_HTML_IMAGE = re.compile(r"<img\b", re.IGNORECASE)
_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")
_REFERENCES = re.compile(r"^#{1,6}\s+(\d+\.\s*)?References\s*$", re.MULTILINE)


def counted_text(text: str) -> str:
    """The part of the README that counts toward the word limit: everything before the References heading."""
    m = _REFERENCES.search(text)
    return text[: m.start()] if m else text


def count_words(text: str) -> int:
    return sum(1 for tok in text.split() if _TOKEN_HAS_ALNUM.search(tok))


def count_raw_tokens(text: str) -> int:
    """Every whitespace-separated token, symbols and table pipes included."""
    return len(text.split())


def count_figures(text: str) -> tuple[int, int]:
    """(images, tables)."""
    images = len(_MD_IMAGE.findall(text)) + len(_HTML_IMAGE.findall(text))
    lines = text.splitlines()
    tables = sum(1 for i in range(1, len(lines)) if _TABLE_SEPARATOR.match(lines[i]) and "|" in lines[i - 1])
    return images, tables


def check(text: str) -> dict[str, object]:
    body = counted_text(text)
    words, raw = count_words(body), count_raw_tokens(body)
    images, tables = count_figures(text)
    ok = words <= WORD_LIMIT and raw <= RAW_LIMIT and images + tables <= FIGURE_LIMIT
    return {"words": words, "raw": raw, "images": images, "tables": tables, "ok": ok}


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT_ROOT / "README.md"
    res = check(path.read_text(encoding="utf-8"))
    print(
        f"{path.name}: {res['words']} words excluding references (limit {WORD_LIMIT}), {res['raw']} raw tokens (limit {RAW_LIMIT}), "
        f"{res['images']} images + {res['tables']} tables (limit {FIGURE_LIMIT} in total)"
    )
    if not res["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
