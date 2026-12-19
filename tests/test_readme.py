"""The README stays within the competition limits: 1,000 words (and at most 998 raw tokens) and 2 figures or tables in total."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_readme", ROOT / "scripts" / "check_readme.py")
check_readme = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_readme)


def test_readme_within_limits() -> None:
    res = check_readme.check((ROOT / "README.md").read_text(encoding="utf-8"))
    assert res["words"] <= check_readme.WORD_LIMIT, f"{res['words']} words"
    assert res["raw"] <= check_readme.RAW_LIMIT, f"{res['raw']} raw tokens"
    assert res["images"] + res["tables"] <= check_readme.FIGURE_LIMIT, f"{res['images']} images and {res['tables']} tables"


def test_counting_rules() -> None:
    text = "# Title here\n\nA line with `code` and 3.5 ft.\n\n![fig one](a.png)\n<img src='b.gif'>\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n- ref 2011.\n"
    assert check_readme.count_words(text) == 19  # 2 + 7 + 2 (image) + 2 (img tag) + 2 + 2 (table cells) + 2
    assert check_readme.count_raw_tokens(text) == 28  # adds the heading marker, the pipes, the separator row and the list dash
    assert check_readme.count_figures(text) == (2, 1)
    assert not check_readme.check(text)["ok"]  # two images plus one table is three


def test_limits_bite() -> None:
    assert not check_readme.check("word " * 1001)["ok"]
    assert not check_readme.check("word " * 999)["ok"]  # under 1,000 words but over 998 raw tokens
    assert check_readme.check("word " * 998)["ok"]
    res = check_readme.check("word " * 900 + "- " * 99)  # symbols count as raw tokens only
    assert res["words"] == 900 and res["raw"] == 999 and not res["ok"]


def test_references_excluded() -> None:
    body = "# Title\n\nFour words of text.\n\n"
    refs = "## 7. References\n\n- Author, A. (2020). A long title here. Journal 1, 1-2.\n"
    assert check_readme.count_words(check_readme.counted_text(body + refs)) == check_readme.count_words(body) == 5
    assert check_readme.check(body + refs)["words"] == 5
    assert check_readme.counted_text(body) == body  # no references heading: everything counts
    assert check_readme.check("word " * 998 + "\n## References\n" + "ref " * 50)["ok"]
    assert check_readme.count_raw_tokens(check_readme.counted_text(body + refs)) == 6  # the heading marker counts as a raw token
