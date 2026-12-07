#!/usr/bin/env python3
"""Fail when a docs page still sends a reader to a pre-release that a final release has replaced (ArcadeData/arcadedb-python#555).

A page may say "Until 26.12.1 is released, a pre-release wheel brings ..." or tell the reader to install a named pre-release
(`uv add "arcadedb-jvm==26.12.1.dev2"`). Both are advice for the time before the final release `A.B.C` of that base exists. Once
`A.B.C` is on PyPI for BOTH packages (`arcadedb` and `arcadedb-jvm`), the sentence is stale and this script exits 1 and names the
page and the line. While only one package has it, a release is in progress and the script passes with a notice.

What counts as a pre-release install line of base `A.B.C`:

- a line with an install command (`uv add`, `uv run`, `uvx`, `--with`) and `==A.B.C.devN` (or `aN`, `bN`, `rcN`)
- a line with `Until A.B.C is released`

Generic advice with no version (`uv add --prerelease allow arcadedb` for "a later pre-release") stays: it is true at any time.

PyPI is read when the script runs, so the check needs no date: it turns red by itself on the first run after the release.

usage:
    check_docs_prerelease.py                          # the pages of docs/modules/ROOT/pages, PyPI read now
    check_docs_prerelease.py --assume-published 26.12.1   # as if the final A.B.C were on PyPI for both packages (a test, a preview)
    check_docs_prerelease.py --pages DIR

Exit codes: 0 no stale line, 1 a stale line, 2 PyPI could not be read (fails closed). Output is ASCII only.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Iterable, NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_version  # noqa: E402  (the PyPI reader of the release checks)

PACKAGES = ("arcadedb", "arcadedb-jvm")
PAGES = Path(__file__).resolve().parents[1] / "docs" / "modules" / "ROOT" / "pages"

INSTALL_LINE = re.compile(r"uv add|uv run|uvx|--with")
PINNED_PRERELEASE = re.compile(r"==(\d+\.\d+\.\d+)\.(?:dev|a|b|rc)\d+")
UNTIL_RELEASED = re.compile(r"Until (\d+\.\d+\.\d+) is released")


class Hit(NamedTuple):
    page: str
    line: int
    base: str
    kind: str
    text: str


def find_hits(pages: Path) -> list[Hit]:
    """Every pre-release install line of a concrete base version in the pages."""
    hits = []
    for page in sorted(pages.rglob("*.adoc")):
        relative = page.relative_to(pages).as_posix()
        for number, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
            if INSTALL_LINE.search(line):
                for m in PINNED_PRERELEASE.finditer(line):
                    hits.append(
                        Hit(
                            relative,
                            number,
                            m.group(1),
                            "pinned pre-release",
                            m.group(0),
                        )
                    )
            for m in UNTIL_RELEASED.finditer(line):
                hits.append(
                    Hit(relative, number, m.group(1), "until released", m.group(0))
                )
    return hits


def stale(
    hits: Iterable[Hit], published: dict[str, set[str]]
) -> tuple[list[Hit], list[Hit]]:
    """(stale, waiting): a hit is stale when its final base is on every package, waiting when it is on some."""
    stale_hits, waiting = [], []
    for hit in hits:
        on = [p for p in PACKAGES if hit.base in published[p]]
        if len(on) == len(PACKAGES):
            stale_hits.append(hit)
        elif on:
            waiting.append(hit)
    return stale_hits, waiting


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--pages", type=Path, default=PAGES)
    parser.add_argument(
        "--assume-published",
        action="append",
        default=[],
        metavar="A.B.C",
        help="treat this final version as published on both packages, and do not read PyPI",
    )
    args = parser.parse_args(argv)

    hits = find_hits(args.pages)
    print(f"{len(hits)} pre-release install lines of a named version in {args.pages}")
    for hit in hits:
        print(f"  {hit.page}:{hit.line}: {hit.base} ({hit.kind}: {hit.text})")

    bases = sorted({h.base for h in hits})
    published: dict[str, set[str]] = {p: set() for p in PACKAGES}
    if args.assume_published:
        for p in PACKAGES:
            published[p] = set(args.assume_published)
    elif bases:
        try:
            for p in PACKAGES:
                published[p] = set(check_version.pypi_versions(p))
        except OSError as err:
            print(f"cannot read PyPI: {err}", file=sys.stderr)
            return 2

    stale_hits, waiting = stale(hits, published)
    for hit in waiting:
        print(
            f"notice: {hit.base} is on PyPI for one package only, a release is in progress ({hit.page}:{hit.line})"
        )
    for hit in stale_hits:
        print(
            f"::error file=docs/modules/ROOT/pages/{hit.page},line={hit.line}::{hit.base} is on PyPI for "
            f"both packages: drop the pre-release advice ({hit.kind}: {hit.text})"
        )
    if stale_hits:
        print(
            f"{len(stale_hits)} stale line(s): the final release is out, so the page must not send readers to a pre-release"
        )
        return 1
    print(
        "ok: no page names a pre-release of a version that has a final release on both packages"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
