#!/usr/bin/env python3
"""Check the links of the built Antora site of docs/ (ArcadeData/arcadedb-python#568, #289).

`antora docs/antora-playbook.yml` fails on a broken `xref:` between pages, but not on a fragment (`xref:how-to/facets.adoc#limits[...]`
whose anchor was renamed), on a link inside a page to a heading that is gone, or on an external URL that has moved. This script reads
the HTML of the site:

- every internal link (a relative `href` or `src`) must name a file of the site, and a `#fragment` must be an `id` or `name` in it
- with `--external`, every `http(s)` URL is requested once: 404, 410 and a name that does not resolve fail; 401, 403, 429, a 5xx and
  a timeout are only listed, because a shared runner is often refused or slow and that says nothing about the page

The fragment of an external URL is not checked.

usage:
    check_docs_links.py docs/build/site
    check_docs_links.py docs/build/site --external

Exit codes: 0 all links resolve, 1 a broken link, 2 the site directory is missing or empty. Output is ASCII only.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

# hosts that a page uses as an example of an address, never as a link to follow
EXAMPLE_HOSTS = {
    "localhost",
    "127.0.0.1",
    "0.0.0.0",
    "example.com",
    "www.example.com",
    "my-host",
    "host",
}  # nosec B104
SOFT = {401, 403, 429}


class Page(HTMLParser):
    """The ids and the links of one HTML file."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: set[str] = set()
        self.links: list[tuple[str, int]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        for key in ("id", "name"):
            if values.get(key):
                self.ids.add(values[key])
        for key in ("href", "src"):
            value = values.get(key)
            if value and not (key == "src" and value.startswith("data:")):
                self.links.append((value, self.getpos()[0]))


def parse(path: Path) -> Page:
    page = Page()
    page.feed(path.read_text(encoding="utf-8"))
    return page


def target_file(site: Path, source: Path, path: str) -> Path | None:
    """The file of the site that a link path names, or None."""
    base = site if path.startswith("/") else source.parent
    candidate = (
        base / urllib.parse.unquote(path.lstrip("/") if path.startswith("/") else path)
    ).resolve()
    if site.resolve() not in candidate.parents and candidate != site.resolve():
        return None
    if candidate.is_dir():
        candidate = candidate / "index.html"
    return candidate if candidate.is_file() else None


def check_internal(site: Path) -> tuple[list[str], set[str], int]:
    site = site.resolve()
    pages = {p: parse(p) for p in sorted(site.rglob("*.html"))}
    problems: list[str] = []
    external: set[str] = set()
    checked = 0
    for source, page in pages.items():
        shown = source.relative_to(site).as_posix()
        for link, line in page.links:
            parts = urllib.parse.urlsplit(link)
            if parts.scheme in ("http", "https"):
                external.add(link.split("#", 1)[0])
                continue
            if parts.scheme or link.startswith("//"):
                continue  # mailto:, javascript:, data:
            checked += 1
            if not parts.path:
                if (
                    parts.fragment
                    and parts.fragment not in page.ids
                    and parts.fragment != "top"
                ):
                    problems.append(
                        f"{shown}:{line}: #{parts.fragment} is not an anchor of this page"
                    )
                continue
            target = target_file(site, source, parts.path)
            if target is None:
                problems.append(f"{shown}:{line}: {link} names no file of the site")
            elif parts.fragment and target.suffix == ".html":
                other = pages.get(target) or parse(target)
                if parts.fragment not in other.ids:
                    problems.append(
                        f"{shown}:{line}: {link} - {target.relative_to(site).as_posix()} has no anchor #{parts.fragment}"
                    )
    return problems, external, checked


def request(url: str) -> tuple[str, int | None, str]:
    """(url, status or None, note) of one GET; a redirect is followed."""
    agent = {
        "User-Agent": "arcadedb-python-docs-link-check (+https://github.com/ArcadeData/arcadedb-python)"
    }
    last = "no answer"
    for _ in range(2):
        try:
            req = urllib.request.Request(
                url, headers=agent
            )  # nosec B310 - an http(s) URL of a page of this repository
            with urllib.request.urlopen(req, timeout=30) as response:  # nosec B310
                return url, response.status, ""
        except urllib.error.HTTPError as err:
            return url, err.code, err.reason if isinstance(err.reason, str) else ""
        except urllib.error.URLError as err:
            last = str(err.reason)
            if isinstance(err.reason, socket.gaierror):
                return url, None, f"dns: {last}"
        except (TimeoutError, OSError) as err:
            last = str(err)
    return url, None, f"timeout or refused: {last}"


def check_external(urls: set[str]) -> tuple[list[str], list[str]]:
    todo = sorted(
        u for u in urls if urllib.parse.urlsplit(u).hostname not in EXAMPLE_HOSTS
    )
    broken, soft = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for url, status, note in pool.map(request, todo):
            if status is None:
                (broken if note.startswith("dns") else soft).append(f"{url}: {note}")
            elif status in (404, 410):
                broken.append(f"{url}: HTTP {status}")
            elif status >= 400:
                soft.append(f"{url}: HTTP {status}")
    return broken, soft


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("site", type=Path)
    parser.add_argument(
        "--external", action="store_true", help="also request every http(s) URL once"
    )
    args = parser.parse_args(argv)
    if not args.site.is_dir() or not any(args.site.rglob("*.html")):
        print(f"no built site in {args.site}", file=sys.stderr)
        return 2
    problems, external, checked = check_internal(args.site)
    print(
        f"{checked} internal links checked, {len(problems)} broken; {len(external)} external URLs in the pages"
    )
    for problem in problems:
        print(f"::error::{problem}")
    if args.external:
        broken, soft = check_external(external)
        print(
            f"{len(external)} external URLs requested: {len(broken)} broken, {len(soft)} not answered as 2xx/3xx but not proof"
        )
        for line in soft:
            print(f"notice: {line}")
        for line in broken:
            print(f"::error::{line}")
        problems += broken
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
