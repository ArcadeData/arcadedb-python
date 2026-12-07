"""The two checks of the workflow docs-check.yml: stale pre-release advice (scripts/check_docs_prerelease.py, #555) and the links of
the built site (scripts/check_docs_links.py, #568). Both run on fixtures here, with no network.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


prerelease = _load("check_docs_prerelease")
links = _load("check_docs_links")


# --- pre-release advice -------------------------------------------------------------------------------------------------


def _pages(tmp_path, text):
    page = tmp_path / "how-to" / "facets.adoc"
    page.parent.mkdir(parents=True)
    page.write_text(text, encoding="utf-8")
    return tmp_path


STALE = (
    "Until 26.12.1 is released, a pre-release wheel can bring the engine.\n"
    'Ask for it: `uv add "arcadedb-jvm==26.12.1.dev2"`.\n'
)


def test_a_named_prerelease_and_an_until_sentence_are_found(tmp_path):
    hits = prerelease.find_hits(_pages(tmp_path, STALE))
    assert [(h.line, h.base, h.kind) for h in hits] == [
        (1, "26.12.1", "until released"),
        (2, "26.12.1", "pinned pre-release"),
    ]


def test_generic_prerelease_advice_and_version_lists_are_not_hits(tmp_path):
    text = (
        "A later pre-release (`A.B.C.devN`) needs `uv add --prerelease allow arcadedb`.\n"
        "These releases, up to 26.12.1.dev2, accept JPype1 1.8.0.\n"
        "The order is `26.11.1.dev0`, then `26.11.1`.\n"
    )
    assert prerelease.find_hits(_pages(tmp_path, text)) == []


def test_the_line_is_stale_only_when_both_packages_have_the_final(tmp_path):
    hits = prerelease.find_hits(_pages(tmp_path, STALE))
    both = {"arcadedb": {"26.12.1"}, "arcadedb-jvm": {"26.12.1.dev2", "26.12.1"}}
    one = {"arcadedb": {"26.12.1"}, "arcadedb-jvm": {"26.12.1.dev2"}}
    none = {"arcadedb": {"26.12.1.dev2"}, "arcadedb-jvm": {"26.12.1.dev2"}}
    assert len(prerelease.stale(hits, both)[0]) == 2
    assert prerelease.stale(hits, one) == ([], hits)
    assert prerelease.stale(hits, none) == ([], [])


def test_the_script_fails_when_the_final_release_is_assumed_out(tmp_path, capsys):
    pages = _pages(tmp_path, STALE)
    assert (
        prerelease.main(["--pages", str(pages), "--assume-published", "26.12.1"]) == 1
    )
    assert (
        "::error file=docs/modules/ROOT/pages/how-to/facets.adoc,line=2::"
        in capsys.readouterr().out
    )


def test_the_script_reads_pypi_for_both_packages_and_fails_closed(
    tmp_path, monkeypatch, capsys
):
    pages = _pages(tmp_path, STALE)
    asked = []

    def pypi(package):
        asked.append(package)
        return (
            ["26.12.1.dev2", "26.12.1"] if package == "arcadedb" else ["26.12.1.dev2"]
        )

    monkeypatch.setattr(prerelease.check_version, "pypi_versions", pypi)
    assert (
        prerelease.main(["--pages", str(pages)]) == 0
    )  # one package only: a release in progress
    assert "release is in progress" in capsys.readouterr().out
    assert asked == ["arcadedb", "arcadedb-jvm"]

    def down(package):
        raise OSError("PyPI answered 503")

    monkeypatch.setattr(prerelease.check_version, "pypi_versions", down)
    assert prerelease.main(["--pages", str(pages)]) == 2


def test_the_pages_of_this_repository_name_no_prerelease_of_a_released_version():
    """The state of main today: 26.12.1 is not out, so the lines stay; the nightly run turns red when it is."""
    hits = prerelease.find_hits(prerelease.PAGES)
    assert {h.base for h in hits} <= {"26.12.1"}, hits


# --- links of the built site --------------------------------------------------------------------------------------------


def _site(tmp_path, files):
    for name, body in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"<html><body>{body}</body></html>", encoding="utf-8")
    return tmp_path


GOOD = {
    "index.html": '<h2 id="top-section">T</h2><a href="how-to/a.html#limits">a</a><a href="#top-section">s</a><a href="how-to/">d</a>',
    "how-to/a.html": '<h2 id="limits">L</h2><a href="../index.html">home</a><img src="../_/img/x.svg">',
    "how-to/index.html": "<p>d</p>",
    "_/img/x.svg": "<svg/>",
}


def test_a_site_whose_links_resolve_passes(tmp_path, capsys):
    assert links.main([str(_site(tmp_path, GOOD))]) == 0
    assert "0 broken" in capsys.readouterr().out


@pytest.mark.parametrize(
    "page,body,message",
    [
        (
            "index.html",
            '<a href="how-to/a.html#renamed">x</a>',
            "has no anchor #renamed",
        ),
        ("index.html", '<a href="how-to/gone.html">x</a>', "names no file of the site"),
        (
            "index.html",
            '<a href="#nowhere">x</a>',
            "#nowhere is not an anchor of this page",
        ),
        (
            "how-to/a.html",
            '<a href="../../outside.html">x</a>',
            "names no file of the site",
        ),
    ],
)
def test_a_broken_internal_link_fails_and_names_page_and_line(
    tmp_path, capsys, page, body, message
):
    files = dict(GOOD)
    files[page] = files[page] + body
    assert links.main([str(_site(tmp_path, files))]) == 1
    out = capsys.readouterr().out
    assert message in out and page in out


def test_a_missing_site_is_an_error_and_not_a_pass(tmp_path):
    assert links.main([str(tmp_path / "nothing")]) == 2
    assert links.main([str(tmp_path)]) == 2


def test_external_links_are_collected_without_a_request_unless_asked(
    tmp_path, monkeypatch
):
    files = dict(GOOD)
    files[
        "index.html"
    ] += '<a href="https://example.org/x#frag">e</a><a href="http://localhost:2480/">l</a>'
    site = _site(tmp_path, files)
    monkeypatch.setattr(links, "request", lambda url: pytest.fail(f"requested {url}"))
    assert links.main([str(site)]) == 0


def test_external_404_and_dns_fail_and_the_refusals_only_warn(
    tmp_path, monkeypatch, capsys
):
    files = dict(GOOD)
    files["index.html"] += "".join(
        f'<a href="https://{h}.test/p">x</a>'
        for h in ("ok", "gone", "refused", "nodns", "slow")
    )
    site = _site(tmp_path, files)
    answers = {
        "ok": (200, ""),
        "gone": (404, ""),
        "refused": (403, ""),
        "nodns": (None, "dns: not known"),
        "slow": (None, "timeout or refused: x"),
    }
    monkeypatch.setattr(
        links, "request", lambda url: (url, *answers[url.split("//")[1].split(".")[0]])
    )
    assert links.main([str(site), "--external"]) == 1
    out = capsys.readouterr().out
    assert "::error::https://gone.test/p: HTTP 404" in out
    assert "::error::https://nodns.test/p: dns" in out
    assert "notice: https://refused.test/p: HTTP 403" in out
    assert "notice: https://slow.test/p" in out
    assert (
        "::error::https://ok.test" not in out
        and "::error::https://refused.test" not in out
    )


# --- the workflow ---------------------------------------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]


def test_the_nightly_docs_check_is_reported_when_it_is_red_and_never_builds_a_wheel():
    workflows = ROOT / ".github" / "workflows"
    check = (workflows / "docs-check.yml").read_text(encoding="utf-8")
    name = next(
        line.split(": ", 1)[1]
        for line in check.splitlines()
        if line.startswith("name: ")
    )
    report = (workflows / "report-red-main.yml").read_text(encoding="utf-8")
    assert f'\n      - "{name}"\n' in report
    # the release of a version is noticed by the nightly run, not by a date in the file
    assert "schedule:" in check and "pull_request_target" not in check
    assert "--assume-published" in check
    for build in ("native-image", "scripts/build.sh", "docker build"):
        assert build not in check
    # the pull request tier only reads the built site offline
    assert "--external" in check and 'EVENT" = schedule' in check
