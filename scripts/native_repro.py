#!/usr/bin/env python3
"""Is a native wheel a reproducible build? Two builds of one commit, compared byte for byte and by size (ArcadeData/arcadedb-python#404).

Issue 404 found that two native wheels of one commit ran the single-record UPDATE 32 percent apart, and that their `libarcadedb.so` files
differ in 147 million byte positions. `native-repro.yml` builds the library twice from one commit on two runners, with the same command
as `test-native.yml` (`native/scripts/build-image.sh` in the manylinux_2_28 container), and does the same with the combined image of
#660 (`native-combined/build.sh`, check 9). This script reads what each build leaves and compares the two. Nothing is timed.

    native_repro.py images [--engine E]      the images to build twice and the parameters of each (GraalVM archive, sha256, container, heap);
                                             the combined image is left out when E is not the release of its libarcadedb pin
    native_repro.py fingerprint LIBDIR OUT   the figures of one build as JSON: sha256 of the library, its section sizes (readelf -S),
                                             and what the native-image output states (reachable types, code area, image heap, objects)
    native_repro.py compare A.json B.json [--lib-a FILE --lib-b FILE] [--table FILE] [--strict]
                                             the table of the two builds; with both libraries it also counts the byte positions that differ

A build is reproducible when the two library sha256 agree. When they do not, the table says which sections differ in size and whether
the image heap and the code area are the same size. A difference does not turn the run red (the answer is the data, and today the answer is
"not reproducible", GraalVM CE has no option for it, oracle/graal#291); a failed build does, and so does a combined wheel that does
not build or fails the smoke. `--strict` makes a difference an error, for the day that changes.

Output is ASCII only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess  # nosec B404 - runs readelf with a fixed argument list
import sys
from pathlib import Path

CHUNK = 16 * 1024 * 1024


# --- the images to build ---------------------------------------------------------------------------------------------------

PIN = Path(__file__).resolve().parents[1] / "native-combined" / "libarcadedb-pin.sh"


def pinned_engine() -> str:
    """The one ArcadeDB release the combined image builds with: the TAG of its libarcadedb pin."""
    return re.search(r"^TAG=(\S+)$", PIN.read_text(encoding="utf-8"), re.M).group(1)


def images(engine: str = "") -> list[dict[str, str]]:
    """`native` is the linux-x86_64 leg of test-native.yml; `combined` (#660) is every platform test-native-combined.yml knows."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import select_native_matrix  # noqa: E402

    wanted = [("native", {"key": "linux-x86_64"})]
    if engine in ("", pinned_engine()):
        wanted += [
            ("combined", leg) for leg in select_native_matrix.combined_legs("schedule")
        ]
    out = []
    for image, leg in wanted:
        p = select_native_matrix.PLATFORMS[leg["key"]]
        fields = ("runner", "container", "graalvm_asset", "graalvm_sha256", "xmx")
        out.append(
            {"image": image, "key": leg["key"], "ni_extra": p["ni_extra"]}
            | {name: p[name] for name in fields}
        )
    return out


# --- reading one build -----------------------------------------------------------------------------------------------------

SECTION_RE = re.compile(
    r"^\s*\[\s*\d+\]\s+(?P<name>\S+)\s+(?P<type>\S+)\s+(?P<addr>[0-9a-f]+)\s+(?P<off>[0-9a-f]+)\s+(?P<size>[0-9a-f]+)\s"
)


def parse_sections(readelf_text: str) -> dict[str, int]:
    """Section name -> size in bytes, from the text of `readelf -S -W`."""
    sections: dict[str, int] = {}
    for line in readelf_text.splitlines():
        m = SECTION_RE.match(line)
        if m and m.group("name") != "NULL":
            sections[m.group("name")] = int(m.group("size"), 16)
    return sections


def _num(text: str) -> int:
    return int(text.replace(",", ""))


def parse_build_log(text: str) -> dict[str, float | int]:
    """The figures the native-image output states: what the analysis found, the code area and the image heap."""
    found: dict[str, float | int] = {}
    patterns = [
        (
            r"([\d,]+) types,\s+([\d,]+) fields, and\s+([\d,]+) methods found reachable",
            ("reachable_types", "reachable_fields", "reachable_methods"),
            _num,
        ),
        (
            r"([\d.]+)MiB \(\s*[\d.]+%\) for code area:\s+([\d,]+) compilation units",
            ("code_area_mib", "compilation_units"),
            None,
        ),
        (
            r"([\d.]+)MiB \(\s*[\d.]+%\) for image heap:\s+([\d,]+) objects and ([\d,]+) resources",
            ("image_heap_mib", "image_heap_objects", "image_heap_resources"),
            None,
        ),
        (
            r"([\d.]+)MiB in total image size, ([\d.]+)MiB in total file size",
            ("total_image_mib", "total_file_mib"),
            None,
        ),
        (
            r"Finished generating 'libarcadedb(?:_core)?' in (?:(\d+)m )?(\d+)s",
            ("build_minutes", "build_seconds"),
            None,
        ),
    ]
    for pattern, names, conv in patterns:
        m = re.search(pattern, text)
        if not m:
            continue
        for name, value in zip(names, m.groups()):
            if value is None:
                value = "0"
            if conv:
                found[name] = conv(value)
            elif name.endswith("_mib"):
                found[name] = float(value)
            else:
                found[name] = _num(value)
    return found


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(libdir: Path) -> dict:
    # the combined image is libarcadedb_core.so; its libarcadedb.so is the C shim built against it
    core = libdir / "libarcadedb_core.so"
    lib = core if core.exists() else libdir / "libarcadedb.so"
    shim = libdir / "libarcadedb.so" if core.exists() else None
    readelf = (
        subprocess.run(  # nosec B603 B607 - fixed argument list, a file of this job
            ["readelf", "-S", "-W", str(lib)],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        ).stdout
    )
    log = (libdir / "build.log").read_text(encoding="utf-8", errors="replace")
    done = (libdir / "build.done").read_text(encoding="utf-8", errors="replace")
    report = re.search(r"used_classes (\d+) lines, analysis reports (\d+) KB", done)
    return {
        "library": lib.name,
        "shim_sha256": sha256_of(shim) if shim else None,
        "sha256": sha256_of(lib),
        "bytes": lib.stat().st_size,
        "sections": parse_sections(readelf),
        "log": parse_build_log(log),
        "used_classes_lines": int(report.group(1)) if report else None,
        "analysis_reports_kb": int(report.group(2)) if report else None,
    }


# --- comparing two builds --------------------------------------------------------------------------------------------------


def differing_bytes(a: Path, b: Path) -> int | None:
    """The number of byte positions at which two files of one size differ; None when the sizes differ (the positions then shift)."""
    if a.stat().st_size != b.stat().st_size:
        return None
    count = 0
    with a.open("rb") as fa, b.open("rb") as fb:
        while True:
            block_a, block_b = fa.read(CHUNK), fb.read(CHUNK)
            if not block_a:
                break
            x = int.from_bytes(block_a, "little") ^ int.from_bytes(block_b, "little")
            count += len(block_a) - x.to_bytes(len(block_a), "little").count(0)
    return count


def rows(
    a: dict, b: dict, differing: int | None | str
) -> list[tuple[str, str, str, str]]:
    """(figure, build A, build B, verdict) for every figure of the two fingerprints."""

    def verdict(x, y) -> str:
        return "same" if x == y else "DIFFERENT"

    name = a.get("library", "libarcadedb.so")
    out = [
        (
            f"`{name}` sha256",
            a["sha256"][:16],
            b["sha256"][:16],
            verdict(a["sha256"], b["sha256"]),
        )
    ]
    out.append(
        (
            f"`{name}` bytes",
            f"{a['bytes']:,}",
            f"{b['bytes']:,}",
            verdict(a["bytes"], b["bytes"]),
        )
    )
    if a.get("shim_sha256"):
        x, y = a["shim_sha256"], b["shim_sha256"]
        out.append(("shim `libarcadedb.so` sha256", x[:16], y[:16], verdict(x, y)))
    if differing != "not measured":
        shown = (
            "sizes differ, positions shift" if differing is None else f"{differing:,}"
        )
        out.append(
            (
                "byte positions that differ",
                shown,
                "",
                "same" if differing == 0 else "DIFFERENT",
            )
        )
    for name in sorted(
        set(a["sections"]) | set(b["sections"]),
        key=lambda n: -max(a["sections"].get(n, 0), b["sections"].get(n, 0)),
    ):
        sa, sb = a["sections"].get(name), b["sections"].get(name)
        if sa is None or sb is None or sa != sb or max(sa, sb) >= 1_000_000:
            out.append(
                (
                    f"section `{name}` bytes",
                    f"{sa:,}" if sa is not None else "none",
                    f"{sb:,}" if sb is not None else "none",
                    verdict(sa, sb),
                )
            )
    labels = {
        "code_area_mib": "code area (MiB, native-image output)",
        "image_heap_mib": "image heap (MiB, native-image output)",
        "image_heap_objects": "image heap objects",
        "compilation_units": "compilation units",
        "reachable_types": "reachable types",
        "reachable_fields": "reachable fields",
        "reachable_methods": "reachable methods",
        "total_file_mib": "total file size (MiB)",
    }
    for key, label in labels.items():
        x, y = a["log"].get(key), b["log"].get(key)
        out.append(
            (
                label,
                f"{x:,}" if x is not None else "none",
                f"{y:,}" if y is not None else "none",
                verdict(x, y),
            )
        )
    # the combined build writes no analysis report
    for key, label in (
        ("analysis_reports_kb", "analysis reports (KB before deletion)"),
        ("used_classes_lines", "used classes (lines)"),
    ):
        x, y = a[key], b[key]
        if x is not None or y is not None:
            out.append(
                (
                    label,
                    f"{x:,}" if x is not None else "none",
                    f"{y:,}" if y is not None else "none",
                    verdict(x, y),
                )
            )
    return out


def table(a: dict, b: dict, differing: int | None | str) -> str:
    lines = ["| Figure | Build A | Build B | |", "|---|---|---|---|"]
    lines += [f"| {f} | {x} | {y} | {v} |" for f, x, y, v in rows(a, b, differing)]
    return "\n".join(lines)


def reproducible(a: dict, b: dict) -> bool:
    return (a["sha256"], a.get("shim_sha256")) == (b["sha256"], b.get("shim_sha256"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    images_ = sub.add_parser("images")
    images_.add_argument("--engine", default="")
    fp = sub.add_parser("fingerprint")
    fp.add_argument("libdir", type=Path)
    fp.add_argument("out", type=Path)
    cmp_ = sub.add_parser("compare")
    cmp_.add_argument("a", type=Path)
    cmp_.add_argument("b", type=Path)
    cmp_.add_argument("--lib-a", type=Path)
    cmp_.add_argument("--lib-b", type=Path)
    cmp_.add_argument("--table", type=Path, help="write the table here")
    cmp_.add_argument(
        "--strict", action="store_true", help="exit 1 when the two libraries differ"
    )
    args = parser.parse_args(argv)

    if args.command == "images":
        print(f"images={json.dumps(images(args.engine), separators=(',', ':'))}")
        return 0
    if args.command == "fingerprint":
        data = fingerprint(args.libdir)
        args.out.write_text(
            json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            f"{data['sha256']}  {data['bytes']} bytes, {len(data['sections'])} sections, text {data['sections'].get('.text', 0):,}"
        )
        return 0

    a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (args.a, args.b))
    differing: int | None | str = "not measured"
    if args.lib_a and args.lib_b:
        differing = differing_bytes(args.lib_a, args.lib_b)
    text = table(a, b, differing)
    same = reproducible(a, b)
    verdict = (
        "The two builds of one commit gave the same library: this build is reproducible."
        if same
        else "The two builds of one commit gave different libraries: a published wheel is one draw from a spread, not the build of its commit."
    )
    print(text)
    print()
    print(verdict)
    if args.table:
        args.table.write_text(text + "\n\n" + verdict + "\n", encoding="utf-8")
    if not same:
        print("::warning::the two native builds of one commit differ (issue 404)")
    return 0 if same or not args.strict else 1


if __name__ == "__main__":
    sys.exit(main())
