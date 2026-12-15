#!/usr/bin/env python3
"""ArcadeData/arcadedb-python#660, check 10: the combined wheel carries libarcadedb's LICENSE and NOTICE of the pinned tag.

usage: check-wheel-licenses.py WHEEL LIBDIR     (LIBDIR is the OUTDIR of native-combined/build.sh, which keeps libarcadedb-src/{LICENSE,NOTICE})

Both files must be in the wheel's dist-info licenses (licenses/libarcadedb-LICENSE and licenses/libarcadedb-NOTICE, named by
native/wheel/build_wheel.py --libarcadedb-src), non-empty, and byte for byte the files of the pinned tag. Standard library only.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    wheel, libdir = Path(argv[0]), Path(argv[1])
    bad = []
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        for n in ("LICENSE", "NOTICE"):
            want = (libdir / "libarcadedb-src" / n).read_bytes()
            if not want.strip():
                bad.append(f"the pinned libarcadedb {n} is empty")
                continue
            hits = [
                x
                for x in names
                if ".dist-info/licenses/" in x and x.endswith(f"/libarcadedb-{n}")
            ]
            if len(hits) != 1:
                bad.append(
                    f"expected one dist-info licenses/libarcadedb-{n} in {wheel.name}, found {hits}"
                )
            elif z.read(hits[0]) != want:
                bad.append(
                    f"{hits[0]} differs from the {n} of the pinned libarcadedb tag"
                )
            else:
                print(
                    f"ok: {hits[0]} ({len(want)} bytes) is the pinned libarcadedb {n}"
                )
    for b in bad:
        print(f"FAIL: {b}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
