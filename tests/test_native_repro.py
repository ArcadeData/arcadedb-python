"""The comparison of two builds of one native library (scripts/native_repro.py, native-repro.yml, ArcadeData/arcadedb-python#404). Fixtures only:
readelf and the native-image build run in the workflow."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _load():
    spec = importlib.util.spec_from_file_location(
        "native_repro", SCRIPTS / "native_repro.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["native_repro"] = module
    spec.loader.exec_module(module)
    return module


nr = _load()

READELF = """There are 27 section headers, starting at offset 0xa0b3f48:

Section Headers:
  [Nr] Name              Type            Address          Off    Size   ES Flg Lk Inf Al
  [ 0]                   NULL            0000000000000000 000000 000000 00      0   0  0
  [ 1] .note.gnu.build-id NOTE            00000000000002a8 0002a8 000024 00   A  0   0  4
  [ 2] .dynsym           DYNSYM          00000000000002d0 0002d0 000108 18   A  7   1  8
  [10] .text             PROGBITS        0000000000001000 001000 6e5b3b9 00  AX  0   0 16
  [11] .svm_heap         PROGBITS        00000000069a0000 69a0000 31ac000 00  WA  0   0 4096
"""

LOG = """   21,374 types,  36,542 fields, and 112,448 methods found reachable
 110.18MiB (66.47%) for code area:    64,623 compilation units
  49.69MiB (29.98%) for image heap:  450,551 objects and 145 resources
   5.89MiB ( 3.55%) for other data
 165.76MiB in total image size, 160.63MiB in total file size
Finished generating 'libarcadedb' in 6m 34s.
"""


def test_sections_are_read_from_readelf_and_the_null_section_is_left_out():
    sections = nr.parse_sections(READELF)
    assert sections == {
        ".note.gnu.build-id": 0x24,
        ".dynsym": 0x108,
        ".text": 0x6E5B3B9,
        ".svm_heap": 0x31AC000,
    }


def test_the_build_log_gives_the_figures_that_native_image_states():
    figures = nr.parse_build_log(LOG)
    assert (
        figures["reachable_types"] == 21374 and figures["reachable_methods"] == 112448
    )
    assert figures["code_area_mib"] == 110.18 and figures["compilation_units"] == 64623
    assert (
        figures["image_heap_mib"] == 49.69 and figures["image_heap_objects"] == 450551
    )
    assert figures["total_file_mib"] == 160.63
    assert (figures["build_minutes"], figures["build_seconds"]) == (6, 34)


def test_the_bytes_that_differ_are_counted_and_a_size_difference_is_none(tmp_path):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    a.write_bytes(bytes(40_000_000))
    data = bytearray(40_000_000)
    for i in (0, 1, 17_000_000, 39_999_999):
        data[i] = 7
    b.write_bytes(data)
    c.write_bytes(bytes(10))
    assert nr.differing_bytes(a, a) == 0
    assert nr.differing_bytes(a, b) == 4
    assert nr.differing_bytes(a, c) is None


def _fp(sha, text=100, heap=50):
    return {
        "sha256": sha * 64,
        "bytes": 1000,
        "sections": {".text": text, ".svm_heap": heap},
        "log": nr.parse_build_log(LOG),
        "used_classes_lines": 16001,
        "analysis_reports_kb": 603564,
    }


def test_the_table_flags_every_difference_and_the_verdict_follows_the_hash(
    tmp_path, capsys
):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(_fp("a", text=100)), encoding="utf-8")
    b.write_text(json.dumps(_fp("b", text=130)), encoding="utf-8")
    out = tmp_path / "t.md"
    assert nr.main(["compare", str(a), str(b), "--table", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "| section `.text` bytes | 100 | 130 | DIFFERENT |" in text
    assert "| image heap (MiB, native-image output) | 49.69 | 49.69 | same |" in text
    assert "different libraries" in text
    # --strict makes the difference an error, and an equal pair passes it
    assert nr.main(["compare", str(a), str(b), "--strict"]) == 1
    b.write_text(json.dumps(_fp("a", text=100)), encoding="utf-8")
    assert nr.main(["compare", str(a), str(b), "--strict"]) == 0
    assert "reproducible" in capsys.readouterr().out


def test_the_native_image_is_the_leg_test_native_builds_and_the_combined_one_has_both_linux_platforms():
    images = nr.images()
    assert [(i["image"], i["key"]) for i in images] == [
        ("native", "linux-x86_64"),
        ("combined", "linux-x86_64"),
        ("combined", "linux-aarch64"),
    ]
    for i in images:
        assert i["container"].startswith("quay.io/pypa/manylinux_2_28_")
        assert len(i["graalvm_sha256"]) == 64 and i["xmx"] == "12g"


def test_an_engine_other_than_the_libarcadedb_pin_builds_no_combined_image(capsys):
    assert nr.images(nr.pinned_engine()) == nr.images()
    assert nr.main(["images", "--engine", "1.2.3"]) == 0
    name, _, value = capsys.readouterr().out.strip().partition("=")
    assert name == "images"
    assert [i["image"] for i in json.loads(value)] == ["native"]


def test_the_fingerprint_of_a_combined_build_reads_the_image_and_the_shim(
    tmp_path, monkeypatch
):
    (tmp_path / "libarcadedb_core.so").write_bytes(b"image")
    (tmp_path / "libarcadedb.so").write_bytes(b"shim")
    (tmp_path / "build.log").write_text(
        "Finished generating 'libarcadedb_core' in 2m 3s.\n", encoding="utf-8"
    )
    (tmp_path / "build.done").write_text("combined image done\n", encoding="utf-8")
    monkeypatch.setattr(
        nr.subprocess, "run", lambda *a, **k: type("P", (), {"stdout": ""})()
    )
    fp = nr.fingerprint(tmp_path)
    assert fp["library"] == "libarcadedb_core.so" and fp["shim_sha256"]
    assert fp["log"]["build_seconds"] == 3 and fp["used_classes_lines"] is None
    text = nr.table(fp, fp | {"shim_sha256": "0" * 64}, "not measured")
    assert "`libarcadedb_core.so` sha256" in text and "used classes" not in text
    assert not nr.reproducible(fp, fp | {"shim_sha256": "0" * 64})
