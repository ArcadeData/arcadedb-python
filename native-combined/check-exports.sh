#!/usr/bin/env bash
# ArcadeData/arcadedb-python#660, check 2: the exported symbols of the combined image (native-combined/build.sh).
#   libarcadedb.so       the shim: exports every function of libarcadedb's include/arcadedb.h exactly once, and no other arcadedb* name
#   libarcadedb_core.so  the image: arcadedb__raw_* (libarcadedb's entry points), arcadedbpy_* (ours), graal_*; no other arcadedb* name
#   no name is exported by both; the arcadedbpy_* set is the @CEntryPoint set of native/src; the arcadedb__raw_* set is the one of libarcadedb's sources
#   arcadedb_abi_version() of the loaded shim equals ARCADEDB_ABI_VERSION of the header
# usage: check-exports.sh LIBDIR   (the OUTDIR of build.sh)       Linux only (nm -D).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
LIBDIR=$(cd "${1:?usage: check-exports.sh LIBDIR}" && pwd)
HEADER=$LIBDIR/libarcadedb-src/include/arcadedb.h
SHIM=$LIBDIR/libarcadedb.so
CORE=$LIBDIR/libarcadedb_core.so
for f in "$HEADER" "$SHIM" "$CORE"; do [ -f "$f" ] || {
    echo "$f not found: run native-combined/build.sh first" >&2
    exit 1
}; done
fail=0
bad() {
    echo "FAIL: $*" >&2
    fail=1
}

# declarations only: comments are stripped first, so a function named in prose does not count (the method of libarcadedb's scripts/check-exports.sh)
DECLARED=$(perl -0pe 's{/\*.*?\*/}{}gs' "$HEADER" | grep -o -E 'arcadedb_[a-z_]*\(' | tr -d '(' | sort -u)
COUNT=$(printf '%s\n' "$DECLARED" | grep -c .)
[ "$COUNT" -ge 50 ] || {
    echo "only $COUNT function declarations found in $HEADER: the extraction no longer reaches the header's API" >&2
    exit 1
}
exported() { nm -D --defined-only "$1" | awk '{print $3}' | grep -E '^arcadedb' | sort; }
SHIM_SYMS=$(exported "$SHIM")
CORE_SYMS=$(exported "$CORE")

# the shim: every declared function once, nothing else under arcadedb
MISSING=$(comm -23 <(printf '%s\n' "$DECLARED") <(printf '%s\n' "$SHIM_SYMS" | sort -u))
[ -z "$MISSING" ] || bad "the shim does not export these functions of include/arcadedb.h: $MISSING"
EXTRA=$(comm -13 <(printf '%s\n' "$DECLARED") <(printf '%s\n' "$SHIM_SYMS" | sort -u))
[ -z "$EXTRA" ] || bad "the shim exports names that include/arcadedb.h does not declare: $EXTRA"
TWICE=$(printf '%s\n' "$SHIM_SYMS" | uniq -d)
[ -z "$TWICE" ] || bad "the shim exports a name twice: $TWICE"

# the image: libarcadedb's raw entry points, our arcadedbpy_*, nothing else under arcadedb
OTHER=$(printf '%s\n' "$CORE_SYMS" | grep -v -E '^(arcadedb__raw_|arcadedbpy_)' || true)
[ -z "$OTHER" ] || bad "the image exports arcadedb names with neither prefix (ours must be arcadedbpy_*): $OTHER"
TWICE=$(printf '%s\n' "$CORE_SYMS" | uniq -d)
[ -z "$TWICE" ] || bad "the image exports a name twice: $TWICE"
BOTH=$(comm -12 <(printf '%s\n' "$SHIM_SYMS" | sort -u) <(printf '%s\n' "$CORE_SYMS" | sort -u))
[ -z "$BOTH" ] || bad "the shim and the image export the same name: $BOTH"

# the image's arcadedbpy_* are exactly the @CEntryPoint names of this repository's sources, its arcadedb__raw_* exactly libarcadedb's
OURS=$(grep -rhoE 'CEntryPoint\(name = "[A-Za-z0-9_]+"' "$REPO/native/src" | sed 's/.*"\(.*\)"/\1/' | sort)
NOT_PREFIXED=$(printf '%s\n' "$OURS" | grep -v '^arcadedbpy_' || true)
[ -z "$NOT_PREFIXED" ] || bad "an entry point of native/src lacks the arcadedbpy_ prefix: $NOT_PREFIXED"
GOT_PY=$(printf '%s\n' "$CORE_SYMS" | grep '^arcadedbpy_' || true)
[ "$GOT_PY" = "$OURS" ] || bad "the arcadedbpy_* exports differ from the @CEntryPoints of native/src: $(diff <(printf '%s\n' "$OURS") <(printf '%s\n' "$GOT_PY") | tr '\n' ' ')"
if [ -d "$LIBDIR/libarcadedb-checkout/src/main/java" ]; then
    THEIRS=$(grep -rhoE 'CEntryPoint\(name = "arcadedb__raw_[A-Za-z0-9_]+"' "$LIBDIR/libarcadedb-checkout/src/main/java" | sed 's/.*"\(.*\)"/\1/' | sort)
    GOT_RAW=$(printf '%s\n' "$CORE_SYMS" | grep '^arcadedb__raw_' || true)
    [ "$GOT_RAW" = "$THEIRS" ] || bad "the arcadedb__raw_* exports differ from libarcadedb's @CEntryPoints: $(diff <(printf '%s\n' "$THEIRS") <(printf '%s\n' "$GOT_RAW") | tr '\n' ' ')"
fi
[ "$fail" = 0 ] || exit 1

# the ABI version of the loaded shim (it creates the isolate of the image and asks it)
WANT=$(perl -0pe 's{/\*.*?\*/}{}gs' "$HEADER" | sed -n 's/^[[:space:]]*#define[[:space:]]\{1,\}ARCADEDB_ABI_VERSION[[:space:]]\{1,\}\([0-9]\{1,\}\).*/\1/p')
[ -n "$WANT" ] || {
    echo "ARCADEDB_ABI_VERSION is not defined in $HEADER" >&2
    exit 1
}
GOT=$(uv run --no-project --python 3.12 python -I -c 'import ctypes, sys; print(ctypes.CDLL(sys.argv[1]).arcadedb_abi_version())' "$SHIM")
[ "$GOT" = "$WANT" ] || {
    echo "arcadedb_abi_version() is $GOT, the header says ARCADEDB_ABI_VERSION $WANT" >&2
    exit 1
}

echo "exports ok: $COUNT header functions once in the shim, $(printf '%s\n' "$OURS" | grep -c .) arcadedbpy_* and $(printf '%s\n' "$CORE_SYMS" | grep -c '^arcadedb__raw_') arcadedb__raw_* in the image, no name twice; ABI version $GOT"
