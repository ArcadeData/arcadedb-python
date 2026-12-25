#!/usr/bin/env bash
# Prototype of ArcadeData/arcadedb-python#660, checks 1 and 3 (the build): ONE GraalVM native image from
#   the engine and server jars of the pinned ArcadeDB release (native/pom.xml),
#   the Java sources of the libarcadedb release tag of the SAME version (native-combined/libarcadedb-pin.sh; ArcadeData/libarcadedb, Apache-2.0),
#   and this repository's own org.humemai.nativelib entry points (all arcadedbpy_*),
# plus libarcadedb's C shim built against it. It does not touch native/ and ships nothing.
# Output in OUTDIR:  libarcadedb_core.so (the image: arcadedb__raw_*, arcadedbpy_*, graal_*), libarcadedb.so (the shim: the arcadedb_* API of the header),
#   libjvector-<x86_64|aarch64>.so, libarcadedb-src/{include/arcadedb.h,LICENSE,NOTICE} (the pinned libarcadedb files the checks read), build.log, build.done.
# usage: GRAALVM_HOME_P5=<graalvm ce 25.4.4.1.1> [ARCADEDB_ENGINE_VERSION=26.12.1] [XMX=12g] [MARCH=compatibility] build.sh OUTDIR
# Linux x86_64 and aarch64 only for now.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
: "${GRAALVM_HOME_P5:?set GRAALVM_HOME_P5 to the GraalVM CE 25.4.4.1.1 home}"
case "$(uname -sm)" in
    "Linux x86_64" | "Linux aarch64") JARCH=$(uname -m) ;;
    *)
        echo "the combined image builds on Linux x86_64 and aarch64 only for now, not $(uname -sm)" >&2
        exit 1
        ;;
esac
OUT=${1:?usage: build.sh OUTDIR}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
ENGINE=${ARCADEDB_ENGINE_VERSION:-26.12.1}
XMX=${XMX:-12g}
MARCH=${MARCH:-compatibility}

# check 1: the libarcadedb tag and the ArcadeDB release are the same version, and the checkout is the pinned commit
TAG=
SHA=
# shellcheck source=libarcadedb-pin.sh
. "$HERE/libarcadedb-pin.sh"
[ -n "$TAG" ] && [ -n "$SHA" ] || {
    echo "native-combined/libarcadedb-pin.sh has no TAG and SHA" >&2
    exit 1
}
if [ "$TAG" != "$ENGINE" ]; then
    echo "version mismatch: the ArcadeDB release is $ENGINE but native-combined/libarcadedb-pin.sh names the libarcadedb tag $TAG" >&2
    exit 1
fi
SRC=${LIBARCADEDB_SRC:-$OUT/libarcadedb-checkout}
if [ ! -d "$SRC/.git" ]; then
    git clone --quiet --depth 1 --branch "$TAG" https://github.com/ArcadeData/libarcadedb.git "$SRC"
fi
GOT=$(git -C "$SRC" rev-parse HEAD)
[ "$GOT" = "$SHA" ] || {
    echo "libarcadedb $TAG is $GOT, the pin says $SHA" >&2
    exit 1
}
POMV=$(sed -n 's|^  <version>\(.*\)</version>$|\1|p' "$SRC/pom.xml" | head -1)
POMA=$(sed -n 's|^ *<arcadedb.version>\(.*\)</arcadedb.version>$|\1|p' "$SRC/pom.xml" | head -1)
[ "$POMV" = "$ENGINE" ] && [ "$POMA" = "$ENGINE" ] || {
    echo "version mismatch: libarcadedb pom says version $POMV and arcadedb.version $POMA, the ArcadeDB release is $ENGINE" >&2
    exit 1
}
echo "libarcadedb $TAG ($GOT) matches the ArcadeDB release $ENGINE"

# the pinned libarcadedb files that the checks and the licence gate read
mkdir -p "$OUT/libarcadedb-src/include"
cp "$SRC/include/arcadedb.h" "$OUT/libarcadedb-src/include/"
cp "$SRC/LICENSE" "$SRC/NOTICE" "$OUT/libarcadedb-src/"

# a scratch copy of native/ with libarcadedb's sources added: native/ itself stays as it is
W=$OUT/work
rm -rf "$W"
mkdir -p "$W"
cp -r "$REPO/native/pom.xml" "$REPO/native/mvnw" "$REPO/native/mvnw.cmd" "$REPO/native/src" "$W/"
[ -d "$REPO/native/.mvn" ] && cp -r "$REPO/native/.mvn" "$W/.mvn"
mkdir -p "$W/src/main/java" "$W/src/main/resources/META-INF/native-image/com.arcadedb"
cp -r "$SRC/src/main/java/com" "$W/src/main/java/"
cp -r "$SRC/src/main/resources/META-INF/native-image/com.arcadedb/libarcadedb" "$W/src/main/resources/META-INF/native-image/com.arcadedb/"
# the image is libarcadedb_core (the shim keeps the name libarcadedb); the anchor must match exactly once
[ "$(grep -c '<imageName>libarcadedb</imageName>' "$W/pom.xml")" = 1 ] || {
    echo "native/pom.xml: <imageName>libarcadedb</imageName> is not there exactly once" >&2
    exit 1
}
sed -i 's|<imageName>libarcadedb</imageName>|<imageName>libarcadedb_core</imageName>|' "$W/pom.xml"

# 1. the shim object first: it does not depend on the image, so a C error fails fast
cc -std=c11 -Wall -Wextra -Werror -c -fPIC -O2 -I"$SRC/include" "$SRC/src/main/c/shim.c" -o "$OUT/shim.o"

# 2. the image: the options of native/scripts/build-image.sh, plus the soname the shim links against
export JAVA_HOME=$GRAALVM_HOME_P5 PATH=$GRAALVM_HOME_P5/bin:$PATH
export NATIVE_IMAGE_OPTIONS="-J-Dfastops.mode=1 -J-Xmx$XMX -H:-VectorAPISupport -H:CompilationExpirationPeriod=900 -H:NativeLinkerOption=-Wl,-soname,libarcadedb_core.so -march=$MARCH${NI_EXTRA:+ $NI_EXTRA}"
rm -f "$OUT/libarcadedb_core.so" "$OUT/libarcadedb.so"
(cd "$W" && ./mvnw -B --no-transfer-progress -f pom.xml -DskipTests -Darcadedb.version="$ENGINE" -Dgraalvm.version=25.4.4.1.1 -Dnative.opt=-O3 package) > "$OUT/build.log" 2>&1 || {
    tail -n 80 "$OUT/build.log" >&2
    echo "the combined image did not build, full log: $OUT/build.log" >&2
    exit 1
}
cp "$W/target/libarcadedb_core.so" "$OUT/"

# 3. the shim library, linked against the image
# $ORIGIN is for the dynamic linker, not the shell
# shellcheck disable=SC2016
cc -shared -o "$OUT/libarcadedb.so" "$OUT/shim.o" -L"$OUT" -larcadedb_core -Wl,-rpath,'$ORIGIN' -Wl,-soname,libarcadedb.so -lpthread

# Highway (jvector's native library), next to the image as in the shipped build
JAR="$HOME/.m2/repository/io/github/jbellis/jvector/4.0.2/jvector-4.0.2.jar"
J=$(unzip -l "$JAR" | awk -v n="libjvector-$JARCH.so" 'index($4, n) {print $4}' | head -1)
[ -n "$J" ] || {
    echo "libjvector-$JARCH.so is not in $JAR" >&2
    exit 1
}
unzip -p "$JAR" "$J" > "$OUT/libjvector-$JARCH.so"

sha256sum "$OUT/libarcadedb_core.so" "$OUT/libarcadedb.so" "$OUT/libjvector-$JARCH.so" > "$OUT/sha256.txt"
echo "combined image done: engine $ENGINE; libarcadedb $TAG ($GOT); march $MARCH; $(grep -a 'Finished generating' "$OUT/build.log")" | tee "$OUT/build.done"
