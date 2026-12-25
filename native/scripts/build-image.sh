#!/usr/bin/env bash
# Build the native image (the shared library the `arcadedb` wheel ships): GraalVM CE 25.6.5.1, -O3, FFM unbound Highway
# handle (fastops.mode 1), -H:-VectorAPISupport (the CE 25.4 crash oracle/graal#14751 is fixed in 25.6; the flag stays until the Vector API is measured), engine jars of the pinned RELEASE (arcadedb.version, from
# Maven Central; a manual dev run may pass A.B.C-SNAPSHOT, which native/pom.xml resolves from the Sonatype snapshot repository; never a local SNAPSHOT), local symbols deleted (the default: a smaller image than the phase 7/8 profiling builds).
# MARCH (default compatibility = baseline x86-64, what a manylinux wheel promises, PEP 600; x86-64-v3 is the GraalVM CE default and the faster reference).
# usage: [MARCH=x86-64-v3] [XMX=12g] [NI_EXTRA="-H:NumberOfThreads=2"] build-image.sh [OUTDIR]     A laptop with other jobs runs it through its job gate; the CI calls it directly.
# Platforms: Linux (libarcadedb.so; also jvector's Highway library, libjvector-x86_64.so or libjvector-aarch64.so, both are in the jvector 4.0.2 jar), macOS
# (libarcadedb.dylib) and Windows in Git Bash with the MSVC environment loaded (libarcadedb.dll). The CI (test-native.yml) caps the
# builder heap and threads on the 7 GB macOS runner (XMX=5g, NI_EXTRA=-H:NumberOfThreads=2).
#   e.g. NEED_GB=13 JOB_MEM_GB=14 quiet_build.sh bash native/scripts/build-image.sh
set -eu
WT=$(cd "$(dirname "$0")/../.." && pwd)
G=${GRAALVM_HOME_P5:-$HOME/build-scratch/graalvm-dl-25.6.5.1/graalvm-community-25.6.5.1+2.1}
OUT=${1:-$WT/native/target/lib}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd) # absolute: the script changes directory below, and a relative OUTDIR would point under native/
ENGINE=${ARCADEDB_ENGINE_VERSION:-26.12.1}
MARCH=${MARCH:-compatibility}
XMX=${XMX:-12g}
case "$(uname -s)" in
    Linux) EXT=so ;;
    Darwin) EXT=dylib ;;
    MINGW* | MSYS* | CYGWIN*)
        EXT=dll
        G=$(cygpath -u "$G")
        ;;
    *)
        echo "unsupported platform $(uname -s)" >&2
        exit 1
        ;;
esac
LIBFILE=libarcadedb.$EXT # not LIB: the MSVC environment on Windows exports LIB (library search path)
sha256() { if command -v sha256sum > /dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }
export JAVA_HOME=$G PATH=$G/bin:$PATH
# -H:CompilationExpirationPeriod: seconds one method may compile before the build fails (default 300; a slow macOS runner passed it, #721).
# -H:+PrintAnalysisCallTree: the analysis reports (used_classes_*.txt), the JDK module list that gen_notices.py checks for notice coverage.
# GraalVM CE has no `--emit build-report` (Oracle GraalVM only). The call tree itself is big and is deleted after the copy below.
export NATIVE_IMAGE_OPTIONS="-J-Dfastops.mode=1 -J-Xmx$XMX -H:-VectorAPISupport -H:CompilationExpirationPeriod=900 -H:+PrintAnalysisCallTree -march=$MARCH${NI_EXTRA:+ $NI_EXTRA}"
cd "$WT/native"
rm -f "target/$LIBFILE" "$OUT/$LIBFILE" "$OUT/used_classes.txt"
rm -f target/reports/used_classes_*.txt reports/used_classes_*.txt
./mvnw -B --no-transfer-progress -f pom.xml -DskipTests -Darcadedb.version="$ENGINE" -Dgraalvm.version=25.6.5.1 -Dnative.opt=-O3 package > "$OUT/build.log" 2>&1
# Windows: the Maven plugin hands native-image its arguments in an @args file that it deletes at exit, so build.log has no
# "native-image -cp <classpath> --shared" line, which gen_notices.py reads. Append one: the glue jar plus the runtime classpath that
# dependency:build-classpath resolves with the same properties (checked on Linux: the same 59 jars as the logged classpath, plus the glue jar).
if [ "$EXT" = dll ]; then
    ./mvnw -B -q --no-transfer-progress -f pom.xml -Darcadedb.version="$ENGINE" -Dgraalvm.version=25.6.5.1 -DincludeScope=runtime \
        dependency:build-classpath -Dmdep.outputFile=target/runtime.cp >> "$OUT/build.log" 2>&1
    echo "native-image -cp target/arcadedb-native-lib-0.0.1.jar;$(tr -d '\r\n' < target/runtime.cp) --shared" >> "$OUT/build.log"
fi
# native-image.properties in the glue jar also carries JavaArgs = -Dsun.misc.unsafe.memory.access=allow for the builder's JVM (JEP 498: the image
# would print the sun.misc.Unsafe warning that jvector causes on every vector index reopen, into a database file on Windows). The build log does not
# show a JavaArgs line; tests/test_log_redirect.py is the gate that catches a lost one.
# the jvector force-inline filters (native-image.properties in the glue jar) must be picked up: the build output lists the option and its origin (Windows prints the path with backslashes)
grep -a -E -q 'PriorityForceInline. \(origin\(s\): .META-INF.native-image.org\.humemai.arcadedb-native-lib.native-image\.properties' "$OUT/build.log" ||
    {
        echo "-H:PriorityForceInline from native-image.properties is not in the build output: the jvector force-inline hints were not applied" >&2
        exit 1
    }
INLINE_LOG="PriorityForceInline picked up from native-image.properties ($(grep -a -c 'PriorityForceInline' "$OUT/build.log") log lines)"
cp "target/$LIBFILE" "$OUT/"
# The analysis report of the classes the image compiles (gen_notices.py maps them to JDK modules). Globs, not find: on Windows the
# MSVC environment can put System32's find.exe first. The report directory is next to the image (-H:Path) as far as known; fail loudly otherwise.
UC=
for f in target/reports/used_classes_*.txt reports/used_classes_*.txt; do
    if [ -f "$f" ]; then UC=$f; fi
done
if [ -z "$UC" ]; then
    echo "no used_classes_*.txt analysis report after the build (-H:+PrintAnalysisCallTree); found:" >&2
    target_listing=$(ls -R target 2> /dev/null || true)
    printf '%s\n' "$target_listing" | grep -i -E "report|used_" >&2 || true
    exit 1
fi
cp "$UC" "$OUT/used_classes.txt"
UC_LINES=$(wc -l < "$OUT/used_classes.txt")
RPT_DIR=$(dirname "$UC")
RPT_KB=$(du -sk "$RPT_DIR" | cut -f1)
rm -f "$RPT_DIR"/call_tree_* "$RPT_DIR"/used_methods_* "$RPT_DIR"/used_classes_* "$RPT_DIR"/used_packages_*
rmdir "$RPT_DIR" 2> /dev/null || true
REPORT_LOG="used_classes $((UC_LINES)) lines, analysis reports $RPT_KB KB before deletion"
LIBS=("$OUT/$LIBFILE")
# Highway (jvector's native library), found next to libarcadedb.so by the image (ARCADEDB_NATIVE_LIBDIR); Linux only: the jvector 4.0.2 jar
# carries libjvector-x86_64.so and libjvector-aarch64.so and nothing for macOS or Windows. The image uses it only when
# ARCADEDB_VECTOR_PROVIDER=native is set (the engine forces jvector's scalar provider in every image otherwise).
if [ "$EXT" = so ]; then
    case "$(uname -m)" in
        x86_64) JARCH=x86_64 ;;
        aarch64 | arm64) JARCH=aarch64 ;;
        *) JARCH= ;;
    esac
    if [ -n "$JARCH" ]; then
        # MAVEN_REPO_LOCAL: a Maven local repository outside $HOME/.m2 (point Maven at the same one, e.g. MAVEN_OPTS=-Dmaven.repo.local=...)
        JAR="${MAVEN_REPO_LOCAL:-$HOME/.m2/repository}/io/github/jbellis/jvector/4.0.2/jvector-4.0.2.jar"
        J=$(unzip -l "$JAR" | awk -v n="libjvector-$JARCH.so" 'index($4, n) {print $4}' | head -1)
        if [ -n "$J" ]; then unzip -p "$JAR" "$J" > "$OUT/libjvector-$JARCH.so"; else
            echo "libjvector-$JARCH.so is not in the jvector 4.0.2 jar" >&2
            exit 1
        fi
        LIBS+=("$OUT/libjvector-$JARCH.so")
    fi
fi
sha256 "${LIBS[@]}" > "$OUT/sha256.txt"
echo "native image done: engine $ENGINE; march $MARCH; $INLINE_LOG; $REPORT_LOG; $(grep -a 'Finished generating' "$OUT/build.log")" | tee "$OUT/build.done"
