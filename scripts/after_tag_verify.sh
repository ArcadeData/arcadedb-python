#!/bin/bash
# After the tag push: verify the release end to end. Read-only against GitHub and PyPI (no writes).
# Ported from humemai/arcadedb-embedded-python#479 and adapted to .github/workflows/release-jvm.yml (the arcadedb-jvm release; the artifact it reads is release-dist).
# PACKAGE=native checks the native `arcadedb` release instead (release-native.yml, artifact native-release-dist).
#
# usage: [PACKAGE=jvm|native] after_tag_verify.sh <version> <previous-version|-> [<release-workflow-run-id>] [<expected-engine-jar-sha256> <expected-engine-buildNumber>]
# example: after_tag_verify.sh <VERSION> <PREVIOUS> <run-id>
# example: PACKAGE=native after_tag_verify.sh <VERSION> <PREVIOUS> <run-id>
#
# PACKAGE=native differs in four things: the distribution is `arcadedb`; the checked wheels are the artifact native-release-dist;
# the platform windows-x64 is required for a final release (A.B.C, A.B.C.postN) and optional for A.B.C.devN, as release-native.yml
# publishes it; and the smoke run asserts the native backend and that ENGINE_VERSION is the engine the tag is named after (no jar
# to check, so the last two arguments are not used).
#
# <previous-version> is the release whose PyPI file set this one must match in shape. Pass - when
# there is none (the first release of the distribution): the file set is then checked against
# the four platforms, one wheel (py3-none-<platform>) for each platform.
#
# Run it under bash (not zsh). Every step prints PASS or FAIL; the exit code is the number of FAILs.
# Set PIN=4-5 to pin the smoke runs to those cores. It downloads about 0.6 GB (the 4 checked wheels of the run and four from PyPI): TMPDIR or WORK should point at a disk, not a tmpfs. Needs: gh, curl, python3, sha256sum, uv.
set -uo pipefail
V="${1:?version}"
PREV="${2:?previous version}"
RUN="${3:-}"
ENG_SHA="${4:-}"
ENG_BUILD="${5:-}"
R=ArcadeData/arcadedb-python
PACKAGE="${PACKAGE:-jvm}"
case "$PACKAGE" in
    jvm)
        DIST=arcadedb-jvm
        ARTIFACT=release-dist
        WIN_OPTIONAL=0
        ;;
    native)
        DIST=arcadedb
        ARTIFACT=native-release-dist
        # a devN native release publishes Windows only when it passed; a final or post release requires it
        case "$V" in *.dev*) WIN_OPTIONAL=1 ;; *) WIN_OPTIONAL=0 ;; esac
        ;;
    *)
        printf 'PACKAGE must be jvm or native, got %s\n' "$PACKAGE" >&2
        exit 2
        ;;
esac
W="${WORK:-$(mktemp -d "${TMPDIR:-$HOME}/after-tag-XXXXXX")}"
FAILS=0
pass() { printf 'PASS  %s\n' "$*"; }
fail() {
    printf 'FAIL  %s\n' "$*"
    FAILS=$((FAILS + 1))
}
mkdir -p "$W"
printf 'work dir: %s\n' "$W"

# (a) the release workflow, and the publish JOB's own conclusion (not only the run's: read what the upload step did; release-jvm names the step "Publish to PyPI", release-native leaves it unnamed so GitHub shows "Run pypa/gh-action-pypi-publish@...")
if [ -n "$RUN" ]; then
    gh run view "$RUN" -R "$R" --json status,conclusion,headBranch,headSha,createdAt,updatedAt > "$W/run.json" 2>&1 || true
    python3 - "$W/run.json" "$V" << 'EOF' || FAILS=$((FAILS + 1))
import json,sys
d=json.load(open(sys.argv[1]))
ok = d.get("status")=="completed" and d.get("conclusion")=="success" and d.get("headBranch")==sys.argv[2]
print(("PASS" if ok else "FAIL"), " release run:", d.get("status"), d.get("conclusion"), "ref", d.get("headBranch"), "sha", (d.get("headSha") or "")[:12], d.get("createdAt"), "->", d.get("updatedAt"))
sys.exit(0 if ok else 1)
EOF
    gh api "repos/$R/actions/runs/$RUN/jobs" --paginate --jq '.jobs[] | select(.name|startswith("Publish")) | [.name,.status,.conclusion,(.steps|map(select(.name=="Publish to PyPI" or (.name|startswith("Run pypa/gh-action-pypi-publish"))))|.[0].conclusion)]|@tsv' > "$W/publish-job.tsv" 2>&1
    cat "$W/publish-job.tsv"
    if awk -F'\t' '$2=="completed" && $3=="success" && $4=="success"{ok=1} END{exit ok?0:1}' "$W/publish-job.tsv"; then pass "publish job and its 'Publish to PyPI' step both succeeded"; else fail "publish job or its upload step did not succeed"; fi
fi

# (b) PyPI file set against the previous release: the same files as the previous release with the new version (a previous release with one cpXY wheel for each Python counts as one py3-none wheel for each platform), each under 100 MB (decimal). With "-" as the previous version: one py3-none wheel for each platform
curl -fsS "https://pypi.org/pypi/$DIST/$V/json" -o "$W/pypi-new.json" || fail "PyPI has no $V yet"
if [ "$PREV" = "-" ]; then
    echo '{"urls": []}' > "$W/pypi-prev.json"
else
    curl -fsS "https://pypi.org/pypi/$DIST/$PREV/json" -o "$W/pypi-prev.json" || fail "cannot read PyPI $PREV"
fi
python3 - "$W/pypi-new.json" "$W/pypi-prev.json" "$V" "$PREV" "$WIN_OPTIONAL" << 'EOF' || FAILS=$((FAILS + 1))
import json,re,sys
new,prev,v,pv=json.load(open(sys.argv[1])),json.load(open(sys.argv[2])),sys.argv[3],sys.argv[4]
win_optional=sys.argv[5]=="1"  # native devN: windows-x64 is published only when it passed
# Releases up to 26.11.1.dev0 had one cpXY-cpXY wheel for each Python and platform; since then the wheel is py3-none-<platform>,
# one for each platform. Read the previous file set in the new shape, so the Pythons a release drops or adds change no file.
want={re.sub(r"-cp3\d+-cp3\d+-","-py3-none-",u["filename"]).replace(pv,v) for u in prev["urls"]}
have={u["filename"]:u for u in new["urls"]}
gaps=0
if pv=="-":
    # No release to compare with: one py3-none wheel for each platform, as release-jvm.yml counts them.
    plats=[r"manylinux.*x86_64",r"manylinux.*aarch64",r"macosx.*arm64",r"win_amd64"]
    for plat in plats:
        hits=[f for f in have if re.search(r"-py3-none-",f) and re.search(plat,f)]
        want.update(hits)
        if len(hits)==0 and plat=="win_amd64" and win_optional:
            print("NOTE no windows wheel (optional for a native devN release)"); continue
        if len(hits)!=1:
            print("EXPECTED one wheel on %s, got %d"%(plat,len(hits))); gaps+=1
missing=sorted(want-set(have)); extra=sorted(set(have)-want)
if win_optional:
    skipped=[m for m in missing if "win_amd64" in m]
    for m in skipped: print("NOTE optional windows wheel not on PyPI:",m)
    missing=[m for m in missing if m not in skipped]
print("files on PyPI for %s: %d (previous release had %d)"%(v,len(have),len(prev["urls"])))
for m in missing: print("MISSING",m)
for e in extra: print("EXTRA  ",e)
big=[f for f,u in have.items() if u["size"]>=100_000_000]
yanked=[f for f,u in have.items() if u["yanked"]]
for f,u in sorted(have.items()): print("  %-62s %9.2f MB  %s"%(f,u["size"]/1e6,u["digests"]["sha256"][:16]))
ok=not missing and not extra and not gaps and not big and not yanked and new["info"]["version"]==v
print(("PASS" if ok else "FAIL"),"file set as expected (previous release, or pyproject.toml without one), all under 100 MB, none yanked")
sys.exit(0 if ok else 1)
EOF

# (c) sha256 of every file on PyPI against the checked wheels the workflow's verify job uploaded and the publish job sent
if [ -n "$RUN" ] && [ -s "$W/pypi-new.json" ]; then
    got=
    for _ in 1 2 3; do
        rm -rf "$W/artifacts" && mkdir -p "$W/artifacts"
        if gh run download "$RUN" -R "$R" -n "$ARTIFACT" -D "$W/artifacts" > /dev/null 2> "$W/download.err"; then
            got=1
            break
        fi
    done
    [ -n "$got" ] || fail "could not download the $ARTIFACT artifact of run $RUN in 3 tries (retention is 7 days): $(tail -n 1 "$W/download.err")"
    python3 - "$W/pypi-new.json" "$W/artifacts" << 'EOF' || FAILS=$((FAILS + 1))
import json,sys,hashlib,pathlib
d=json.load(open(sys.argv[1])); art={}
for p in pathlib.Path(sys.argv[2]).rglob("*.whl"):
    art[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
bad=0
for u in d["urls"]:
    a=art.get(u["filename"])
    if a is None: print("NO ARTIFACT for",u["filename"]); bad+=1
    elif a!=u["digests"]["sha256"]: print("SHA MISMATCH",u["filename"]); bad+=1
print(("PASS" if not bad else "FAIL"),"%d PyPI files compared with %d workflow artifacts"%(len(d["urls"]),len(art)))
sys.exit(1 if bad else 0)
EOF
fi

# (d) every platform has a wheel on PyPI that downloads and matches the sha256 PyPI lists for it, and a fresh environment installs and works (3.12 and 3.14)
# uv has no `download` command, and `uv pip` is not used here: the wheel of each platform is picked from the PyPI JSON read in (b) and fetched with curl.
# The install of the release on the host platform is exercised by the uv run smoke below.
for plat in 'manylinux.*x86_64' 'manylinux.*aarch64' 'macosx.*arm64' 'win_amd64'; do
    pick=$(
        python3 - "$W/pypi-new.json" "$plat" << 'EOF'
import json,re,sys
hits=[u for u in json.load(open(sys.argv[1]))["urls"] if re.search(r"-py3-none-",u["filename"]) and re.search(sys.argv[2],u["filename"])]
if len(hits)==1: print(hits[0]["url"], hits[0]["digests"]["sha256"], hits[0]["filename"])
EOF
    )
    read -r url sha name <<< "$pick"
    if [ -z "${url:-}" ]; then
        if [ "$plat" = 'win_amd64' ] && [ "$WIN_OPTIONAL" = 1 ]; then
            printf 'SKIP  no windows wheel on PyPI (optional for a native devN release)\n'
        else
            fail "no single wheel for $plat on PyPI"
        fi
        continue
    fi
    mkdir -p "$W/dl"
    if curl -fsSL --retry 3 -o "$W/dl/$name" "$url" > "$W/dl-$name.log" 2>&1 && [ "$(sha256sum "$W/dl/$name" | cut -d' ' -f1)" = "$sha" ]; then pass "download $name ($plat), sha256 matches PyPI"; else fail "download $name ($plat): $(tail -1 "$W/dl-$name.log")"; fi
done
for py in 3.12 3.14; do
    [ -n "${SKIP_SMOKE:-}" ] && {
        printf "SKIP  smoke on Python %s (SKIP_SMOKE set)\n" "$py"
        continue
    }
    # A throwaway `uv run` environment with the PyPI release; the fresh cache directory makes the
    # install download from PyPI (what `--no-cache` did), and the smoke run below reuses it.
    UVRUN=(uv run --no-project --cache-dir "$W/uv-cache-$py" --python "$py" --with "$DIST==$V")
    "${UVRUN[@]}" python -c "import arcadedb" > "$W/install-$py.log" 2>&1 || {
        fail "uv run --with $DIST==$V on $py: $(tail -1 "$W/install-$py.log")"
        continue
    }
    if [ "$PACKAGE" = native ]; then
        cat > "$W/smoke-native.py" << 'EOF'
import os, re, tempfile
import arcadedb as adb
assert adb.__version__ == os.environ["V"], adb.__version__
assert adb.__backend__ == "native", adb.__backend__
# A native wheel links the engine release its tag is named after: A.B.C for A.B.C and A.B.C.postN; a devN links DEV_ENGINE (any release).
engine = re.sub(r"\.post[0-9]+$", "", os.environ["V"])
if ".dev" not in engine: assert adb.ENGINE_VERSION == engine, (adb.ENGINE_VERSION, engine)
print("engine", adb.ENGINE_VERSION, "backend", adb.__backend__)
with tempfile.TemporaryDirectory() as d:
    with adb.create_database(os.path.join(d, "smoke")) as db:
        db.command("sql", "CREATE VERTEX TYPE P")
        with db.transaction():
            db.command("sql", "CREATE VERTEX P SET name = 'Ada'")
        assert db.query("sql", "SELECT name FROM P").to_list()[0]["name"] == "Ada"
        assert db.query("opencypher", "MATCH (n:P) RETURN n.name AS name").to_list()[0]["name"] == "Ada"
print("SMOKE OK", adb.__version__)
EOF
        SMOKE="$W/smoke-native.py"
    else
        cat > "$W/smoke-jvm.py" << 'EOF'
import hashlib, os, pathlib, re, tempfile, zipfile
import arcadedb as adb
assert adb.__version__ == os.environ["V"], adb.__version__
jars = pathlib.Path(adb.__file__).parent / "jars"
eng = sorted(jars.glob("arcadedb-engine-*.jar"))
# The engine jar is named after the engine, not the wheel: a Python-only hotfix X.Y.Z.postN ships the
# X.Y.Z jar, and a snapshot build X.Y.Z.devN ships the X.Y.Z-SNAPSHOT jar (docs, Release page).
engine = re.sub(r"\.dev[0-9]+$", "-SNAPSHOT", re.sub(r"\.post[0-9]+$", "", os.environ["V"]))
assert len(eng) == 1 and eng[0].name == "arcadedb-engine-%s.jar" % engine, eng
sha = hashlib.sha256(eng[0].read_bytes()).hexdigest()
props = zipfile.ZipFile(eng[0]).read("com/arcadedb/arcadedb.properties").decode()
build = [l.split("=", 1)[1].strip() for l in props.splitlines() if l.startswith("buildNumber")][0]
print("engine jar", eng[0].name, sha, "buildNumber", build)
if os.environ["ENG_SHA"]: assert sha == os.environ["ENG_SHA"], "engine jar is not the official one"
if os.environ["ENG_BUILD"]: assert build == os.environ["ENG_BUILD"], "buildNumber differs"
with tempfile.TemporaryDirectory() as d:
    with adb.create_database(os.path.join(d, "smoke"), jvm_kwargs={"heap_size": "1g"}) as db:
        db.command("sql", "CREATE VERTEX TYPE P")
        with db.transaction():
            db.command("sql", "CREATE VERTEX P SET name = 'Ada'")
        assert db.query("sql", "SELECT name FROM P").to_list()[0]["name"] == "Ada"
        assert db.query("opencypher", "MATCH (n:P) RETURN n.name AS name").to_list()[0]["name"] == "Ada"
print("SMOKE OK", adb.__version__)
EOF
        SMOKE="$W/smoke-jvm.py"
    fi
    smoke_rc=0
    ENG_SHA="$ENG_SHA" ENG_BUILD="$ENG_BUILD" V="$V" ${PIN:+taskset -c "$PIN"} "${UVRUN[@]}" python -I "$SMOKE" > "$W/smoke-$py.log" 2>&1 || smoke_rc=$?
    if [ "${smoke_rc:-0}" -eq 0 ] && grep -q 'SMOKE OK' "$W/smoke-$py.log"; then
        pass "fresh environment Python $py: install, import, SQL, openCypher, engine ($PACKAGE)"
        grep -E '^engine' "$W/smoke-$py.log"
    else
        fail "smoke on Python $py (see $W/smoke-$py.log)"
        tail -3 "$W/smoke-$py.log"
    fi
done

# There is no docs step: the Antora component is unversioned and builds in ArcadeData/arcadedb-docs, so a release changes no docs URL to check.

printf '\n%d FAIL(s)\n' "$FAILS"
exit "$FAILS"
