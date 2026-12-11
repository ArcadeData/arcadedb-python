"""
ArcadeDB Python Bindings - JVM Management

Handles JVM initialization and JAR file management.
"""

import functools
import glob
import os
import platform
import shlex
import shutil
import signal
import sys
import threading
import zipfile
from pathlib import Path
from typing import Iterable, Optional, Union

import jpype
import jpype.imports

from . import aot as _aot
from ._logdir import console_enabled as _console_enabled
from ._logdir import default_log_dir as _default_log_dir
from ._logdir import logging_config_name as _logging_config_name
from ._logdir import stdio_log_path as _stdio_log_path
from ._logdir import usable_log_dir as _usable_log_dir
from ._logdir import write_logging_config as _write_logging_config
from ._logging import get_logger
from .exceptions import ArcadeDBError

_LOGGER = get_logger(__name__)

_JVM_CONFIG = None
# One start at a time: JPype's startJVM is not safe to call twice at once, and a free-threaded CPython (no GIL) lets
# threads whose first call is create_database() or open_database() reach it together. The thread that loses the race
# waits here, then takes the "JVM already started" branch of start_jvm().
_START_LOCK = threading.RLock()
# Default heap when neither heap_size nor a user flag sets one: this share of the
# RAM the JVM sees (the container limit inside a container, the machine's RAM
# otherwise). Chosen from memory probes.
_DEFAULT_MAX_RAM_PERCENTAGE = 50
# Flags that already fix the maximum heap; the default is added only without them.
_MAX_HEAP_FLAG_PREFIXES = (
    "-Xmx",
    "-XX:MaxRAMPercentage=",
    "-XX:MaxRAMFraction=",
    "-XX:MaxRAM=",
    "-XX:MaxHeapSize=",
)
_JVM_INTERRUPT = None  # the `interrupt` the running JVM was started with
_LOG_DIR_USED = None  # the log directory the running JVM was started with

# Windows on x86-64 with AVX-512 on the affected build line (ArcadeData/arcadedb-python#352). The likely cause (JDK-8365196):
# Windows loses AVX-512 register state when a thread resumes after a JVM pause, so C2 code reads a zeroed reference and the
# process dies in jvector's VamanaDiversityProvider.isDiverse. These two flags keep HotSpot off the state that is lost.
# Remove this default when a Windows update that fixes the bug is confirmed.
WINDOWS_AVX512_ENV = "ARCADEDB_WINDOWS_AVX512_WORKAROUND"
_WINDOWS_AVX512_FLAGS = ("-XX:UseAVX=2", "-XX:MaxVectorSize=16")
# 26100 is Windows 11 24H2 and Windows Server 2025. Windows 11 25H2 is an enablement package on the same files that
# reports build 26200.
_WINDOWS_AVX512_BUILDS = (26100, 26200)
_PF_AVX512F_INSTRUCTIONS_AVAILABLE = 41  # argument of IsProcessorFeaturePresent

_ENGINE_LOG_RESOURCE = "arcadedb-log.properties"


def _project_dir() -> Path:
    return Path(__file__).resolve().parent.parents[1]


def _extract_runtime_resource(resource_name: str) -> Path:
    """Locate a packaged runtime resource (``jars`` or ``jre``).

    An installed wheel ships the resource next to this file and returns
    immediately. Running from a source checkout, it does not exist there, so it
    is extracted from the most recently built wheel in ``dist/`` into
    ``.runtime-cache/`` -- and that cache is the reason this function is
    careful.

    IT USED TO BE EXTRACTED ONCE AND TRUSTED FOREVER (2026-09-23). A cache
    extracted on 2026-06-04 from that day's 26.6.1 wheel was still being
    served three months later, beside a 26.10.1 wheel built that morning.
    Every source-tree run in between -- tests included -- executed against
    June's engine without the python bridge jar: strings came back as lists of
    characters, and twelve vector tests failed for reasons that had nothing to
    do with the code under test. Nothing said so; the only symptom was wrong
    answers.

    So the cache is now stamped with the wheel it came from (name, size and
    mtime) and re-extracted whenever that stamp no longer matches the wheel
    this call would pick.

    "Most recently built" is by modification time, NOT by filename. A reverse
    string sort ranks ``26.9.1`` above ``26.10.1`` because ``"9" > "1"``, so
    with both wheels in ``dist/`` it picked the older engine.
    """
    package_dir = Path(__file__).resolve().parent
    resource_dir = package_dir / resource_name
    if resource_dir.exists():
        return resource_dir

    project_dir = _project_dir()
    dist_dir = project_dir / "dist"
    wheels = sorted(
        dist_dir.glob("arcadedb_jvm-*.whl"),
        key=lambda p: p.stat().st_mtime_ns,
        reverse=True,
    )
    if not wheels:
        return resource_dir
    wheel = wheels[0]
    st = wheel.stat()
    stamp = f"{wheel.name} {st.st_size} {st.st_mtime_ns}"

    cache_root = project_dir / ".runtime-cache"
    extracted_root = cache_root / "arcadedb"
    extracted_resource_dir = extracted_root / resource_name
    stamp_file = cache_root / f".extracted-from-{resource_name}"

    if extracted_resource_dir.exists():
        try:
            if stamp_file.read_text(encoding="utf-8") == stamp:
                return extracted_resource_dir
        except OSError:
            pass  # no stamp: a cache from before stamping, which is exactly the stale case
        # NOT ignore_errors. A wipe that half-fails and is followed by an
        # extraction overlays the new wheel on the old one, and a classpath
        # carrying two engines is worse than an error.
        shutil.rmtree(extracted_resource_dir)
        stamp_file.unlink(missing_ok=True)

    cache_root.mkdir(parents=True, exist_ok=True)
    prefix = f"arcadedb/{resource_name}/"

    with zipfile.ZipFile(wheel) as wheel_zip:
        members = [name for name in wheel_zip.namelist() if name.startswith(prefix)]
        if not members:
            return resource_dir
        wheel_zip.extractall(cache_root, members)

    # Written only after a complete extraction, so an interrupted one is
    # retried on the next start rather than trusted.
    stamp_file.write_text(stamp, encoding="utf-8")
    return extracted_resource_dir


def get_jar_path() -> str:
    """Get the path to bundled JAR files."""
    jar_dir = _extract_runtime_resource("jars")
    return str(jar_dir)


_JAR_FINGERPRINT_CACHE = None

# JARs this project compiles, as opposed to the ArcadeDB engine JARs staged
# from the image. Excluded from engine_sha256 because they are built here and
# are not byte-reproducible: the PyPI 26.8.1 wheel and a local build of the
# same version differ in this JAR alone, at identical size.
_OUR_JARS = frozenset({"arcadedb-python-bridge.jar"})


def jar_fingerprint(per_jar: bool = False) -> dict:
    """Identify the engine this install actually carries.

    ``__version__`` is a *package* version. It says nothing about which JARs
    are in the wheel, and the two can disagree without any error: a wheel built
    from a locally patched Java tree still reports the released version number
    while carrying a different engine.

    That is not hypothetical. A local build of 26.8.1.dev-something shipped 59
    JARs instead of 64 and a bt-server-patched engine, and it was caught only
    because one packaging test happened to count JAR names. Benchmarks run
    against it would have recorded the released version string beside numbers
    the release cannot reproduce, which is how a fix gets credited to the wrong
    commit (see the false null on ArcadeDB #5388).

    So: hash what is actually on disk. Two installs agree iff this agrees.

        >>> import arcadedb as adb
        >>> adb.jar_fingerprint()["sha256"][:12]
        'a3f1c0d8b214'

    Benchmark harnesses should record ``sha256`` next to the engine version, so
    a results row proves which engine produced it rather than asserting it.

    Args:
        per_jar: also return the sorted (name, size, sha256) of every JAR, for
            diffing two installs that disagree.

    Two hashes, because they answer different questions.

    ``sha256`` covers every JAR: "is this the same build?" ``engine_sha256``
    excludes our own compiled shim: "is this the same ArcadeDB?"

    The distinction is measured, not defensive. Comparing the released 26.8.1
    wheel from PyPI against a local build of the same version: identical file
    size, identical JAR count, identical total JAR bytes, and a different
    ``sha256``. Diffing found 63 of 64 JARs byte-identical, with the only
    difference in ``arcadedb-python-bridge.jar`` at the *same* 10907 bytes.
    That JAR is compiled during the build, so it carries timestamps and is not
    reproducible; the 63 engine JARs come from the ArcadeDB image and are.

    So a bare ``sha256`` comparison would report "different engine" for two
    builds of the same engine, and anyone using it that way would stop
    believing it. Use ``engine_sha256`` to ask whether two installs are running
    the same ArcadeDB.

    Returns:
        ``{"count", "bytes", "sha256", "engine_sha256", "engine_count",
        "jar_dir"}``, plus ``"jars"`` when ``per_jar`` is set. Each hash covers
        the JAR names and contents it spans, so a renamed, added, removed or
        modified JAR all change it.
    """
    global _JAR_FINGERPRINT_CACHE
    if _JAR_FINGERPRINT_CACHE is not None and not per_jar:
        return dict(_JAR_FINGERPRINT_CACHE)

    import hashlib
    import os

    jar_dir = get_jar_path()
    names = sorted(n for n in os.listdir(jar_dir) if n.endswith(".jar"))
    combined = hashlib.sha256()
    engine = hashlib.sha256()
    total = 0
    engine_count = 0
    entries = []
    for name in names:
        path = os.path.join(jar_dir, name)
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        size = os.path.getsize(path)
        total += size
        # Name AND digest, so swapping two JARs' contents is not a collision.
        combined.update(name.encode())
        combined.update(h.digest())
        if name not in _OUR_JARS:
            engine.update(name.encode())
            engine.update(h.digest())
            engine_count += 1
        if per_jar:
            entries.append(
                {
                    "name": name,
                    "bytes": size,
                    "sha256": h.hexdigest(),
                    "engine": name not in _OUR_JARS,
                }
            )

    out = {
        "count": len(names),
        "bytes": total,
        "sha256": combined.hexdigest(),
        "engine_sha256": engine.hexdigest(),
        "engine_count": engine_count,
        "jar_dir": jar_dir,
    }
    _JAR_FINGERPRINT_CACHE = dict(out)
    if per_jar:
        out["jars"] = entries
    return out


def get_bundled_jre_lib_path() -> str:
    """
    Get the path to bundled JRE's JVM library.

    Returns:
        Path to the JVM library (platform-specific: jvm.dll, libjvm.dylib,
        or libjvm.so).

    Raises:
        ArcadeDBError: If the bundled JRE or JVM library is not found.
    """
    jre_dir = _extract_runtime_resource("jre")

    # Check if JRE directory exists
    if not jre_dir.exists():
        raise ArcadeDBError(
            f"Bundled JRE not found at {jre_dir}. "
            "The package may be corrupted or incomplete."
        )

    # Platform-specific JVM library paths
    system = platform.system()
    if system == "Windows":
        # Windows: bin/server/jvm.dll
        jvm_lib_path = jre_dir / "bin" / "server" / "jvm.dll"
    elif system == "Darwin":
        # macOS: lib/server/libjvm.dylib
        jvm_lib_path = jre_dir / "lib" / "server" / "libjvm.dylib"
    else:
        # Linux: lib/server/libjvm.so
        jvm_lib_path = jre_dir / "lib" / "server" / "libjvm.so"

    if not jvm_lib_path.exists():
        raise ArcadeDBError(
            f"JVM library not found at {jvm_lib_path}. "
            "The package may be corrupted or incomplete."
        )

    return str(jvm_lib_path)


def _serialized(function):
    @functools.wraps(function)
    def locked(*args, **kwargs):
        with _START_LOCK:
            return function(*args, **kwargs)

    return locked


@_serialized
def start_jvm(
    heap_size: Optional[str] = None,
    disable_xml_limits: bool = False,
    jvm_args: Optional[Union[Iterable[str], str]] = None,
    common_pool_parallelism: Optional[int] = None,
    interrupt: Optional[bool] = None,
    aot: Optional[bool] = None,
) -> None:
    """
    Start the JVM with ArcadeDB JARs if not already started.

    JVM Configuration (programmatic preferred):
    -------------------------------------------
    heap_size (optional)
        Max heap size (e.g. "8g", "4096m"). Defaults to None: the heap is then
        a share of the RAM the JVM sees (50 percent: -XX:MaxRAMPercentage=50),
        which is the container limit inside a container, so no sizing is
        needed. A value given here always wins: it replaces every -Xmx from
        jvm_args or the environment. With None, an -Xmx or other max-heap flag
        (-XX:MaxRAMPercentage=, -XX:MaxRAM=) given there is kept (the largest
        -Xmx wins if there are several), and the percentage is added only when
        none is given. ArcadeDB's page cache (arcadedb.maxPageRAM) is a quarter
        of the resolved heap unless you set it.

        Initial heap (-Xms): leave it unset in a Python process. The JVM then
        starts small (1/64 of RAM) and grows as needed; pinning -Xms equal to
        -Xmx commits the whole cap at start, with the Python side still to fit
        beside it. No -Xms and no -XX:InitialRAMPercentage is added here.
        Pinning is the usual practice for a dedicated ArcadeDB server outside
        Python. In containers, size with percentages and leave headroom for
        direct memory, metaspace and thread stacks. An -Xms larger than an
        explicit heap_size (or -Xmx) raises ValueError before the JVM starts,
        naming both values, because the JVM would otherwise end the process.
        With only a percentage as the maximum the check is skipped: the JVM
        raises the maximum to the -Xms value.

    disable_xml_limits (optional)
        Default False: the JDK's XML entity limits stay on, which is the safe
        setting for XML you did not write. If True, lifts them for the whole
        process (adds the jdk.xml.* flags) so SQL ``IMPORT DATABASE`` of a
        large XML file works. For ``Database.import_documents`` prefer its own
        ``disable_xml_limits=True``, which lifts them for that one call only.
        Earlier releases defaulted to True.

    jvm_args (optional)
        Additional JVM flags to pass through (e.g. "-XX:MaxDirectMemorySize=8g",
        "-Dfoo=bar"). Can be a space-separated string or an iterable of strings.
        Note: see heap_size for how an -Xmx here combines with it.

    common_pool_parallelism (optional)
        Sets `-Djava.util.concurrent.ForkJoinPool.common.parallelism=<count>`.
        Use this to make thread-cap settings explicit and reproducible from the
        calling Python code.

        Example:
            start_jvm(heap_size="8g", common_pool_parallelism=8)

    interrupt (optional)
        What Ctrl-C (SIGINT) does. The default, False, leaves it to Python: a
        KeyboardInterrupt is raised, so ``finally`` blocks, ``atexit`` hooks and
        the rollback of a ``with db.transaction():`` run. A Java call in
        progress (a slow query, a wait in the engine) is not interrupted: the
        KeyboardInterrupt arrives when it returns. SIGINT and SIGTERM are the
        process's own again after the JVM starts, as in a script without a
        JVM: a long blocking Python call (``time.sleep``, ``Lock.acquire``,
        ``queue.get``) is interrupted at once, and ``kill -TERM`` ends the
        process with status -15 without running Python cleanup.
        Pass True for JPype's script default, where the JVM handles SIGINT and
        ends the whole process at once with exit status 130, with no Python
        cleanup.

    JVM Configuration (environment):
    --------------------------------
    ARCADEDB_JVM_ARGS (optional)
        JVM arguments for memory and JVM-wide options (space-separated).
        Always read, and merged before jvm_args (so jvm_args come later on
        the command line); the package's own defaults are added only where
        neither sets them.

        Common options to set here (JVM-wide only):
            -Xmx<size> / -Xms<size>   Heap sizing (must be set before JVM start)
            -XX:MaxDirectMemorySize=<size>   Direct buffer cap
            -Djava.util.concurrent.ForkJoinPool.common.parallelism=<count>   Limit
                common pool threads if you want fewer threads for graph builds

        A large XML import may exceed the default JDK entity limits (a JAXP
        limit error). Prefer ``disable_xml_limits=True`` on
        ``Database.import_documents`` (one call) or on ``start_jvm`` (whole
        process); these flags do the same by hand and must be set BEFORE the
        JVM starts:
            -Djdk.xml.maxGeneralEntitySizeLimit=0
            -Djdk.xml.entityExpansionLimit=0
            -Djdk.xml.totalEntitySizeLimit=0

        Examples:
            # Production with 8GB heap
            start_jvm(heap_size="8g", jvm_args="-XX:MaxDirectMemorySize=8g")

            # Development/testing (smaller memory)
            start_jvm(heap_size="2g")

            # Another share of RAM instead of a fixed size
            start_jvm(jvm_args="-XX:MaxRAMPercentage=70")

            # Explicit thread cap for reproducible benchmarks
            start_jvm(heap_size="8g", common_pool_parallelism=8)

    aot (optional)
        The JDK AOT cache (Project Leyden): a per-user cache of loaded
        and linked classes that makes later starts faster. ``None`` (the default)
        follows ``ARCADEDB_AOT`` (``0`` = off), which is on when unset; ``True``
        and ``False`` override it. The first process trains the cache and the JVM
        writes it when that process exits normally. Any problem falls back to a
        normal start with one warning line. Ignored when the JVM is already started or when ``jvm_args``
        carry their own ``-XX:AOT*`` or ``-Xshare`` flags.

    ARCADEDB_AOT (optional)
        ``0`` turns the AOT cache off (see ``aot``). ``ARCADEDB_AOT_CACHE=<file>``
        names the cache file; default: a file keyed by package version, JRE and
        jars in the per-user cache directory (Linux ``$XDG_CACHE_HOME/arcadedb/aot``
        or ``~/.cache/arcadedb/aot``).

    ARCADEDB_LOG_DIR (optional)
        Directory for the engine log (arcadedb.log.*), the JVM crash log and the
        generated logging.properties. Default: a per-user state directory,
        never the working directory (Linux ``$XDG_STATE_HOME`` or
        ``~/.local/state``, macOS ``~/Library/Logs``, Windows ``%LOCALAPPDATA%``,
        then ``arcadedb/log``). A ``-Darcadedb.server.logsDirectory=`` or
        ``-Djava.util.logging.config.file=`` in ``jvm_args`` wins over it.

    ARCADEDB_LOG_CONSOLE (optional)
        ``1`` also logs to the console (stdout/stderr), ``0`` logs to the file
        only. Default: on, except on Windows, where a host that redirects fd 1
        or 2 after the JVM started (pytest capture, a service) leaves the JVM
        writing console lines to a handle that a database file can reuse.
        With the console off, Java's ``System.out`` and ``System.err`` (a library
        that prints) and the runtime's own warnings (``System.initialErr``) also
        append to ``arcadedb-stdio.log`` in the log directory, for the same reason; the
        runtime's start-up warning, printed while the JVM is created, still goes
        to the process's stderr. With ``1`` on Windows, that risk stays: do not
        redirect fd 1 or 2 after the first database is opened.
        Needs to be set before the first JVM start. A
        ``-Djava.util.logging.config.file=`` in ``jvm_args`` replaces the
        logging config, not the stream redirect.

    ARCADEDB_JVM_ERROR_FILE (optional)
        Path for JVM crash logs (default: ``hs_err_pid%p.log`` in the log
        directory above). ``-XX:ErrorFile=`` in ``jvm_args`` wins over it.

    ARCADEDB_WINDOWS_AVX512_WORKAROUND (optional)
        On Windows on x86-64 with AVX-512, build 26100 or 26200 (Windows 11
        24H2 and 25H2, Windows Server 2025), the JVM starts with
        ``-XX:UseAVX=2 -XX:MaxVectorSize=16`` and one warning says so. It
        mitigates a JVM crash in vector index code; vector index builds are
        slower. ``0`` (or ``false``, ``no``, ``off``) turns the default off.
        Neither flag is added when ``-XX:UseAVX`` or ``-XX:MaxVectorSize`` is
        in ``jvm_args``, ``ARCADEDB_JVM_ARGS``, ``JAVA_TOOL_OPTIONS`` or
        ``_JAVA_OPTIONS``.

    Note: JVM options must be set BEFORE the first JVM start, as the JVM
          can only be configured once per Python process.
    """
    global _JVM_CONFIG, _JVM_INTERRUPT, _LOG_DIR_USED
    if jpype.isJVMStarted():
        candidate_args = tuple(
            _build_jvm_args(
                heap_size=heap_size,
                disable_xml_limits=disable_xml_limits,
                jvm_args=jvm_args,
                common_pool_parallelism=common_pool_parallelism,
                log_dir=_LOG_DIR_USED,
            )
        )
        has_overrides = (
            jvm_args is not None
            or (heap_size is not None)
            or (disable_xml_limits is not False)
            or (common_pool_parallelism is not None)
        )
        if (
            interrupt is not None
            and _JVM_INTERRUPT is not None
            and interrupt != _JVM_INTERRUPT
        ):
            raise ArcadeDBError(
                "JVM is already started with a different interrupt setting. "
                "Pass interrupt to the first start_jvm() call."
            )
        if not has_overrides:
            # No explicit configuration requested: join the running JVM
            # (e.g. open_database() after create_database(jvm_kwargs=...)).
            if _JVM_CONFIG is None:
                _JVM_CONFIG = candidate_args
            return

        if _JVM_CONFIG is not None and candidate_args == _JVM_CONFIG:
            return
        raise ArcadeDBError(
            "JVM is already started with different settings. Configure JVM "
            "args/heap before the first database or server creation."
        )

    jar_path = get_jar_path()
    jar_files = glob.glob(os.path.join(jar_path, "*.jar"))

    if not jar_files:
        raise ArcadeDBError(
            f"No JAR files found in {jar_path}. "
            "The package may be corrupted or incomplete."
        )

    classpath = os.pathsep.join(jar_files)

    # Get bundled JRE's JVM library path
    jvm_path = get_bundled_jre_lib_path()

    log_dir = _prepare_log_dir(_default_log_dir(), jar_files)

    jvm_args = _build_jvm_args(
        heap_size=heap_size,
        disable_xml_limits=disable_xml_limits,
        jvm_args=jvm_args,
        common_pool_parallelism=common_pool_parallelism,
        log_dir=log_dir,
        announce=True,
    )
    _check_initial_heap(jvm_args)
    aot_flags = _aot_flags(aot, jvm_args, classpath)

    try:
        # Always use bundled JRE
        # JPype's own default is `not interactive()`: in a script the JVM then
        # handles SIGINT and ends the process with status 130, bypassing Python's
        # signal handler, KeyboardInterrupt, `finally` and `atexit` (#118).
        _JVM_INTERRUPT = bool(interrupt)
        try:
            jpype.startJVM(
                jvm_path,
                *jvm_args,
                *aot_flags,
                classpath=classpath,
                interrupt=_JVM_INTERRUPT,
            )
        except Exception:
            # A JVM cannot be created twice in one process (JPype cannot retry
            # after a failed start), so there is no fallback here: free the
            # training lock and report as usual. The flags are only added for a
            # JRE that supports them, so this is not expected.
            _aot.release_training(aot_flags)
            raise
        # AOT flags stay out of the recorded config: they differ per process
        # (training file name) and must not make a later start_jvm() look changed.
        _JVM_CONFIG = tuple(jvm_args)
        _LOG_DIR_USED = log_dir
    except Exception as e:
        raise ArcadeDBError(f"Failed to start JVM: {e}") from e

    _redirect_java_stdio(log_dir)

    if not _JVM_INTERRUPT:
        _restore_python_signal_handlers()

    # Registered AFTER JPype's own atexit hook so it runs BEFORE it (atexit
    # is LIFO): close any Database left open. Engine >= 850ce7c37 (#5418)
    # also daemonizes its background threads and installs its own JVM
    # shutdown hook, so this is defense-in-depth for older jars and for
    # deterministic teardown before JPype detaches.
    import atexit

    atexit.register(_close_active_databases)

    if sys.platform == "win32":
        # HotSpot handles SEH access violations internally (safepoint polls,
        # implicit null checks), but any enabled Python faulthandler prints
        # them as fake "Windows fatal exception" dumps. Disabling at
        # configure time is not enough: tools (e.g. pytest's faulthandler
        # plugin) may re-enable it before the JVM starts, so disable at the
        # last reliable point, right after JVM start.
        import faulthandler

        faulthandler.disable()


def _redirect_java_stdio(log_dir: Path) -> None:
    """With the console off, point ``System.out`` and ``System.err`` at a file the library owns.

    On Windows the runtime caches the OS handle of stdout and stderr when it starts. A host that later redirects fd 1 or 2 (pytest's
    fd capture, a service, an embedding application) closes that handle, a database page file opened afterwards can get the same
    handle value, and the next ``System.out`` or ``System.err`` write lands in the page file (the JVM twin of the native bug that
    ``ARCADEDB_LOG_CONSOLE`` fixed for the engine's own console log). Removing the console log handler does not cover every writer:
    a library that prints, ``printStackTrace()``, and the runtime's own warnings. ``System.setOut`` and ``System.setErr`` reach the
    first two; the runtime prints its own warnings (the JEP 498 warning for ``sun.misc.Unsafe``, which jvector triggers when it
    unmaps a graph file on the first reopen of a vector index; the JEP 472 warning for restricted methods) to ``System.initialErr``,
    a copy of the stream over the cached stderr handle that it keeps for exactly that purpose, so that is replaced too. A
    ``PrintStream`` on a file opened here has no cached handle, whatever the host does with fd 1 and 2.

    Only with the console off, which is the default on Windows only: on Linux and macOS the runtime writes to fd 1 and 2 by number
    and follows a redirect, so the default there is unchanged. ``ARCADEDB_LOG_CONSOLE=1`` on Windows keeps the runtime's own
    streams (the risk stays; see the option's text in :func:`start_jvm`). The text the runtime prints while the JVM is created comes
    before this runs and still goes to the process's stderr.
    """
    if _console_enabled():
        return
    path = _stdio_log_path(log_dir)
    try:
        system = jpype.JClass("java.lang.System")
        stream = jpype.JClass("java.io.PrintStream")(
            jpype.JClass("java.io.FileOutputStream")(str(path), True), True, "UTF-8"
        )
        system.setOut(stream)
        system.setErr(stream)
    except (
        Exception
    ) as exc:  # the console stays as it was; never stop the start for a log file
        _LOGGER.warning(
            "Cannot send the Java stdout and stderr to %s (%s); they keep the process's own streams",
            path,
            exc,
        )
        return
    try:
        # setErr does not reach the runtime's own warnings: they are printed to System.initialErr, the stream that the runtime made
        # over the cached stderr handle before any application code ran (the JEP 498 warning for sun.misc.Unsafe, which jvector
        # prints on the first reopen of a vector index; the JEP 472 warning for restricted methods). It is a plain static field of
        # java.lang.System, which --add-opens=java.base/java.lang (a default of this package) makes writable.
        field = system.class_.getDeclaredField("initialErr")
        field.setAccessible(True)
        field.set(None, stream)
    except Exception as exc:  # the runtime's own warnings keep the cached handle
        _LOGGER.warning(
            "Cannot send the Java runtime's own warnings to %s (%s); they keep the process's own stderr",
            path,
            exc,
        )


def _aot_flags(aot: Optional[bool], jvm_args: list, classpath: str) -> list:
    """AOT cache flags for this start; empty when turned off, unsupported or on any error (one warning)."""
    if not _aot.enabled(aot):
        return []
    try:
        from . import __version__

        return _aot.jvm_flags_for(
            jvm_args,
            _extract_runtime_resource("jre"),
            classpath,
            __version__,
            jar_fingerprint()["sha256"],
        )
    except Exception as exc:  # noqa: BLE001 - an optimisation must never fail a start
        _LOGGER.warning(
            "AOT cache skipped, starting without it (ARCADEDB_AOT=0 turns it off): %s: %s",
            type(exc).__name__,
            exc,
        )
        return []


def _restore_python_signal_handlers() -> None:
    """Give SIGINT and SIGTERM back to Python after JPype took them (``interrupt=False``).

    JPype installs ``sun.misc.Signal`` handlers for both signals while it starts the JVM, which
    replaces the handlers Python had registered with the operating system. A SIGINT is then
    delivered to the JVM, which tells Python from its signal-dispatcher thread
    (``PyErr_SetInterruptEx``). That sets the "interrupt pending" flag but wakes nobody: the main
    thread, blocked in a long ``time.sleep()``, ``Lock.acquire()``, ``queue.get()`` or
    ``Thread.join()``, got EINTR before the flag was set, went back to sleep, and raises the
    ``KeyboardInterrupt`` only when the call ends (observed: a process with an open transaction
    that did not exit for the whole 30 s or 120 s of the sleep; 20 of 20 on the JVM wheel, never
    on the native one). A SIGTERM with no Python handler crashed the process with exit status -6
    (jpype-project/jpype#1497). The same JPype handler also interrupts the Java thread first,
    which is the race of jpype-project/jpype#1496.

    Registering the handler Python already has again puts the operating-system disposition back
    (``signal.signal`` calls ``sigaction``), so SIGINT raises ``KeyboardInterrupt`` in the main
    thread exactly as in a process without a JVM and SIGTERM ends the process with status -15.
    A Java call in progress is then not interrupted by Ctrl-C: the ``KeyboardInterrupt`` arrives
    when it returns. Only the main thread may do this; elsewhere it is skipped.
    """
    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            current = signal.getsignal(signum)
            if current is not None:  # None: set by C code, nothing Python can restore
                signal.signal(signum, current)
        except (ValueError, OSError):  # not the main thread / not settable
            _LOGGER.debug("could not restore the Python handler for signal %s", signum)


def _close_active_databases():
    """Close every Database still open so JVM shutdown cannot block."""
    if not jpype.isJVMStarted():
        return
    try:
        factory = jpype.JClass("com.arcadedb.database.DatabaseFactory")
        for db in list(factory.getActiveDatabaseInstances()):
            try:
                if db.isOpen():
                    db.close()
            except Exception:  # nosec B110 - best-effort cleanup at exit
                pass
    except Exception:  # nosec B110 - best-effort cleanup at exit
        pass


def _normalize_jvm_args(jvm_args: Optional[Union[Iterable[str], str]]) -> list[str]:
    if not jvm_args:
        return []
    if isinstance(jvm_args, str):
        return shlex.split(jvm_args)
    return list(jvm_args)


def _parse_memory_size(value: str) -> Optional[int]:
    """Parse a JVM memory size to bytes: k, m, g, t (case-insensitive), or bytes."""
    if not value:
        return None
    units = {"k": 1024, "m": 1024**2, "g": 1024**3, "t": 1024**4}
    try:
        unit = value[-1].lower()
        if unit in units:
            return int(float(value[:-1]) * units[unit])
        return int(value)
    except ValueError:
        return None


def _check_initial_heap(args: list[str]) -> None:
    """Refuse an -Xms larger than the maximum heap before the JVM starts.

    The JVM prints an error and ends the whole process for that mix, which a
    Python caller cannot catch. The maximum is known only when -Xmx (or
    -XX:MaxHeapSize=) is in the arguments. With only a percentage
    (-XX:MaxRAMPercentage=) the check is skipped: the JVM then raises the
    maximum to the -Xms value instead of aborting (measured), so nothing
    needs preventing.
    """
    initial = [a[4:] for a in args if a.startswith("-Xms")]
    maxima = [a[4:] for a in args if a.startswith("-Xmx")] or [
        a[len("-XX:MaxHeapSize=") :] for a in args if a.startswith("-XX:MaxHeapSize=")
    ]
    if not initial or not maxima:
        return
    xms_text, xmx_text = initial[-1], maxima[-1]
    xms, xmx = _parse_memory_size(xms_text), _parse_memory_size(xmx_text)
    if xms is not None and xmx is not None and xms > xmx:
        raise ValueError(
            f"-Xms{xms_text} is larger than the maximum heap ({xmx_text}); the "
            "JVM would refuse to start and end the process. Leave -Xms unset "
            "(the heap then grows as needed), or make it no larger than "
            "heap_size / -Xmx."
        )


def _dedupe_max_heap(args: list[str]) -> list[str]:
    """Deduplicate -Xmx args keeping the maximum value when possible."""
    heap_values = []
    for arg in args:
        if arg.startswith("-Xmx"):
            heap_values.append(arg[4:])

    if len(heap_values) <= 1:
        return args

    parsed = [(val, _parse_memory_size(val)) for val in heap_values]
    parsed_valid = [p for p in parsed if p[1] is not None]

    if parsed_valid:
        max_value = max(parsed_valid, key=lambda p: p[1])[0]
    else:
        # Fallback: keep the last -Xmx if parsing fails
        max_value = heap_values[-1]

    filtered = [arg for arg in args if not arg.startswith("-Xmx")]
    filtered.append(f"-Xmx{max_value}")
    return filtered


def _read_engine_log_properties(jar_files: Iterable[str]) -> Optional[str]:
    """Read the engine's bundled ``arcadedb-log.properties`` from its jar."""
    for jar in sorted(jar_files, key=lambda j: "engine" not in os.path.basename(j)):
        try:
            with zipfile.ZipFile(jar) as zf:
                return zf.read(_ENGINE_LOG_RESOURCE).decode("iso-8859-1")
        except (KeyError, OSError, zipfile.BadZipFile):
            continue
    return None


def _prepare_log_dir(log_dir: Path, jar_files: Iterable[str]) -> Path:
    """Create the log directory and write its logging.properties.

    Returns the directory to use: ``log_dir``, or a fresh directory under the
    system temp directory when ``log_dir`` cannot be created or written (a
    read-only home, for example), so that nothing is ever written to the
    working directory.
    """
    log_dir = _usable_log_dir(log_dir)
    engine_text = _read_engine_log_properties(jar_files)
    if engine_text is not None:
        _write_logging_config(log_dir, engine_text)
    return log_dir


def _windows_avx512_affected() -> bool:
    """Whether this host is Windows on x86-64, on an affected build, with a CPU that has AVX-512."""
    if sys.platform != "win32" or platform.machine().lower() not in ("amd64", "x86_64"):
        return False
    try:
        if sys.getwindowsversion().build not in _WINDOWS_AVX512_BUILDS:
            return False
        import ctypes

        present = ctypes.windll.kernel32.IsProcessorFeaturePresent
        return bool(present(_PF_AVX512F_INSTRUCTIONS_AVAILABLE))
    except (AttributeError, OSError) as exc:  # never fail a start over this check
        _LOGGER.debug("AVX-512 check skipped: %s: %s", type(exc).__name__, exc)
        return False


def _windows_avx512_flags(args: list[str]) -> list[str]:
    """The AVX-512 workaround flags to add to ``args``.

    None when ``ARCADEDB_WINDOWS_AVX512_WORKAROUND`` turns the default off, when the user chose ``-XX:UseAVX`` or
    ``-XX:MaxVectorSize`` (in ``args``, or in a variable that the JVM reads by itself), or when the host is not affected.
    """
    value = os.environ.get(WINDOWS_AVX512_ENV, "").strip().lower()
    if value in ("0", "false", "no", "off"):
        return []
    chosen = [
        *args,
        os.environ.get("JAVA_TOOL_OPTIONS", ""),
        os.environ.get("_JAVA_OPTIONS", ""),
    ]
    if any("-XX:UseAVX" in a or "-XX:MaxVectorSize" in a for a in chosen):
        return []
    if not _windows_avx512_affected():
        return []
    return list(_WINDOWS_AVX512_FLAGS)


def _build_jvm_args(
    heap_size: Optional[str],
    disable_xml_limits: bool,
    jvm_args: Optional[Union[Iterable[str], str]],
    common_pool_parallelism: Optional[int] = None,
    log_dir: Optional[Path] = None,
    announce: bool = False,
) -> list[str]:
    """Helper to construct JVM arguments from params, env vars, and defaults.

    ``announce`` is set for the arguments that really start the JVM: a default that changes performance is then logged.
    """
    if common_pool_parallelism is not None and common_pool_parallelism < 1:
        raise ArcadeDBError("common_pool_parallelism must be >= 1")

    # JVM arguments: start from env, then merge explicit args
    jvm_args_str = os.environ.get("ARCADEDB_JVM_ARGS")
    if jvm_args_str:
        merged_args = shlex.split(jvm_args_str)
    else:
        merged_args = []

    merged_args.extend(_normalize_jvm_args(jvm_args))

    if common_pool_parallelism is not None:
        merged_args = [
            arg
            for arg in merged_args
            if not arg.startswith(
                "-Djava.util.concurrent.ForkJoinPool.common.parallelism="
            )
        ]
        merged_args.append(
            "-Djava.util.concurrent.ForkJoinPool.common.parallelism="
            f"{common_pool_parallelism}"
        )

    # Optional XML import limits
    if disable_xml_limits:
        xml_args = [
            "-Djdk.xml.maxGeneralEntitySizeLimit=0",
            "-Djdk.xml.entityExpansionLimit=0",
            "-Djdk.xml.totalEntitySizeLimit=0",
        ]
        for arg in xml_args:
            if arg not in merged_args:
                merged_args.append(arg)

    # Merge mandatory defaults if missing from user arguments
    if not any(
        arg.startswith("--add-modules") and "jdk.incubator.vector" in arg
        for arg in merged_args
    ):
        merged_args.append("--add-modules=jdk.incubator.vector")

    if not any(arg.startswith("-Djava.awt.headless=") for arg in merged_args):
        merged_args.append("-Djava.awt.headless=true")

    if not any(arg.startswith("--enable-native-access") for arg in merged_args):
        merged_args.append("--enable-native-access=ALL-UNNAMED")

    # JEP 498 (JDK 24 and later): the first call of a sun.misc.Unsafe memory method prints a four-line warning to System.initialErr.
    # jvector causes it when it unmaps a graph file on the first reopen of a vector index, and a user cannot change jvector. "allow"
    # (the JEP 471 option) switches the warning off at its source; a value in jvm_args or ARCADEDB_JVM_ARGS wins. The native build sets
    # the same option when it builds the image (native/scripts/build-image.sh).
    if not any(
        arg.startswith("--sun-misc-unsafe-memory-access") for arg in merged_args
    ):
        merged_args.append("--sun-misc-unsafe-memory-access=allow")

    # Force UTF-8 regardless of OS locale to avoid silent encoding mismatches
    if not any(arg.startswith("-Dfile.encoding=") for arg in merged_args):
        merged_args.append("-Dfile.encoding=UTF8")

    # Reflection access required by ArcadeDB engine internals (same as server.sh)
    if not any("java.base/java.util.concurrent.atomic" in arg for arg in merged_args):
        merged_args.append(
            "--add-opens=java.base/java.util.concurrent.atomic=ALL-UNNAMED"
        )

    if not any("java.base/java.nio.channels.spi" in arg for arg in merged_args):
        merged_args.append("--add-opens=java.base/java.nio.channels.spi=ALL-UNNAMED")

    if not any("java.base/java.lang=" in arg for arg in merged_args):
        merged_args.append("--add-opens=java.base/java.lang=ALL-UNNAMED")

    # The wheel does not ship GraalJS (js-language, truffle, icu4j and regex are in
    # scripts/jar_exclusions.txt), so the polyglot engine would start with no
    # language to register and log "GraalPolyglotEngine: no languages found" at the
    # first SQL command. Off by default; pass -Darcadedb.polyglotEngineEnabled=true
    # in jvm_args or ARCADEDB_JVM_ARGS to turn it back on.
    if not any(
        arg.startswith("-Darcadedb.polyglotEngineEnabled=") for arg in merged_args
    ):
        merged_args.append("-Darcadedb.polyglotEngineEnabled=false")

    # Enable compact object headers (JDK 25+) to reduce heap footprint.
    # The bundled JRE's class-data-sharing archive is dumped with this flag (scripts/dump_cds_archive.sh, #313): the JVM ignores an
    # archive dumped with another setting of it, so a change here is a change there, and tests/test_jvm_cds.py fails when they differ.
    if not any("UseCompactObjectHeaders" in arg for arg in merged_args):
        merged_args.append("-XX:+UseCompactObjectHeaders")

    # Windows hosts with AVX-512 only (see WINDOWS_AVX512_ENV above).
    avx512_flags = _windows_avx512_flags(merged_args)
    if avx512_flags:
        merged_args.extend(avx512_flags)
        if announce:
            _LOGGER.warning(
                "Windows with AVX-512: starting the JVM with %s to avoid a known crash (ArcadeData/arcadedb-python#352); "
                "vector index builds are slower. Set %s=0 to turn this off.",
                " ".join(avx512_flags),
                WINDOWS_AVX512_ENV,
            )

    # Heap handling (single place):
    # - An explicit heap_size wins over every -Xmx from the environment or jvm_args.
    # - With heap_size None, a user's -Xmx (deduped to the largest) or other
    #   max-heap flag is kept, and a share of RAM is added only when there is none.
    if heap_size is not None:
        merged_args = [arg for arg in merged_args if not arg.startswith("-Xmx")]
        merged_args.append(f"-Xmx{heap_size}")
    elif not any(arg.startswith(_MAX_HEAP_FLAG_PREFIXES) for arg in merged_args):
        merged_args.append(f"-XX:MaxRAMPercentage={_DEFAULT_MAX_RAM_PERCENTAGE}")
    else:
        merged_args = _dedupe_max_heap(merged_args)

    # Logs and the crash log go to a per-user directory, never the working
    # directory. An argument the caller gave wins over each default.
    if log_dir is None:
        log_dir = _default_log_dir()
    log_dir_posix = log_dir.as_posix()
    if not any(
        arg.startswith("-Darcadedb.server.logsDirectory=") for arg in merged_args
    ):
        merged_args.append(f"-Darcadedb.server.logsDirectory={log_dir_posix}")
    if not any(
        arg.startswith("-Djava.util.logging.config.file=") for arg in merged_args
    ):
        merged_args.append(
            f"-Djava.util.logging.config.file={log_dir_posix}/{_logging_config_name()}"
        )

    # Configure JVM crash log location (hs_err_pid*.log files)
    if not any(arg.startswith("-XX:ErrorFile=") for arg in merged_args):
        error_file = os.environ.get("ARCADEDB_JVM_ERROR_FILE")
        if error_file:
            merged_args.append(f"-XX:ErrorFile={error_file}")
        else:
            merged_args.append(f"-XX:ErrorFile={log_dir_posix}/hs_err_pid%p.log")

    return merged_args


def shutdown_jvm() -> None:
    """Shutdown JVM if it was started by this module.

    JPype can raise RuntimeError when the JVM is already mid-shutdown or
    has been detached from the calling thread; in that case there is
    nothing left for us to do.
    """
    if jpype.isJVMStarted():
        _close_active_databases()
        try:
            jpype.shutdownJVM()
        except RuntimeError:
            return
