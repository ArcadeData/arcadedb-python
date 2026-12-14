"""ctypes loader and call layer for ``libarcadedb`` (native-image shared library)."""

import ctypes
import json
import os
import sys
import threading
from array import array
from pathlib import Path

from .. import _logdir
from .._lazy_numpy import lazy_numpy  # noqa: E402
from ..exceptions import ArcadeDBError

# None without numpy, else a stand-in that imports it on first use: `import arcadedb` does not pay for numpy (#477)
_np = lazy_numpy()

_LIB_NAMES = {
    "linux": "libarcadedb.so",
    "darwin": "libarcadedb.dylib",
    "win32": "libarcadedb.dll",
}

# ARCADEDB_NATIVE_BINARY=0 turns off the float32 side buffer for numpy float parameters (phase 6: on by default when the library has it)
BINARY_PARAMS = os.environ.get("ARCADEDB_NATIVE_BINARY", "1") != "0"

# phase 8 switches (each defaults on when the library has the entry point; 0 turns one off, for A/B runs in one image):
# ARCADEDB_NATIVE_CMD: commands go through arcadedb_n_cmd (cursor id back as a long: no reply text, no free, no JSON decode)
# ARCADEDB_NATIVE_CLOSE_BATCH: result sets closed by Python are closed 64 at a time in one crossing (0: one crossing each)
# ARCADEDB_NATIVE_FASTENC: positional parameters of plain scalars are encoded by the cached json encoder, no default hook
CMD_PATH = os.environ.get("ARCADEDB_NATIVE_CMD", "1") != "0"
CLOSE_BATCH = int(os.environ.get("ARCADEDB_NATIVE_CLOSE_BATCH", "64"))
FAST_ENCODE = os.environ.get("ARCADEDB_NATIVE_FASTENC", "1") != "0"
INSERT_ROWS = os.environ.get("ARCADEDB_NATIVE_INSERT_ROWS", "1") != "0"
# ARCADEDB_NATIVE_EXEC_MANY: the rows of an insert_many chunk that JSON text cannot carry unchanged go in one crossing (arcadedb_n_exec_many), not one call each
EXEC_MANY = os.environ.get("ARCADEDB_NATIVE_EXEC_MANY", "1") != "0"
# ARCADEDB_NATIVE_NEXT_BIN: the batches after the first read through arcadedb_n_next_bin, float arrays of 8 or more elements in a float32 tail (as flag 4 of arcadedb_n_exec does for the first batch), not as number text
NEXT_BIN = os.environ.get("ARCADEDB_NATIVE_NEXT_BIN", "1") != "0"
# ARCADEDB_NATIVE_TS_BIN: the numpy int and float columns (and an integer timestamp array) of append_samples cross by address in arcadedb_n_async_bin, not as .tolist() and JSON text
TS_BIN = os.environ.get("ARCADEDB_NATIVE_TS_BIN", "1") != "0"

# ARCADEDB_NATIVE_GB_BIN: the float32 vectors of a GraphBatch op (create_vertices rows, new_edges props) go through arcadedb_n_gb_bin in a float32 side buffer, not as number text
GB_BIN = os.environ.get("ARCADEDB_NATIVE_GB_BIN", "1") != "0"
# ARCADEDB_NATIVE_GB_COLP: the rows of a GraphBatch create_vertices chunk cross as columns by address (arcadedb_n_gb_colp, the layout of
# arcadedb_n_insert_colp) and the RIDs come back in an int64 buffer, not as JSON text both ways; a chunk the columns cannot carry keeps the JSON route
GB_COLP = os.environ.get("ARCADEDB_NATIVE_GB_COLP", "1") != "0"
# ARCADEDB_NATIVE_COLP_LISTS: insert_many sends ragged lists of ints and floats (the sparse-vector token and weight columns) in
# arcadedb_n_insert_colp as int32 offsets plus one buffer of elements (kinds I Q E R), not inside the JSON text of the chunk; 0 keeps them on
# the JSON path, as does a library without arcadedb_n_colp_lists, so one wheel can run both arms of a measurement
COLP_LISTS = os.environ.get("ARCADEDB_NATIVE_COLP_LISTS", "1") != "0"
# ARCADEDB_NATIVE_GB_COLP_MIN_ROWS: a create_vertices chunk of fewer rows than this takes the JSON route of 26.11.1.post3, whatever the columns could carry (0: no floor).
# The columnar entry has a fixed cost (a header, the column specs, the buffers) that a handful of rows does not repay: the laptop A/B of this change measured a single row
# 1.63 times slower than post3 and a batch of 100 rows faster. An untimed micro of create_vertices calls in one open graph batch (this change against post3, native, cores 14 and 15)
# measured slower for 1, 8, 16 and 32 rows (1.7x, 1.4x, 1.2x, 1.03x) and faster for 64 and 100 rows (0.90, 0.86): the crossover is near 40 rows, so 64 is above it and a chunk below
# 64 rows takes the post3 path and cannot be slower. 64 to 99 rows were measured in the micro only (not in the pre-registered A/B, which has sizes 1 and 100).
GB_COLP_MIN_ROWS = int(os.environ.get("ARCADEDB_NATIVE_GB_COLP_MIN_ROWS", "64"))

# ARCADEDB_NATIVE_VINDEX_BIN: the query vector of find_nearest_approximate crosses as a float32 array by address and the hits come back in one packed buffer (arcadedb_n_vindex_bin), not as a JSON list of numbers and a JSON list of [rid, score]
VINDEX_BIN = os.environ.get("ARCADEDB_NATIVE_VINDEX_BIN", "1") != "0"

# the directory the engine log, logging.properties and the crash files go to (None until the library is loaded)
LOG_DIR_USED = None

_lock = threading.Lock()
_lib = None
_isolate = None
_main_thread = None
_creator = None
_local = threading.local()


def library_path() -> Path:
    """``ARCADEDB_NATIVE_LIB`` if set, else the library next to this module."""
    env = os.environ.get("ARCADEDB_NATIVE_LIB")
    if env:
        return Path(env)
    name = _LIB_NAMES.get(sys.platform, "libarcadedb.so")
    return Path(__file__).with_name(name)


class _Thread:
    """The isolate thread of one Python thread; detached when the Python thread ends."""

    def __init__(self, handle, owned):
        self.handle = handle
        self.owned = owned

    def __del__(self):
        if self.owned and _lib is not None:
            try:
                _lib.graal_detach_thread(self.handle)
            except Exception:  # nosec B110 - interpreter shutdown
                pass


def _log_isolate_args(user_args, log_dir) -> list:
    """The isolate arguments that put the engine log in ``log_dir``; each one the user already gave is left out (theirs wins).

    The engine reads ``arcadedb.server.logsDirectory`` and ``java.util.logging.config.file`` when it first logs, and the log file it
    opens by default is ``./log/arcadedb.log`` in the working directory. An isolate argument is in place before any Java code runs.
    """
    posix = Path(log_dir).as_posix()
    args = []
    if not any(a.startswith("-Darcadedb.server.logsDirectory=") for a in user_args):
        args.append(f"-Darcadedb.server.logsDirectory={posix}")
    if not any(a.startswith("-Djava.util.logging.config.file=") for a in user_args):
        args.append(
            f"-Djava.util.logging.config.file={posix}/{_logdir.logging_config_name()}"
        )
    return args


# GraalVM's default heap limit is 80% of the memory it can see (the container limit when there is one). With the engine's off-heap
# memory on top, that let the kernel kill the process in a memory-limited container; 50% ran clean in the same cases, at the same speed.
HEAP_PERCENT = 50
_HEAP_ARGS = ("-Xmx", "-XX:MaximumHeapSizePercent=", "-XX:MaxRAM=")


def _default_vector_provider(libdir: Path, env) -> None:
    """Pick jvector's Highway kernels (ARCADEDB_VECTOR_PROVIDER=native) where the wheel ships their library, libjvector-<arch>.so next
    to the engine library (Linux x86-64 and aarch64). Measured in #153: faster index builds and queries at 768 and 1536 dimensions, the
    same build and slightly slower queries at 128, the same results. Without the library the engine keeps jvector's scalar provider.
    A value the user set wins; ARCADEDB_VECTOR_PROVIDER=default forces the scalar provider.
    """
    if not env.get("ARCADEDB_VECTOR_PROVIDER") and any(libdir.glob("libjvector-*.so")):
        env["ARCADEDB_VECTOR_PROVIDER"] = "native"


def _heap_isolate_args(user_args) -> list:
    """The isolate argument that limits the heap to ``HEAP_PERCENT`` of the memory; none when the user already sets the heap (theirs wins).

    ``-XX:MaxRAMPercentage`` is not accepted by the image (the isolate is not created, rc=22). ``-Xmx``, ``-XX:MaximumHeapSizePercent``
    and ``-XX:MaxRAM`` are, so any of them in ``user_args`` replaces the default.
    """
    if any(a.startswith(_HEAP_ARGS) for a in user_args):
        return []
    return [f"-XX:MaximumHeapSizePercent={HEAP_PERCENT}"]


def _prepare_logging(user_args) -> list:
    """Create the log directory, write its logging config and return the isolate arguments for it (see :func:`_log_isolate_args`)."""
    global LOG_DIR_USED
    log_dir = _logdir.usable_log_dir(_logdir.default_log_dir())
    _logdir.write_logging_config(log_dir, _logdir.NATIVE_ENGINE_LOG_PROPERTIES)
    LOG_DIR_USED = log_dir
    return _log_isolate_args(user_args, log_dir)


def _check_cpu() -> None:
    """An image built for x86-64-v3 (AVX2, BMI2, FMA) needs them: fail with a clear error instead of SIGILL on an older CPU."""
    if sys.platform != "linux" or os.environ.get("ARCADEDB_NATIVE_SKIP_CPU_CHECK"):
        return
    try:  # the arcadedb wheel (native build) records its image's -march; a source checkout uses a locally built (default v3) image
        from .._build_info import NATIVE_MARCH
    except ImportError:
        NATIVE_MARCH = "x86-64-v3"
    if NATIVE_MARCH == "compatibility":
        return  # baseline x86-64: runs on every x86-64 CPU
    import platform

    if platform.machine() not in ("x86_64", "AMD64"):
        return
    try:
        with open("/proc/cpuinfo") as f:
            flags = next((ln for ln in f if ln.startswith("flags")), "").split()
    except OSError:
        return
    missing = [x for x in ("avx2", "bmi2", "fma") if flags and x not in flags]
    if missing:
        raise ArcadeDBError(
            f"The native library needs an x86-64-v3 CPU (AVX2, BMI2, FMA); this CPU lacks {', '.join(missing)}. "
            "Use the arcadedb-jvm package instead, or set ARCADEDB_NATIVE_SKIP_CPU_CHECK=1 at your own risk."
        )


def _load():
    global _lib, _isolate, _main_thread, _creator
    with _lock:
        if _lib is not None:
            return _lib
        path = library_path()
        if not path.exists():
            raise ArcadeDBError(
                f"Native library not found at {path}. Build it from the native-spike workflow or set "
                "ARCADEDB_NATIVE_LIB."
            )
        _check_cpu()
        # jvector's Highway library (libjvector-<arch>.so) is looked for next to the engine library
        os.environ.setdefault("ARCADEDB_NATIVE_LIBDIR", str(path.resolve().parent))
        _default_vector_provider(path.resolve().parent, os.environ)
        lib = ctypes.CDLL(str(path))
        isolate = ctypes.c_void_p()
        thread = ctypes.c_void_p()
        lib.graal_create_isolate.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.graal_create_isolate.restype = ctypes.c_int
        # run-time image options for the isolate (e.g. "-XX:InitialCollectionPolicy=Adaptive -XX:MaximumYoungGenerationSizePercent=20")
        user_args = os.environ.get("ARCADEDB_NATIVE_ISOLATE_ARGS", "").split()
        # the heap limit and the log directory are always set (the log rule is the same as the JVM build's: nothing is written to the
        # working directory); an argument the user gave for either is left out
        iso_args = (
            user_args + _heap_isolate_args(user_args) + _prepare_logging(user_args)
        )

        class _Params(ctypes.Structure):
            _fields_ = [
                ("version", ctypes.c_int),
                ("reserved_address_space_size", ctypes.c_size_t),
                ("auxiliary_image_path", ctypes.c_char_p),
                ("auxiliary_image_reserved_space_size", ctypes.c_size_t),
                ("argc", ctypes.c_int),
                ("argv", ctypes.POINTER(ctypes.c_char_p)),
                ("pkey", ctypes.c_int),
                ("ignore_unrecognized_args", ctypes.c_char),
                ("_reserved_4", ctypes.c_char),
                ("_reserved_5", ctypes.c_char),
            ]

        argv = (ctypes.c_char_p * (len(iso_args) + 1))(
            b"arcadedb", *[a.encode() for a in iso_args]
        )
        params = _Params(version=5, argc=len(argv), argv=argv)
        lib.graal_create_isolate.argtypes[0] = ctypes.POINTER(_Params)
        rc = lib.graal_create_isolate(
            ctypes.byref(params),
            ctypes.byref(isolate),
            ctypes.byref(thread),
        )
        if rc != 0:
            raise ArcadeDBError(f"graal_create_isolate failed (rc={rc})")
        lib.graal_attach_thread.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.graal_attach_thread.restype = ctypes.c_int
        lib.graal_get_current_thread.argtypes = [ctypes.c_void_p]
        lib.graal_get_current_thread.restype = ctypes.c_void_p
        lib.graal_detach_thread.argtypes = [ctypes.c_void_p]
        lib.graal_detach_thread.restype = ctypes.c_int
        # One-letter ctypes aliases used in the sigs table below:
        # P = c_void_p (pointer), L = c_longlong (Java long, 64 bits everywhere;
        # C long is 32 bits on Windows), N = c_int (integer), S = c_char_p (string).
        P, L, N, S = ctypes.c_void_p, ctypes.c_longlong, ctypes.c_int, ctypes.c_char_p
        sigs = {
            "arcadedb_n_open": [P, S, N],
            "arcadedb_n_close": [P, L, N],
            "arcadedb_n_info": [P, L],
            "arcadedb_n_tx": [P, L, N],
            "arcadedb_n_exec": [P, L, N, S, S, S, N],
            "arcadedb_n_exec_bin": [P, L, N, S, S, S, N, S, L],
            "arcadedb_n_insert_cols": [P, L, S, S, S, L],
            "arcadedb_n_insert_colp": [P, L, S, S, P, N],
            "arcadedb_n_next": [P, L, N],
            "arcadedb_n_next_bin": [P, L, N],
            "arcadedb_n_next_col": [P, L, N, S, N],
            "arcadedb_n_rs_close": [P, L],
            "arcadedb_n_facets": [P, L],
            "arcadedb_n_count": [P, L],
            "arcadedb_n_cmd": [P, L, N, S, S, S, S, L, N],
            "arcadedb_n_last_error": [P],
            "arcadedb_n_rs_close_many": [P, P, N],
            "arcadedb_n_exec_many": [P, L, S, S, S],
            "arcadedb_n_insert_rows": [P, L, S, S, N],
            "arcadedb_n_server_start": [P, S],
            "arcadedb_n_server_stop": [P, L],
            "arcadedb_n_server_db": [P, L, S, N],
            "arcadedb_n_diag": [P],
            "arcadedb_n_sample_dump": [P],
            "arcadedb_n_dbset": [P, L, S, S],
            "arcadedb_n_lookup": [P, L, S, S],
            "arcadedb_n_gb_create": [P, L, S],
            "arcadedb_n_gb": [P, L, S, S],
            "arcadedb_n_gb_bin": [P, L, S, S, S, L],
            "arcadedb_n_gb_colp": [P, L, S, S, P, N, P, L],
            "arcadedb_n_colp_lists": [P],
            "arcadedb_n_async": [P, L, S, S],
            "arcadedb_n_async_bin": [P, L, S, S, P, N],
            "arcadedb_n_vindex": [P, L, S, S],
            "arcadedb_n_vindex_bin": [P, L, S, S, N, P, L, P, L, P, L],
            "arcadedb_n_import": [P, L, S],
            "arcadedb_n_export": [P, L, S, S, N, S],
            "arcadedb_n_cb": [P, S, S],
            "arcadedb_n_alloc": [P, L],
            "arcadedb_n_set_upcall": [P, P],
            "arcadedb_n_free": [P, P],
        }
        # the entry points that answer with a number, not with the address of a reply text: a cursor id (arcadedb_n_cmd), the
        # transaction state (arcadedb_n_tx), a row count (arcadedb_n_count) and the hit count of arcadedb_n_vindex_bin; -1 is an error for
        # all of them, its text is read with arcadedb_n_last_error
        returns_long = (
            "arcadedb_n_cmd",
            "arcadedb_n_tx",
            "arcadedb_n_count",
            "arcadedb_n_vindex_bin",
        )
        for name, argtypes in sigs.items():
            fn = getattr(lib, name, None)
            if fn is None:  # a library built before this entry point existed
                continue
            fn.argtypes = argtypes
            fn.restype = (
                None
                if name
                in (
                    "arcadedb_n_free",
                    "arcadedb_n_rs_close_many",
                    "arcadedb_n_set_upcall",
                )
                else ctypes.c_longlong if name in returns_long else ctypes.c_void_p
            )
        global BINARY_PARAMS, CMD_PATH, CLOSE_BATCH, INSERT_ROWS, EXEC_MANY, NEXT_BIN, GB_BIN, GB_COLP, TS_BIN, VINDEX_BIN, COLP_LISTS
        if not hasattr(
            lib, "arcadedb_n_exec_bin"
        ):  # a library built before the binary path
            BINARY_PARAMS = False
        if not hasattr(lib, "arcadedb_n_cmd"):  # a library built before phase 8
            CMD_PATH = False
        if not hasattr(lib, "arcadedb_n_rs_close_many"):
            CLOSE_BATCH = 0
        if not hasattr(lib, "arcadedb_n_insert_rows"):
            INSERT_ROWS = False
        if not hasattr(lib, "arcadedb_n_exec_many"):
            EXEC_MANY = False
        if not hasattr(
            lib, "arcadedb_n_next_bin"
        ):  # a library built before the binary tail of later batches
            NEXT_BIN = False
        if not hasattr(
            lib, "arcadedb_n_gb_bin"
        ):  # a library built before the side buffer of GraphBatch ops
            GB_BIN = False
        if not hasattr(
            lib, "arcadedb_n_gb_colp"
        ):  # a library built before the columnar vertex load of GraphBatch
            GB_COLP = False
        if not hasattr(
            lib, "arcadedb_n_colp_lists"
        ):  # a library built before the ragged list kinds of arcadedb_n_insert_colp
            COLP_LISTS = False
        if not hasattr(
            lib, "arcadedb_n_async_bin"
        ):  # a library built before the address table of append_samples
            TS_BIN = False
        if not hasattr(
            lib, "arcadedb_n_vindex_bin"
        ):  # a library built before the binary approximate search
            VINDEX_BIN = False
        _isolate = isolate
        _creator = threading.get_ident()
        _local.thread = _Thread(thread, owned=False)
        _lib = lib
        return lib


def loaded() -> bool:
    return _lib is not None


def _thread_handle():
    t = getattr(_local, "thread", None)
    if t is None:
        # A Java thread that runs a Python callback (an async writer, an engine thread) is attached to the isolate already.
        # Attaching it again would hand Python an owned handle that detaches the thread, while it still runs Java code, as
        # soon as the callback's Python thread state ends: the process aborts.
        current = _lib.graal_get_current_thread(_isolate)
        if current:
            t = _local.thread = _Thread(ctypes.c_void_p(current), owned=False)
            return t.handle
        thread = ctypes.c_void_p()
        rc = _lib.graal_attach_thread(_isolate, ctypes.byref(thread))
        if rc != 0:
            raise ArcadeDBError(f"graal_attach_thread failed (rc={rc})")
        t = _local.thread = _Thread(thread, owned=True)
    return t.handle


# One reply is read straight from its address: the text becomes a ``str`` in one copy (no ``bytes`` in between), and the library's
# memory is freed in the ``finally`` of the same call, once, whatever the decode does (a reply never outlives the call that took it,
# so no view of it can). ``PyUnicode_FromStringAndSize`` decodes UTF-8 as ``bytes.decode("utf-8")`` does, and raises the same
# UnicodeDecodeError; the function pointers are the ones of this module, ``ctypes.pythonapi`` itself is not changed.
_str_from_utf8 = ctypes.PYFUNCTYPE(ctypes.py_object, ctypes.c_void_p, ctypes.c_ssize_t)(
    ("PyUnicode_FromStringAndSize", ctypes.pythonapi)
)
_strlen = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p)(
    (
        "strlen",
        ctypes.cdll.msvcrt if sys.platform == "win32" else ctypes.CDLL(None),
    )
)
_TAIL_KEY = b',"bin":'
_TAIL_WINDOW = 40


def _take(lib, th, ptr, tail: bool):
    """Read the reply at ``ptr`` as ``(text, floats)`` and free it: ``floats`` is None unless ``tail`` and the reply ends with
    ``,"bin":N}`` (then N float32 follow the text's NUL, 4-byte aligned, and the text is returned without the ``,"bin":N`` part).
    """
    if not ptr:
        raise ArcadeDBError("The native library returned no reply")
    try:
        end = _strlen(ptr)
        floats = None
        if tail:
            # only the last bytes can hold the marker: peek at them (at most 40 bytes), never at the whole reply
            start = end - _TAIL_WINDOW if end > _TAIL_WINDOW else 0
            peek = ctypes.string_at(ptr + start, end - start)
            if peek.endswith(b"}"):
                i = peek.rfind(_TAIL_KEY)
                if i >= 0:
                    n = int(peek[i + 7 : -1])
                    off = (end + 1 + 3) & ~3
                    raw = ctypes.string_at(ptr + off, 4 * n)
                    # a float32 numpy array; where NumPy is not installed an ``array.array("f")`` of the same bytes (float32 on every platform
                    # we build for): the decoder asks of it only slices and tolist(), and both give the same Python floats
                    floats = (
                        _np.frombuffer(raw, dtype=_np.float32)
                        if _np is not None
                        else array("f", raw)
                    )
                    # the text ends at the marker, closed by the "}" that the JSON object needs: written over the marker's comma
                    # in the reply's own memory (it is freed below), so the decode reads the JSON as it stands
                    ctypes.c_char.from_address(ptr + start + i).value = b"}"
                    end = start + i + 1
        return _str_from_utf8(ptr, end), floats
    finally:
        lib.arcadedb_n_free(th, ptr)


def call(name: str, *args) -> dict:
    """Run one entry point; returns the decoded reply, raises ArcadeDBError-free (callers map errors)."""
    lib = _lib or _load()
    th = _thread_handle()
    return _take(lib, th, getattr(lib, name)(th, *args), False)[0]


def call_bin(name: str, *args):
    """Like :func:`call` for a reply that may carry a float32 tail (``arcadedb_n_exec*`` with flag 4): returns ``(text, floats)``,
    floats a float32 numpy array (an ``array.array`` of float32 where NumPy is not installed) or None. The JSON ends with ``,"bin":N}`` and the N
    floats follow its NUL, 4-byte aligned.
    """
    lib = _lib or _load()
    th = _thread_handle()
    return _take(lib, th, getattr(lib, name)(th, *args), True)


def call_frame(rs_id: int, max_rows: int, spec: bytes, flags: int) -> bytes:
    """One column frame of an open cursor (``arcadedb_n_next_col``): its bytes, in the layout ``arcadedb._columnar`` reads.

    The reply is an int64 byte count and the frame. A negative count is the negated length of an error JSON: it is raised as
    :class:`ColumnFrameError` with the decoded reply (the cursor is already closed on the Java side then). ``max_rows`` is a C int:
    callers clamp it (``arcadedb._columnar.frame_rows``).
    """
    lib = _lib or _load()
    if getattr(lib, "arcadedb_n_next_col", None) is None:
        raise ArcadeDBError(
            "The native library is older than this wheel: it has no arcadedb_n_next_col entry point, which to_arrow, to_columns, "
            "to_dataframe and to_polars need. Reinstall the arcadedb wheel (a library and its Python files ship together)."
        )
    th = _thread_handle()
    ptr = lib.arcadedb_n_next_col(th, rs_id, max_rows, spec, flags)
    if not ptr:
        raise ArcadeDBError(
            "The native library returned no reply to a column frame request"
        )
    try:
        n = int.from_bytes(ctypes.string_at(ptr, 8), "little", signed=True)
        if n < 0:
            raise ColumnFrameError(json.loads(ctypes.string_at(ptr + 8, -n)))
        return ctypes.string_at(ptr + 8, n)
    finally:
        lib.arcadedb_n_free(th, ptr)


class ColumnFrameError(Exception):
    """The error reply (the dict ``errorJson`` writes) of a failed ``arcadedb_n_next_col``."""

    def __init__(self, reply: dict):
        super().__init__(reply.get("error"))
        self.reply = reply


def alloc(size: int):
    """Memory from the library's allocator (``arcadedb_n_alloc``), for the reply of a callback.

    Java copies the text and frees the memory, so it must come from here and from nowhere else; it also outlives the callback's
    Python thread state (a callback on an async writer thread ends that state as it returns).
    """
    lib = _lib or _load()
    return lib.arcadedb_n_alloc(_thread_handle(), size)


def exec_query(handle, flags, language, command, params, count):
    """``arcadedb_n_exec`` for a statement whose parameters need no float side buffer: the same ``(text, floats)`` as :func:`call_bin`
    returns for it (keep the two reply readers in step). The entry point is not looked up by name per call, the isolate thread is read
    without a function call and no argument tuple is built.
    """
    lib = _lib or _load()
    t = _local.__dict__.get("thread")
    th = t.handle if t is not None else _thread_handle()
    return _take(
        lib,
        th,
        lib.arcadedb_n_exec(th, handle, flags, language, command, params, count),
        True,
    )


def call_void(name: str, *args) -> None:
    """Run an entry point that returns nothing (``arcadedb_n_set_upcall``)."""
    lib = _lib or _load()
    getattr(lib, name)(_thread_handle(), *args)


def b(value) -> bytes:
    return value.encode("utf-8") if isinstance(value, str) else value


_bytes_cache = {}
# The cache is bounded in entries and in the length of a text, so it holds at most 4096 texts of 1024 characters (and their bytes)
# whatever the program writes: a statement text or a language name is short, a value that travels with a write is not and is not kept.
_BYTES_CACHE_MAX_ENTRIES = 4096
_BYTES_CACHE_MAX_CHARS = 1024


def bc(value: str) -> bytes:
    """UTF-8 of a statement text or language name, remembered (the same few texts cross a million times in a load).

    A text is remembered only when it has at most ``_BYTES_CACHE_MAX_CHARS`` characters and the cache has fewer than
    ``_BYTES_CACHE_MAX_ENTRIES`` entries; a longer text is encoded and returned without being hashed or stored.
    """
    if len(value) > _BYTES_CACHE_MAX_CHARS:
        return value.encode("utf-8")
    r = _bytes_cache.get(value)
    if r is None:
        r = value.encode("utf-8")
        if len(_bytes_cache) < _BYTES_CACHE_MAX_ENTRIES:
            _bytes_cache[value] = r
    return r


def cmd(handle, flags, language, command, params, buf, count, first) -> int:
    """``arcadedb_n_cmd``: the cursor id (> 0), 0 for no cursor, -1 for an error (read it with :func:`last_error`)."""
    lib = _lib or _load()
    t = _local.__dict__.get("thread")
    th = t.handle if t is not None else _thread_handle()
    return lib.arcadedb_n_cmd(
        th, handle, flags, language, command, params, buf, count, first
    )


def tx(handle, op) -> int:
    """``arcadedb_n_tx``: op 0 begin, 1 commit, 2 rollback, 3 mark. Returns the transaction state after the call as one int (bit 0
    ``active``, bits 1 to 31 ``depth``, bits 32 to 62 ``commits``, as ``ArcadeNative.tx`` writes it), or -1 for an error (read it
    with :func:`last_error`). One foreign call: no reply text to copy, free or decode. Ops 4 and 5 remember and read the context
    of a block that begins inside a transaction (see ``ArcadeNative.tx``).
    """
    lib = _lib or _load()
    t = _local.__dict__.get("thread")
    th = t.handle if t is not None else _thread_handle()
    return lib.arcadedb_n_tx(th, handle, op)


def count(rs_id: int) -> int:
    """``arcadedb_n_count``: the number of rows the cursor still holds (it is drained and closed in the library), or -1 for an error (read
    it with :func:`last_error`; the cursor is closed then too). One foreign call: no reply text to copy, free or decode, no row encoded.
    """
    lib = _lib or _load()
    t = _local.__dict__.get("thread")
    th = t.handle if t is not None else _thread_handle()
    return lib.arcadedb_n_count(th, rs_id)


def vindex_bin(
    handle, type_name, prop, k, query, dims, allowed, pairs, out, cap
) -> int:
    """``arcadedb_n_vindex_bin``: the approximate search of a vector index with no JSON on either side.

    ``type_name`` and ``prop`` are bytes; ``query`` is the address of ``dims`` float32 values; ``allowed`` is the address of ``pairs``
    (bucket, position) int64 pairs, or 0 with 0 pairs for no filter; ``out`` is the address of room for ``cap`` hits of three int64
    words (bucket, position, the score as the bits of a double). Returns the hit count n: the n hits are in ``out`` when ``n <= cap``,
    and nothing is written when it is larger (call again with room for n). -1 is an error, read with :func:`last_error`.
    The caller keeps every buffer alive until the call returns.
    """
    lib = _lib or _load()
    t = _local.__dict__.get("thread")
    th = t.handle if t is not None else _thread_handle()
    return lib.arcadedb_n_vindex_bin(
        th, handle, type_name, prop, k, query, dims, allowed, pairs, out, cap
    )


def last_error() -> str:
    """The error of the last failed :func:`cmd`, :func:`tx`, :func:`count` or :func:`vindex_bin` on this thread, as the JSON text of an error reply."""
    return call("arcadedb_n_last_error")


# --- result sets closed in batches (one crossing for CLOSE_BATCH cursors)
_pending = []
_pending_lock = threading.Lock()


def close_rs(rs_id: int) -> None:
    if CLOSE_BATCH <= 0:
        call("arcadedb_n_rs_close", rs_id)
        return
    _pending.append(rs_id)
    if len(_pending) >= CLOSE_BATCH:
        flush_closes()


def flush_closes() -> None:
    """Close every cursor whose close is waiting; called before a commit, a rollback and a database close, and when the batch is full."""
    if not _pending or _lib is None:
        return
    with _pending_lock:
        ids = _pending[:]
        del _pending[: len(ids)]
        if ids:
            arr = (ctypes.c_long * len(ids))(
                *ids
            )  # arcadedb_n_rs_close_many takes a C `long *` (CLongPointer): c_long on every platform
            _lib.arcadedb_n_rs_close_many(_thread_handle(), arr, len(ids))


def diag() -> dict:
    """Runtime facts of the image: Java version, jdk.incubator.vector present, CPUs, max heap, jvector provider classes."""
    return json.loads(call("arcadedb_n_diag"))
