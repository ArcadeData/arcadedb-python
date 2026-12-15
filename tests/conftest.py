"""
Shared pytest fixtures and configuration for ArcadeDB tests.
"""

import functools
import importlib.util
import itertools
import os
import re
import shutil
import sys
import threading
from pathlib import Path

import pytest

# A test file that cannot run here is not collected, so nothing is reported as skipped: a skip means
# a test that should have run, and scripts/check_test_skips.py fails the CI job on any skip.
collect_ignore = []


def _release(version):
    """The A.B.C of a package version such as 26.12.1 or 26.12.1.dev2, as a tuple of ints."""
    parts = []
    for piece in version.split(".")[:3]:
        digits = "".join(itertools.takewhile(str.isdigit, piece))
        parts.append(int(digits or 0))
    return tuple(parts + [0] * (3 - len(parts)))


import arcadedb  # noqa: E402  (the build under test decides which tests apply)

# A build whose engine is 26.12.1 or lower has an engine without ArcadeData/arcadedb 9752381e9 (PR 14887, the native build's SQL row) and PR 15431
# (`LSMVectorIndex.followRankedRecord`, which the JVM build asks after each record read, #671), which the race test of #637 needs (a ranked
# record that was deleted and whose RID was taken answers no record). Both are in 27.1.1-SNAPSHOT from 2026-12-12 (the dev engine pin). The file is left out of collection until a later engine: a skip
# would fail the parity gate, which accepts none. A 26.12.1.devN snapshot is left out too; drop the row when the engine moves on.
# The engine, not the package: a native wheel's own version (27.1.1.dev0) says nothing about its engine (26.12.1 on a pull request, 27.1.1-SNAPSHOT
# in the engine-snapshot run); ENGINE_VERSION is the native build's, and the JVM wheel takes its version from the engine jar.
ENGINE_RELEASE = _release(getattr(arcadedb, "ENGINE_VERSION", arcadedb.__version__))
if ENGINE_RELEASE <= (26, 12, 1):
    collect_ignore.append("test_vector_replaced_hit_race.py")

# "jvm" for the arcadedb-jvm distribution, "native" for the arcadedb distribution (the GraalVM native-image library).
BACKEND = arcadedb.__backend__

# Files that cannot run on Windows. native/wheel/parity_wheel.py passes every file to pytest by name, and a file named on the command
# line is collected even when it is in collect_ignore, so the runner imports this module in the wheel's environment and drops every
# file of the computed collect_ignore itself: a rule added to collect_ignore anywhere in this file needs no second table.
WINDOWS_NOT_APPLICABLE = {
    # test_sigint.py sends SIGINT to a child process, which Windows cannot deliver
    "test_sigint.py": "SIGINT to a child process",
    # test_python_function_interrupt.py sends SIGINT to its own process, which Windows cannot do either
    "test_python_function_interrupt.py": "SIGINT to its own process",
    # LadybugDB's compiled module does not load in this process on Windows (it falls back to a C-API library its
    # wheel does not ship), so the Cypher half of the equivalence checks runs on Linux and macOS
    # (humemai/arcadedb-embedded-python#347)
    "test_equivalence_ladybug.py": "LadybugDB does not load on Windows",
    # runs scripts/stage_jars.sh under bash with a fake docker; the bash a Windows
    # subprocess finds may be WSL's rather than Git Bash
    "test_stage_jars.py": "bash with a fake docker",
    # the release preflight is a maintainer tool for a POSIX shell: its check (f) runs the workflows' bash step code,
    # and on Windows it reports a SKIP, which its own tests cover on Linux and macOS (ArcadeData/arcadedb-python#208)
    "test_release_preflight.py": "runs the workflows' bash step code",
    # runs the bash code of the plan step of test-native.yml (scripts/dev_engine_pin.py, #304)
    "test_dev_engine_pin.py": "runs the bash code of a workflow step",
    # runs the awk program of the parity gate step of test-native.yml, which is code for the bash of a runner
    "test_parity_gate_awk.py": "runs the workflows' awk step code",
    # runs the bash code of the verify step of release-native.yml on small passed/ and wheels/ directories (#349)
    "test_release_native_verify.py": "runs the bash code of a workflow step",
    # makes a drop fail with chmod 0o500 on the database directory, which does not stop a delete on Windows (#554)
    "test_drop_failure.py": "chmod cannot make a directory undeletable",
    # runs scripts/run_examples.sh on fake examples, one of which a SIGABRT from timeout must end (#577)
    "test_run_examples_timeout.py": "runs the examples runner under bash and SIGABRT",
}
if sys.platform == "win32":
    collect_ignore.extend(WINDOWS_NOT_APPLICABLE)
if hasattr(os, "geteuid") and os.geteuid() == 0:
    # a directory made undeletable with chmod still lets root delete its files
    collect_ignore.append("test_drop_failure.py")
if BACKEND != "native":
    # the old JSON-row route that the native column frames are compared with (the module lives in the native package)
    collect_ignore.append("test_native_column_frames_reference.py")
    # Java -> Python upcalls (Python functions in SQL) exist on the native build only
    collect_ignore.append("test_native_udf.py")
    # how find_nearest hands the query vector to the native library (the codec's side buffer)
    collect_ignore.append("test_native_find_nearest_params.py")
    # find_nearest(include_vector=False) on the native wheel fills a hit's vector on first use (counts lookups of the native wrapper)
    collect_ignore.append("test_native_vector_hit_lazy.py")
    # a vectorNeighbors row without a record is dropped by the native wrapper (fake engine rows)
    collect_ignore.append("test_native_vector_hit_dropped.py")
    # the columnar insert's stored records are compared between the JSON and the columnar entry points of the native library
    collect_ignore.append("test_native_columnar_insert.py")
    # insert_columns(parallel=True) takes the columnar entry and stores what the row path stores (arcadedbpy_insert_colp with "parallel")
    collect_ignore.append("test_native_columnar_parallel.py")
    # the review of the native parallel loads: no silent loss, an interrupt waits for the writers and reads the failure token
    collect_ignore.append("test_native_columnar_parallel_review_fixes.py")
    # a column of date-times, dates, Decimals or bytes crosses as a column (kinds T D n x), observed on the native library
    collect_ignore.append("test_native_columnar_temporal.py")
    # the review of the temporal kinds: a value the image cannot take is refused in Python, never wrapped or thrown mid-batch
    collect_ignore.append("test_native_columnar_temporal_review_fixes.py")
    # a vertex load by insert_dataframe or insert_arrow crosses as columns, one crossing per batch, observed on the native library
    collect_ignore.append("test_native_vertex_columnar.py")
    # a document or vertex load keeps its transient Python memory to one batch and a vector column is never turned into Python floats
    collect_ignore.append("test_native_columnar_memory.py")
    # insert_many sends ragged lists of ints and floats as columns (kinds I Q E R, ARCADEDB_NATIVE_COLP_LISTS), observed on the native library
    collect_ignore.append("test_native_columnar_lists.py")
    # the rows of an insert_many chunk with date-times, Decimals, bytes and numpy scalars are told apart by the entry points they cross
    collect_ignore.append("test_native_mixed_chunk.py")
    # the native build's ingest defaults (insert_many and graph_batch commit size), observed on the native library
    collect_ignore.append("test_native_ingest_defaults.py")
    # create_vertices on the native library: the columnar route (arcadedbpy_gb_colp) stores what the JSON route stores
    collect_ignore.append("test_native_graph_batch_frame.py")
    # create_record on the native async executor hands records over as columnar frames with per-record callbacks (and its recorded-library twin)
    collect_ignore.append("test_native_async_create_batch.py")
    collect_ignore.append("test_native_async_create_batch_unit.py")
    # the float32 side buffer of the native GraphBatch entry (arcadedbpy_gb_bin), observed on the native library
    collect_ignore.append("test_native_graph_batch_binary_vectors.py")
    # the native library's start-up output (#477) can only be checked with the native library loaded
    collect_ignore.append("test_native_startup_runtime.py")
    # the XML entity limits of an import, lifted by the native glue (the JVM build lifts them with JVM system properties)
    collect_ignore.append("test_native_xml_limits.py")
    # where the native library writes its log (isolate arguments); the JVM build is tested in test_log_dir.py
    collect_ignore.append("test_native_log_dir.py")
    # the heap limit that the native glue puts on the isolate (a GraalVM isolate argument; the JVM build has heap_size)
    collect_ignore.append("test_native_heap.py")
    # the native build's callback table (extras._callbacks), which the async executor releases its ids from
    collect_ignore.append("test_native_async_callbacks.py")
    # the short call path of a point read (codec.encode_params, lib.exec_query, first()), observed on the native library
    collect_ignore.append("test_native_point_read.py")
    # how a reply is read out of the library (lib._take): the copies and the frees, observed with spies on ctypes.string_at and arcadedbpy_free
    collect_ignore.append("test_native_reply_reader.py")
    collect_ignore.append("test_native_float_hints.py")
    # the crossings of save() and new_edge() (lib.cmd, lib.call, lib.call_bin, lib.exec_query are the native library's ctypes doors)
    collect_ignore.append("test_native_one_row_crossings.py")
    # an RID built from an RID keeps the text, so the fast named-parameter path of codec.encode_params can encode it (#265)
    collect_ignore.append("test_native_rid_params.py")
    # to_json_list walks the rows with codec.json_native only when a reply restored a tagged value (#219), observed on the native library
    collect_ignore.append("test_native_json_list.py")
    # the vector provider the native glue picks by default (ARCADEDB_VECTOR_PROVIDER, #153), observed on the native library
    collect_ignore.append("test_native_vector_provider.py")
    # the copy of a record's values as read that save() compares with the stored row (arcadedb._native.records), counted through its seams
    collect_ignore.append("test_native_save_baseline.py")
    # the parameters of the UPDATE of save(): only the changed values are merged (arcadedb._native.records), read at the statement seam
    collect_ignore.append("test_native_save_merge.py")
    # crossing and foreign-call counts of the transaction entry points (lib.tx and lib.call are the native library's ctypes doors)
    collect_ignore.append("test_native_tx_crossings.py")
    # counts the statement texts the native backend hands to the engine (the JPype backend has no such layer)
    collect_ignore.append("test_native_statement_texts.py")
    # what the native glue's bytes cache (lib.bc) keeps: statement texts and language names, never the value of a write (#412)
    collect_ignore.append("test_native_bytes_cache.py")
    # iter_json_batches reads the cursor one batch at a time (the result set's buffer and its _fill are observed)
    collect_ignore.append("test_native_streaming_batches.py")
    # the Python part of the native point operations (lookup_by_key, edge ends, steps): spies on the codec, the cursor and the row object
    collect_ignore.append("test_native_point_op_glue.py")
    # the address table of append_samples (arcadedbpy_async_bin), observed on the native library
    collect_ignore.append("test_native_timeseries_binary.py")
    # a query that fails after the first reply (the size of the first reply, _FIRST_BATCH, is native), #381
    collect_ignore.append("test_native_midstream_error.py")
    # the drain of a native result set (_fill(into), _drain_dicts) against row-by-row iteration (#321; the columns module it once compared is gone, #331)
    collect_ignore.append("test_native_columns_reference.py")
    # the crossings of GraphBatch.create_vertices with float32 columns (lib.call, the codec's per-row hooks), observed on the native library
    collect_ignore.append("test_native_vertex_vector_crossings.py")
    # the native columnar fast path (arcadedb._native.bulk.insert_columns_fast) with a rows-dropped fault in it, found by the ingest-integrity check (#336)
    collect_ignore.append("test_native_ingest_integrity_faults.py")
    # count() of a native result set counts the rows without building a result object for each (and, in the library, without encoding them)
    collect_ignore.append("test_native_count.py")
    # find_nearest_approximate through arcadedbpy_vindex_bin against the JSON route of arcadedbpy_vindex, observed on the native library
    collect_ignore.append("test_native_vindex_bin.py")
if not os.path.isfile(
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "docs", "index.md")
):
    # the user documentation site (docs/index.md and its pages) is not in this repository;
    # docs/ holds the Antora component (docs/modules/ROOT), not that site
    collect_ignore.append("test_docs_examples.py")


# The native build (the arcadedb distribution): the same suite runs against libarcadedb. A test that needs a Java object API
# raises NotOnNativeYet and is reported as a skip whose reason starts with "NOTYET"; a test about the JVM itself is reported as
# a skip that starts with "NA-JVM"; a file about the JVM, the JPype wheel or the JVM wheel's build tooling is not collected and
# listed in NATIVE_NOT_APPLICABLE. native/wheel/parity_wheel.py counts the three kinds apart, and the native workflow fails on
# any other skip (this repository accepts no skips, scripts/check_test_skips.py).
NATIVE_NOT_APPLICABLE = {
    "test_jvm.py": "JVM start-up and settings",
    "test_jvm_args.py": "JVM arguments",
    "test_external_waits_workarounds_off.py": "switches off the JPype workarounds of the JVM wheel (src/arcadedb/jvm.py)",
    "test_jvm_windows_avx512.py": "JVM arguments of Windows hosts with AVX-512",
    "test_jar_provenance.py": "jar fingerprint of the JVM wheel",
    "test_jar_closure.py": "jar closure of the JVM wheel",
    "test_error_codes_subclasses.py": "the exception classes in the engine jars of the JVM wheel",
    "test_java_package_shadowing.py": "JPype package import hooks",
    "test_jpype_bare_exceptions.py": "the installed JPype of the JVM wheel",
    "test_wheel_platform_tag.py": "JVM wheel tag",
    "test_wheel_tags.py": "JVM wheel tag (py3-none-<platform>)",
    "test_wheel_size.py": "JVM wheel size",
    "test_wheel_licences.py": "JVM wheel licences",
    "test_wheel_packages.py": "JVM wheel contents",
    "test_server_packaging.py": "JVM wheel contents",
    "test_runtime_cache.py": "JRE runtime cache of the JVM wheel",
    "test_aot.py": "JVM class-data cache",
    "test_jvm_cds.py": "class-data-sharing archive of the JVM wheel's bundled JRE",
    "test_stage_jars.py": "staging of the JVM wheel's jars",
    "test_extract_version.py": "version of the JVM wheel's engine jar",
    "test_extract_version_classifiers.py": "version of the JVM wheel's engine jar",
    "test_build_scripts.py": "build scripts of the JVM wheel",
    "test_build_no_uv_refresh.py": "build scripts of the JVM wheel",
    "test_build_wheel_check.py": "build scripts of the JVM wheel",
    "test_vector_hit_dropped_jvm.py": "the (RID, score) pairs of the JVM build's index API and its Java record lookup",
    "test_query_vector_params_jvm.py": "the java.util objects the JVM build's parameter conversion builds",
    "test_insert_many_gc_pause.py": "the cyclic collector pause is the JVM build's (the native insert_many allocates nothing the collector tracks)",
    "test_graph_batch_tagged_shapes.py": "the JVM wheel's graph batch bulk path (bridge VertexBatcher and EdgeBatcher, the property-matrix fallback)",
    "test_graph_batch_single_pass.py": "the JVM wheel's graph batch bulk path (GraphBatch._create_vertices_json_bulk, the property-matrix fallback)",
    "test_graph_batch_typed_jvm.py": "the JVM wheel's typed graph batch route (bridge VertexBatcher.createVerticesColumns and EdgeBatcher.newEdgesColumns, JPype crossings, the Java classes of stored values)",
    "test_graph_batch_vector_crossings_jvm.py": "the JPype crossings of the JVM wheel's create_vertices vector path (the bridge classes, the property-matrix fallback)",
    "test_insert_columns_string_blob.py": "the bridge's StringColumn and the JVM wheel's core._column_to_java (JPype arrays, a spy on the per-element conversion)",
    "test_arrow_vector_column_jvm.py": "the JPype crossings of the JVM wheel's Arrow vector column (core.convert_python_to_java, the bridge's FloatVectors.Matrix) and its Python heap",
    "test_arrow_string_column_jvm.py": "the JVM wheel's Arrow string column (dataframe._arrow_string_column, the bridge's StringColumn, JPype arrays)",
    "test_arrow_temporal_column_jvm.py": "the JPype calls of the JVM wheel's Arrow timestamp and date columns (the bridge's TemporalColumn, core._column_to_java, java.time classes)",
    "test_async_proxy_cache.py": "the JPype proxy classes of the JVM build's async executor",
    "test_read_crossings.py": "crossing counts of the JVM build's read path (JPype proxies of the Java objects and the bridge classes)",
    "test_reader_crossings.py": "crossing counts of the JVM build's record and row readers (JPype proxies of the Java objects and the bridge classes)",
    "test_reader_identity_crossings.py": "crossing counts of get_rid, get_vertex, get_edge and get_element on the JVM build (JPype proxies of the Java row and the bridge class)",
    "test_vertex_new_edge_crossings.py": "crossing counts of Vertex.new_edge on the JVM build (JPype proxies of the Java vertex, database and bridge class)",
    "test_typed_batch_guard.py": "the object_hook and the side array of the JVM build's TypedRows batches (JPype arrays, the bridge class, a spy on json.loads)",
    "test_jvm_ingest_integrity_faults.py": "rows-dropped faults put into the JVM build's column conversion and bulk vertex path (core._column_to_java, GraphBatch._create_vertices_json_bulk)",
    "test_insert_many_typed_columns.py": "the typed-column route of the JVM wheel's insert_many (the bridge's DocumentBatcher.insertManyColumns, core._typed_chunk_columns, the Java classes of the stored values)",
}
if BACKEND == "native" and not os.environ.get("NATIVE_PARITY_ALL"):
    collect_ignore.extend(NATIVE_NOT_APPLICABLE)


# Tests that exercise the JVM itself, so the native backend (no JVM, no jars) has nothing to run. Skipped before they start, at
# collection time, with the reason (reported as "NA-JVM: <why>"). The key is "<file>::[<Class>::]<test function>": every parameter
# of the function, or one parameter id as in "test_x.py::test_y[java]". A test is listed only when it reaches into the JVM on purpose:
# it builds or reads a Java object (jpype.JClass, a Java array, db._java_db, _java_index, the bridge classes), counts JPype bridge
# crossings, or patches a hook of the JPype path. A failure text never puts a test on this list, and a failing test is never turned
# into a skip: a test whose behaviour native shares has to pass on native, and one that fails there is a bug to file (an
# xfail(strict=True) naming the BACKLOG-bindings.md row, so it turns red when fixed), not an entry here.
# A call that hands out a Java object (get_java_database, get_java_document, a Schema method's Java object) raises NotOnNativeYet from needs_jvm in the
# native code, which pytest_runtest_makereport reports as NOTYET. A shared test must not reach one: it goes on this list, or it reads the value
# through a statement or the Python API. Every NOTYET is a gap to close before a final release, which allows none.
JAVA_CLASS = "builds a java.* object through JPype"
JAVA_ARRAY = "builds a Java array through JPype (jpype.JArray)"
JAVA_DB = "reads the Java database behind the wrapper (db._java_db)"
JAVA_INDEX = "reads the Java index behind the wrapper (_java_index: getClass, metadata)"
BRIDGE_COUNT = (
    "counts or intercepts the JPype bridge crossings (an internal of the JPype path)"
)
NATIVE_NA_JVM_TESTS = {
    # JVM start-up, signals and settings
    "test_log_dir.py::test_jvm_args_can_move_the_engine_log": "passes JVM arguments through jvm_kwargs (native: test_native_log_dir.py)",
    "test_log_dir.py::test_the_engine_jar_carries_the_log_config_the_render_starts_from": "reads the engine jar, which the native wheel does not ship",
    "test_log_dir.py::test_native_engine_log_config_matches_the_engine_jar": "reads the engine jar, which the native wheel does not ship",
    "test_sigint.py::test_ctrl_c_raises_keyboard_interrupt_and_runs_cleanup[java]": "a Java call blocked in JPype's SIGINT handler (#179)",
    "test_sigint.py::test_interrupt_true_keeps_the_jvm_handling_sigint": "start_jvm(interrupt=True): the JVM handles SIGINT",
    "test_docs_examples.py::test_docs_installation_jvm_examples": "documents start_jvm() and jvm_kwargs",
    "test_server_wire_protocols.py::test_the_host_reaches_exactly_the_listener_bind_settings": "reads the engine's GlobalConfiguration through the JVM",
    "test_server_wire_protocols.py::test_wire_listeners_stay_on_loopback_by_default": "reads the server's GlobalConfiguration through the JVM",
    "test_server_wire_protocols.py::test_host_applies_to_every_wire_listener": "reads the server's GlobalConfiguration through the JVM",
    "test_server_wire_protocols.py::test_a_protocol_host_overrides_the_server_host_for_that_protocol_only": "reads the server's GlobalConfiguration through the JVM",
    "test_sql_constraints_and_maintenance.py::test_backup_check_and_rebuild_index_statements": "sets GlobalConfiguration.SERVER_BACKUP_DIRECTORY through the JVM",
    "test_vector_params_verification.py::TestVectorParams::test_jvm_heap_check": "reads java.lang.Runtime through JPype",
    # Java objects built or read by the test
    "test_conversion_fixes.py::test_java_instants_convert_without_losing_microseconds": JAVA_CLASS,
    "test_type_conversion.py::test_offset_datetime_conversion": JAVA_CLASS,
    "test_type_conversion.py::test_scalar_list_crosses_as_one_array_with_the_same_types": "asserts the converted value is a java.util.ArrayList",
    "test_type_conversion.py::TestPrimitiveArrayFormats::test_int_array": JAVA_ARRAY,
    "test_type_conversion.py::TestPrimitiveArrayFormats::test_long_array": JAVA_ARRAY,
    "test_percall_calls.py::test_float_array_conversion_gives_a_float_array": 'asserts the converted value is a Java float[] (getClass() == "[F")',
    "test_typed_rows.py::test_java_values_sql_cannot_produce": JAVA_CLASS,
    "test_typed_rows.py::test_value_python_cannot_hold_raises_as_before": JAVA_CLASS,
    "test_typed_rows.py::test_object_array_raises_as_before": JAVA_ARRAY,
    "test_typed_rows.py::test_iter_dicts_reads_one_row_at_a_time": "builds a Java InternalResultSet",
    "test_typed_rows.py::test_vertex_edges_match_the_engine_iteration": "the oracle is the Java Vertex.getEdges iteration",
    "test_typed_rows.py::test_vector_search_hits_match_the_per_hit_path": "the oracle is the Java vector index (findNeighborsFromVector)",
    "test_typed_rows.py::test_a_batch_of_wide_rows_ends_at_a_few_megabytes": "calls the bridge's typed_rows.nextRows on the Java result set",
    "test_typed_rows.py::test_the_batch_says_whether_the_result_set_is_drained": "calls the bridge's typed_rows.nextRows on the Java result set",
    "test_graph_api.py::test_document_wrap_static_method": "wraps the Java object behind a result (_java_result)",
    "test_legacy_temporal_implementations.py::test_the_engine_hands_back_the_configured_class_holding_the_utc_instant": JAVA_DB,
    "test_graph_batch.py::test_graph_batch_leaves_the_callers_wal_setting_alone": JAVA_DB,
    "test_transaction_config.py::test_set_wal_flush_is_database_wide": JAVA_DB,
    "test_durability_behavior.py::test_set_wal_flush_reaches_the_commits_of_this_database_only": JAVA_DB,
    "test_durability_behavior.py::test_set_wal_flush_ends_with_the_open_database": JAVA_DB,
    "test_durability_behavior.py::test_a_thread_that_starts_after_alter_database_commits_with_the_stored_level": JAVA_DB,
    "test_durability_behavior.py::test_a_graph_batch_leaves_the_flush_of_your_transactions_alone": JAVA_DB,
    "test_run_in_transaction_retry.py::test_contended_commits_spend_their_budget_before_failing": JAVA_DB,
    "test_float_vector_bulk.py::TestAllowedRids::test_rid_objects_and_text_mixed_still_work": "builds a Java RID (db.to_java_rid) and reads the Java RID set of the index",
    "test_float_vector_bulk.py::TestDecision::test_a_declared_vector_column_is_taken_out": "decides on the Java database (get_java_database) and builds the bridge's FloatVectors.Matrix objects",
    "test_float_vector_bulk.py::TestDecision::test_numpy_rows_and_ints_are_taken_out": "decides on the Java database (get_java_database) and builds the bridge's FloatVectors.Matrix objects",
    "test_float_vector_bulk.py::TestDecision::test_the_inherited_declaration_counts": "decides on the Java database (get_java_database) and builds the bridge's FloatVectors.Matrix objects",
    "test_float_vector_bulk.py::TestDecision::test_anything_else_stays_in_the_json": "decides on the Java database (get_java_database) and builds the bridge's FloatVectors.Matrix objects",
    "test_float_vector_bulk.py::TestDecision::test_an_undeclared_property_stays_in_the_json": "decides on the Java database (get_java_database) and builds the bridge's FloatVectors.Matrix objects",
    "test_float_vector_bulk.py::TestDocumentSet::test_convert_python_to_java_float32_is_one_float_array": 'asserts the converted value is a Java float[] (getClass().getName() == "[F")',
    "test_float_vector_bulk.py::TestAllowedRids::test_the_set_holds_one_rid_per_string": "reads the Java RID set the index builds (_build_allowed_rids_set)",
    "test_percall_calls.py::test_named_scalars_bind_as_the_plain_path_binds_them": "compares with the plain JPype path through db.get_java_database() (Database._java_parameters, core._through_bridge)",
    "test_percall_calls.py::test_positional_scalars_bind_as_the_plain_path_binds_them": "compares with the plain JPype path through db.get_java_database() (Database._java_parameters, core._through_bridge)",
    "test_percall_calls.py::test_a_lone_null_or_lone_java_array_keeps_the_plain_path": "compares with the plain JPype path through db.get_java_database() (Database._java_parameters, core._through_bridge)",
    "test_percall_calls.py::test_other_values_take_the_plain_path": "compares with the plain JPype path through db.get_java_database() (Database._java_parameters, core._through_bridge)",
    "test_light_edge_and_view_known_issues.py::test_other_ways_to_count_light_edges_an_older_version_loaded": "builds the light edges of an undeclared edge type with the deprecated Java Vertex.newLightEdge; no statement does (CREATE EDGE writes regular edges there)",
    "test_light_edge_and_view_known_issues.py::test_one_hop_count_over_light_edges_an_older_version_loaded": "builds the light edges of an undeclared edge type with the deprecated Java Vertex.newLightEdge; no statement does (CREATE EDGE writes regular edges there)",
    "test_vector_sql.py::TestVectorSQL::test_create_index_with_native_int8_encoding_sql": "reads encoding from the Java index metadata, which get_metadata() does not return and the native library does not expose",
    "test_vector_sql.py::TestVectorSearchOptionsSql::test_graph_build_settings_reach_the_index": "reads neighborOverflowFactor and alphaDiversityRelaxation from the Java index metadata, which get_metadata() does not return and the native library does not expose",
    "test_vector_sql.py::TestVectorSearchOptionsSql::test_sql_graph_settings_default_to_the_engines": "reads neighborOverflowFactor and alphaDiversityRelaxation from the Java index metadata, which get_metadata() does not return and the native library does not expose",
    "test_xml_limits.py::test_import_hitting_a_limit_names_the_option": "reads the JDK's system properties through JPype (native: test_native_xml_limits.py)",
    "test_xml_limits.py::test_per_call_option_lifts_the_limits_for_that_call_only": "reads the JDK's system properties through JPype (native: test_native_xml_limits.py)",
    "test_xml_limits.py::test_per_call_option_restores_a_value_that_was_already_set": "sets and reads a JDK system property through JPype",
    "test_xml_limits.py::test_limits_are_restored_when_the_import_fails": "reads the JDK's system properties through JPype (native: test_native_xml_limits.py)",
    "test_temporal_writers_agree.py::test_the_json_and_columnar_writers_write_the_same_number_for_every_temporal": JAVA_CLASS,
    "test_temporal_writers_agree.py::test_the_json_writer_is_the_engines_generic_writer_for_every_temporal": JAVA_CLASS,
    "test_python_function_interrupt.py::test_jpypes_fatal_error_during_a_statement_is_a_keyboard_interrupt": "replaces db._java_db with an object that raises JPype's fatal error",
    # Java exceptions thrown and engine hooks set from the test
    "test_run_in_transaction_retry.py::test_every_need_retry_exception_is_retried": "throws Java exceptions (com.arcadedb.exception.*) from the test",
    "test_run_in_transaction_retry.py::test_the_budget_is_spent_before_the_conflict_reaches_the_caller": "throws Java exceptions (com.arcadedb.exception.*) from the test",
    "test_run_in_transaction_retry.py::test_the_wait_the_refusing_side_asked_for_is_honored": "throws Java exceptions (com.arcadedb.exception.*) from the test",
    "test_run_in_transaction_retry.py::test_the_wait_is_capped_by_retry_after_max_wait": "throws Java exceptions (com.arcadedb.exception.*) from the test",
    "test_run_in_transaction_retry.py::test_a_block_that_committed_part_of_its_work_is_not_replayed": "throws a Java ConcurrentModificationException from the test (native: test_run_in_transaction_partial_commit.py)",
    "test_graph_batch.py::test_graph_batch_outside_the_callers_transactions": "sets GraphBatch.TEST_BEFORE_VERTEX_COMMIT_HOOK, a Java static, through JPype",
    "test_graph_batch.py::test_graph_batch_create_vertices_refuses_before_any_commit_attempt": "sets GraphBatch.TEST_BEFORE_VERTEX_COMMIT_HOOK, a Java static, through JPype",
    "test_graph_batch.py::test_graph_batch_create_vertices_keyboard_interrupt_rolls_back": "patches GraphBatch._create_vertices_json_bulk, the JPype path's bulk call",
    # parameter conversion and bridge crossings of the JPype path
    "test_parameter_binding.py::test_each_parameter_shape_reaches_one_java_overload": "inspects the Java Database overloads through JPype",
    "test_parameter_binding.py::test_async_parameters_reach_one_java_overload": "inspects the Java DatabaseAsyncExecutor overloads through JPype",
    "test_parameter_binding.py::TestScalarParametersTakeTheShortPath::test_a_java_array_value_is_not_converted_and_binds_as_before": JAVA_ARRAY,
    "test_parameter_binding.py::TestScalarParametersTakeTheShortPath::test_non_scalars_keep_the_general_path": "counts JPype parameter conversions",
    "test_parameter_binding.py::TestScalarParametersTakeTheShortPath::test_a_subclass_of_a_scalar_is_not_assumed_to_be_one": "counts JPype parameter conversions",
    "test_resultset.py::test_to_dict_one_crossing_matches_the_per_property_path": "needs the bridge jar's RowAccess class",
    "test_resultset.py::TestSmallResultsCostOneBridgeCall::test_to_list_makes_one_call_for_a_short_result": BRIDGE_COUNT,
    "test_resultset.py::TestSmallResultsCostOneBridgeCall::test_to_list_of_an_empty_result_makes_one_call": BRIDGE_COUNT,
    "test_resultset.py::TestSmallResultsCostOneBridgeCall::test_to_json_list_makes_one_call_for_a_short_result": BRIDGE_COUNT,
    "test_resultset.py::TestSmallResultsCostOneBridgeCall::test_a_full_batch_still_ends_on_the_next_call": BRIDGE_COUNT,
    "test_resultset.py::TestSmallResultsCostOneBridgeCall::test_a_drained_set_reads_as_empty_and_is_not_an_error": BRIDGE_COUNT,
    "test_resultset.py::TestSmallResultsCostOneBridgeCall::test_python_does_not_cross_the_bridge_to_close_a_drained_set": BRIDGE_COUNT,
    "test_resultset.py::TestSmallResultsCostOneBridgeCall::test_the_bridge_closes_what_it_drains_and_only_that": BRIDGE_COUNT,
    "test_vector.py::TestLSMVectorIndex::test_lsm_vector_search_looks_up_all_hits_in_one_bridge_call": BRIDGE_COUNT,
    "test_vector.py::TestLSMVectorIndex::test_lsm_vector_search_uses_database_rid_conversion": "intercepts Database.to_java_rid, the JPype path's RID conversion",
    # the Java index behind the wrapper: encoding is a setting get_metadata() does not return and the native library does not expose
    "test_vector_params_verification.py::TestVectorParams::test_encoding_param": JAVA_INDEX,
}


def _native():
    return BACKEND == "native"


# `--shard I/N` runs one shard of the test files (scripts/shard_tests.py): a pull request cuts the suite of the JVM build into
# N jobs that run side by side. The files of the other shards are not collected, so nothing is reported as skipped. The native
# parity harness (native/wheel/parity_wheel.py) does not use this option: it picks the files of a shard itself.
def pytest_addoption(parser):
    parser.addoption(
        "--shard",
        default="",
        help="run one shard of the test files, I/N (scripts/shard_tests.py)",
    )


_TESTS_DIR = Path(__file__).resolve().parent


@functools.lru_cache(maxsize=None)
def _shard_files(shard):
    """The names of the test files of the shard "I/N"."""
    path = _TESTS_DIR.parent / "scripts" / "shard_tests.py"
    spec = importlib.util.spec_from_file_location("shard_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    names = [p.name for p in _TESTS_DIR.glob("test_*.py")]
    try:
        return frozenset(module.select(names, shard, BACKEND))
    except ValueError as err:
        raise pytest.UsageError(f"--shard: {err}") from None


def pytest_ignore_collect(collection_path, config):
    shard = config.getoption("--shard", default="")
    name = collection_path.name
    is_test_file = name.startswith("test_") and name.endswith(".py")
    if not shard or not is_test_file or collection_path.parent != _TESTS_DIR:
        return None
    # None, not False: the other rules (collect_ignore above) still apply to a file of this shard
    return None if name in _shard_files(shard) else True


def pytest_collection_modifyitems(config, items):
    if not _native():
        return
    for item in items:
        # "<file>::[<Class>::]<function>[<param id>]", the file without its directory
        test_id = f"{item.path.name}::{item.nodeid.split('::', 1)[-1]}"
        reason = NATIVE_NA_JVM_TESTS.get(test_id) or NATIVE_NA_JVM_TESTS.get(
            test_id.split("[", 1)[0]
        )
        if reason:
            item.add_marker(pytest.mark.skip(reason=f"NA-JVM: {reason}"))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """On the native backend, report a test as NOTYET when the native code raised NotOnNativeYet.

    That is the one explicit signal: the native code path names a feature the wheel does not have (yet) by raising a dedicated
    exception, the exception itself or an exception raised from it. Nothing else is turned into a skip. In particular no failure text
    is matched: a text such as "assert None is not None" or "KeyError: 'flush'" is also what a real bug looks like.
    """
    outcome = yield
    if not _native():
        return
    report = outcome.get_result()
    if call.excinfo is None or report.passed:
        return
    from arcadedb._native import NotOnNativeYet

    exc, seen = call.excinfo.value, 0
    while exc is not None and seen < 8:
        if isinstance(exc, NotOnNativeYet):
            report.outcome = "skipped"
            report.longrepr = (
                str(item.fspath),
                item.location[1] or 0,
                f"NOTYET: {exc}",
            )
            return
        exc, seen = exc.__cause__, seen + 1


@pytest.hookimpl(trylast=True)
def pytest_configure(config):
    # HotSpot routinely raises access violations it handles itself
    # (safepoints, implicit null checks). On Windows, pytest's faulthandler
    # prints a fatal-looking Python stack for each one even though nothing
    # crashed. Disable it there; real crashes still fail the run, and
    # faulthandler_timeout's hang dump does not depend on it.
    # trylast: pytest's own faulthandler plugin enables it in its
    # pytest_configure, and a conftest hook otherwise runs before that.
    # This hook was dead from 2026-07-25 to 2026-09-29: a second
    # pytest_configure further down replaced it (test_jvm_args pins it now).
    #
    # That reason is the JVM's. The native wheel has no HotSpot in the process, so a
    # fault there is a real one and the trace is what a crash leaves: with a stock run
    # (faulthandler off, nothing in the log) the Windows parity legs lost a process in
    # test_vector.py, test_free_threading.py and test_find_nearest_query_forms.py and
    # nothing told which call it was (ArcadeData/arcadedb-python#295). native/wheel/parity_wheel.py names a
    # file in ARCADEDB_TEST_FAULTHANDLER_FILE (it sets it on Windows only), and a native
    # run on Windows then writes faulthandler's trace there, not to stderr. The JVM
    # build ignores the variable and stays off.
    import sys

    if sys.platform == "win32":
        import faulthandler

        trace = os.environ.get(FAULT_FILE_ENV)
        if trace and BACKEND == "native":
            global _fault_file
            # kept open: faulthandler writes to its descriptor at the crash
            _fault_file = open(trace, "w")
            faulthandler.enable(file=_fault_file, all_threads=True)
        elif faulthandler.is_enabled():
            faulthandler.disable()


# The file the native run on Windows writes a faulthandler trace to (see pytest_configure above); set by native/wheel/parity_wheel.py.
FAULT_FILE_ENV = "ARCADEDB_TEST_FAULTHANDLER_FILE"
_fault_file = None


# A test still running this long gets every Java thread's stack on stderr,
# shortly before faulthandler_timeout (600 s in pyproject.toml) dumps the
# Python threads. The Python dump alone shows a test waiting inside a Java
# call and nothing about why, which is all a Windows vector-search hang left
# behind twice (humemai/arcadedb-embedded-python#10).
JAVA_DUMP_AFTER_S = float(os.environ.get("ARCADEDB_TEST_JAVA_DUMP_AFTER_S", "540"))


def dump_java_threads(reason, out=None):
    """Write every Java thread's name, state, and stack to `out` (stderr).

    Returns False when the JVM is not running, so there is nothing to dump.
    """
    import jpype

    out = out or sys.stderr
    if not jpype.isJVMStarted():
        return False
    traces = jpype.JClass("java.lang.Thread").getAllStackTraces()
    lines = [f"=== Java threads: {reason} ==="]
    for thread in traces.keySet():
        lines.append(
            f'"{thread.getName()}" daemon={thread.isDaemon()} state={thread.getState()}'
        )
        lines.extend(f"    at {frame}" for frame in traces.get(thread))
    out.write("\n".join(lines) + "\n")
    out.flush()
    return True


def _dump_java_threads_for(nodeid, capman):
    # Captured output of a test that never finishes is lost when the job is
    # killed, so the dump goes past pytest's capture, as a debugger's would.
    try:
        if capman is not None:
            with capman.global_and_fixture_disabled():
                dump_java_threads(
                    f"{nodeid} still running after {JAVA_DUMP_AFTER_S:.0f} s"
                )
        else:
            dump_java_threads(f"{nodeid} still running after {JAVA_DUMP_AFTER_S:.0f} s")
    except Exception as exc:  # the dump is evidence; it must not fail the run
        sys.stderr.write(f"Java thread dump failed: {exc!r}\n")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    capman = item.config.pluginmanager.getplugin("capturemanager")
    timer = threading.Timer(
        JAVA_DUMP_AFTER_S, _dump_java_threads_for, args=(item.nodeid, capman)
    )
    timer.daemon = True
    timer.start()
    try:
        return (yield)
    finally:
        timer.cancel()


# Shared test password used by server-mode tests. ArcadeDB requires >= 8 chars.
# Hardcoded test fixture, not a real credential.
TEST_PASSWORD = "test12345"  # nosec B105


def free_port():
    """A free local TCP port, for a server's ``http_port``.

    The server's default is the fixed port 2480, so a test that starts a server
    without choosing a port fails with "Unable to listen to a HTTP port in the
    configured port range 2480 - 2480" whenever anything else on the machine
    holds 2480. Every test that starts a server passes
    ``config={"http_port": free_port()}``. For several distinct ports at once,
    see ``_free_ports`` in test_server_wire_protocols.py.
    """
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def temp_server_root(tmp_path_factory):
    """Create a temporary server root directory (under pytest's basetemp)."""
    temp_dir = str(tmp_path_factory.mktemp("arcadedb_test_server_"))
    yield temp_dir
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)


@pytest.fixture
def temp_db_path(tmp_path_factory):
    """Create a temporary database path (under pytest's basetemp).

    pytest keeps only its last three basetemp runs, so a killed run (teardown
    never runs) leaves nothing permanent in the system temp directory. The
    explicit close and rmtree with the Windows retry stay: pytest's own cleanup
    is lazy and cannot retry a directory the JVM still holds open.
    """
    temp_dir = str(tmp_path_factory.mktemp("arcadedb_test_db_"))
    db_path = os.path.join(temp_dir, "test_db")
    yield db_path
    # Cleanup
    if os.path.exists(temp_dir):
        # Force garbage collection to release file handles (Windows fix)
        import gc

        gc.collect()

        try:
            shutil.rmtree(temp_dir)
        except PermissionError:
            # On Windows, files might still be locked by Java process
            # Wait a bit and try again
            import time

            time.sleep(0.5)
            try:
                shutil.rmtree(temp_dir)
            except PermissionError:
                # If still locked, ignore (OS will clean up temp eventually)
                pass


@pytest.fixture
def temp_db(tmp_path_factory):
    """Create a temporary database, yield it, and clean up."""
    import arcadedb

    temp_dir = str(tmp_path_factory.mktemp("arcadedb_test_db_"))
    db_path = os.path.join(temp_dir, "test_db")

    db = arcadedb.create_database(db_path)
    yield db

    # Cleanup
    # Database has is_open(), not is_closed(): the old call raised
    # AttributeError, the bare except swallowed it, and the directory was
    # removed under a still-open database, which the engine then failed to
    # flush at JVM shutdown ("Failed to allocate sparse segment component ...
    # No such file or directory", 2026-09-07). No fixture test ever closed.
    try:
        if db.is_open():
            db.close()
    except Exception as exc:  # noqa: BLE001
        # Never silent: a swallowed teardown is how the is_closed() bug hid for
        # ten months. Warn so it shows in the summary, but do not fail the test
        # that just passed for a close-time problem it did not cause.
        import warnings

        warnings.warn(f"temp_db teardown: close failed: {exc!r}", stacklevel=1)

    # Force garbage collection to release file handles (Windows fix)
    import gc

    gc.collect()

    if os.path.exists(temp_dir):
        try:
            shutil.rmtree(temp_dir)
        except PermissionError:
            # On Windows, files might still be locked by Java process
            import time

            time.sleep(0.5)
            try:
                shutil.rmtree(temp_dir)
            except PermissionError:
                pass


@pytest.fixture
def temp_dir_factory(tmp_path_factory):
    """Factory fixture to create multiple temporary directories with cleanup."""
    temp_dirs = []

    def _create_temp_dir(prefix="arcadedb_test_"):
        """Create a temporary directory and register it for cleanup."""
        temp_dir = str(tmp_path_factory.mktemp(prefix))
        temp_dirs.append(temp_dir)
        return temp_dir

    yield _create_temp_dir

    # Cleanup all created directories
    for temp_dir in temp_dirs:
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)


def pytest_unconfigure(config):
    """
    Prefer graceful JVM shutdown after pytest completes.

    The old test suite used `os._exit(0)` unconditionally because JVM shutdown
    used to hang. The suite now exits cleanly after explicit async-executor
    ownership cleanup, so graceful shutdown is the default behavior.

    `ARCADEDB_PYTEST_FORCE_EXIT=1` is retained only as an emergency override
    for debugging future shutdown regressions.
    """
    import sys

    from arcadedb.jvm import shutdown_jvm

    # Flush all output to ensure we see test results
    sys.stdout.flush()
    sys.stderr.flush()

    if os.environ.get("ARCADEDB_PYTEST_FORCE_EXIT", "0") == "1":
        os._exit(0)

    shutdown_jvm()


def pytest_sessionfinish(session, exitstatus):
    """Session finish hook."""
    pass


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Terminal summary hook."""
    pass


@pytest.fixture
def store(temp_db_path):
    """A database on disk that a test can close and open again (the ingest-integrity tests, ArcadeData/arcadedb-python#336)."""
    from tests.ingest_integrity import Store

    box = Store(temp_db_path)
    yield box
    box.close()


@pytest.fixture
def small_chunks(monkeypatch):
    """insert_many reads 7 rows at a time and a graph batch crosses 7 rows at a time (the real chunks are 10,000 and 100,000)."""
    from tests.ingest_integrity import CHUNK

    if BACKEND == "native":
        from arcadedb._native import database, extras

        monkeypatch.setattr(database, "_INSERT_MANY_CHUNK", CHUNK)
        monkeypatch.setattr(extras.NativeGraphBatch, "_BULK_CHUNK", CHUNK)
    else:
        from arcadedb import core

        monkeypatch.setattr(core, "_INSERT_MANY_CHUNK", CHUNK)
        monkeypatch.setattr(arcadedb.GraphBatch, "_BULK_CHUNK", CHUNK)


# ---------------------------------------------------------------------------------------------------------------------------------
# The known engine race of ArcadeData/arcadedb-python#409: a bounded, visible, counted rerun for tests/test_vector_read_your_writes.py.
#
# The engine of 26.11.1 can miss a vector that a commit has just returned (a graph rebuild trims it between the two phases of its commit);
# the engine fix is the open pull request ArcadeData/arcadedb#12087. The test must keep detecting the race, and a red `main` on about every
# other run hides every other regression. So the test body runs again (at most KNOWN_RACE_RERUNS more times, each on a fresh database)
# when, and only when, it failed with one of the three messages the race produces. Any other failure is raised at once, a body that fails
# every run fails, and a pass after a rerun is a UserWarning that names the issue and a junit property that native/wheel/parity_wheel.py
# counts as `flaky_race`. The tests of this block are in tests/test_known_engine_race_rerun.py.
#
# REMOVE WHEN the engine release that contains ArcadeData/arcadedb#12087 is merged and released AND tests/test_vector_read_your_writes.py has
# passed 100 consecutive scheduled runs: delete this block, its use in tests/test_vector_read_your_writes.py, tests/test_known_engine_race_rerun.py,
# the `flaky_race` counter (native/wheel/parity_wheel.py, native/wheel/report_flaky_crash.py, the FLAKY-RACE lines of the two gate awk programs in
# test-native.yml and their tests) and the paragraph in docs/modules/ROOT/pages/development/ci.adoc, then close ArcadeData/arcadedb-python#409.
# ---------------------------------------------------------------------------------------------------------------------------------
KNOWN_RACE_ISSUE = "ArcadeData/arcadedb-python#409"
# The number of reruns is a constant on purpose: no environment variable, option or marker raises it.
KNOWN_RACE_RERUNS = 2
# The junit property of a test that passed only after a rerun; its value is the number of reruns that it took.
KNOWN_RACE_PROPERTY = "flaky_race"
# (name of the exception class, pattern of its message). The class is matched by name along its bases, so this needs no import of the engine.
KNOWN_RACE_SIGNATURES = (
    # the assertion of the tests: a committed vector that the next search did not return
    ("AssertionError", re.compile(r"\d+ of \d+ committed vectors were not found")),
    # find_nearest wraps what the engine raised, so this also covers the next one on the JVM build
    ("ArcadeDBError", re.compile(r"Vector search failed")),
    # the search loaded an RID that the index returned and whose record was not readable yet
    ("ArcadeDBError", re.compile(r"Record #\d+:\d+ not found")),
)


def is_known_engine_race(exc):
    """True when `exc` is one of the three failures of the known engine race (issue 409), and nothing else."""
    text = str(exc)
    bases = {cls.__name__ for cls in type(exc).__mro__}
    return any(
        kind in bases and pattern.search(text)
        for kind, pattern in KNOWN_RACE_SIGNATURES
    )


def run_with_known_race_rerun(attempt, request=None, label="the test"):
    """Call `attempt(n)` (n counts from 1; it runs the whole test body on a fresh database) until it passes.

    A failure that is not one of the three signatures is raised at once. A known one runs the body again, at most KNOWN_RACE_RERUNS more
    times, with a UserWarning that names issue 409 and the run. The last failure is raised. When a run after the first passes and `request`
    is given, the property `flaky_race` (the number of reruns) is added to the test's junit record. Returns the number of reruns used.
    """
    import warnings

    runs = 1 + KNOWN_RACE_RERUNS
    for n in range(1, runs + 1):
        try:
            attempt(n)
        except Exception as exc:
            if not is_known_engine_race(exc):
                raise
            if n == runs:
                exc.add_note(
                    f"{KNOWN_RACE_ISSUE}: this test body failed on all {runs} runs with the known engine race"
                )
                raise
            first = (str(exc).splitlines() or [""])[0][:160]
            warnings.warn(
                f"{KNOWN_RACE_ISSUE}: {label} met the known engine race on run {n} of {runs} ({first}); "
                f"running it again on a fresh database (rerun {n} of {KNOWN_RACE_RERUNS})",
                UserWarning,
                stacklevel=2,
            )
            continue
        if n > 1 and request is not None:
            # what the record_property fixture does; the fixture itself warns on every use with the junit_family of the JVM jobs
            request.node.user_properties.append((KNOWN_RACE_PROPERTY, n - 1))
        return n - 1
