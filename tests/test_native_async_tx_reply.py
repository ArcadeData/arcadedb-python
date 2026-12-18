"""The async ``transaction`` scope of the native build commits only on an explicit success reply (#693).

The block runs in a Python callback that the engine calls from an async writer. A callback that fails before it writes anything (a
Ctrl-C raised as Python enters it) leaves no reply, and no reply is also what the callback used to leave on success, so the engine
committed the half-done block. conftest.py collects this file on the native backend only (the upcall exists there only).
"""

import threading

import pytest

from arcadedb._native import extras

TIMEOUT = 30


@pytest.fixture
def items_db(temp_db):
    temp_db.command("sql", "CREATE DOCUMENT TYPE Item")
    return temp_db


def _count(db):
    return int(db.query("sql", "SELECT count(*) AS c FROM Item").first().get("c"))


def test_the_block_callback_replies_success_explicitly(items_db, monkeypatch):
    registered = []
    original = extras._register
    monkeypatch.setattr(
        extras, "_register", lambda fn: (registered.append(fn), original(fn))[1]
    )
    async_exec = items_db.async_executor()
    async_exec.transaction(lambda: None)
    async_exec.wait_completion(TIMEOUT * 1000)
    async_exec.close()
    assert registered[0]({}) == {"ok": True}


def test_a_block_that_leaves_no_reply_is_rolled_back(items_db, monkeypatch):
    original = extras._register
    calls = []

    def register(fn):
        calls.append(fn)
        if len(calls) > 1:  # the block's own callback is the first registration
            return original(fn)

        def no_reply(message):
            fn(
                message
            )  # the block did its work, then the callback ended without writing a reply
            return None

        return original(no_reply)

    monkeypatch.setattr(extras, "_register", register)
    failed = threading.Event()
    errors = []

    def on_error(exc):
        errors.append(exc)
        failed.set()

    async_exec = items_db.async_executor()
    async_exec.transaction(
        lambda: items_db.command("sql", "INSERT INTO Item SET n = 1"),
        retries=1,
        error_callback=on_error,
    )
    assert failed.wait(TIMEOUT)
    async_exec.wait_completion(TIMEOUT * 1000)
    async_exec.close()
    assert len(errors) == 1
    assert _count(items_db) == 0
