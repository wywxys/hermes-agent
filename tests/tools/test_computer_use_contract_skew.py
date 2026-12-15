"""cua-driver daemon/client contract skew diagnostics (#166851, #170085, #167020)."""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tools.computer_use import cua_backend_driver as driver
from tools.computer_use import cua_backend_session as session_mod
from tools.computer_use import doctor
from tools.computer_use.cua_backend_session import (
    _NO_JSON,
    _CuaDriverSession,
    _flatten_exception,
    _read_stderr_tail,
    cli_json,
    describe_setup_error,
)

SKEW = "cua-driver-rs: invalid daemon response: incompatible daemon: contract version 0.9.0 does not match SDK 0.8.0"


def test_contract_skew_message_extracts_versions_and_remediation():
    msg = driver.contract_skew_message(SKEW, "/x/cua-driver")
    assert msg is not None
    assert "daemon speaks contract 0.9.0" in msg and "SDK contract 0.8.0" in msg
    assert "/x/cua-driver" in msg and "cua-driver stop" in msg and "HERMES_CUA_DRIVER_CMD" in msg


@pytest.mark.parametrize("text", [None, "", "permission denied", "contract version"])
def test_contract_skew_message_ignores_unrelated(text):
    assert driver.contract_skew_message(text) is None


@pytest.mark.parametrize(
    ("raw", "expected_daemon", "expected_sdk"),
    [
        ("contract version 0.9.0 does not match SDK 0.8.0.", "0.9.0", "0.8.0"),
        ("contract version v0.9.0-rc.1 does not match SDK v0.8.0+build.2.", "0.9.0-rc.1", "0.8.0+build.2"),
        ("contract version '0.9.0' does not match SDK '0.8.0'", "0.9.0", "0.8.0"),
        ("Contract Version 1.2 does not match SDK version 1.1", "1.2", "1.1"),
    ],
)
def test_contract_skew_message_variants_and_idempotency(raw, expected_daemon, expected_sdk):
    msg = driver.contract_skew_message(raw, "   ")
    assert msg is not None
    assert f"contract {expected_daemon} but" in msg
    assert f"SDK contract {expected_sdk}." in msg
    assert "()" not in msg
    assert driver.contract_skew_message(msg) is None


def test_runtime_contract_status_surfaces_skew_from_manifest_failure():
    proc = SimpleNamespace(returncode=1, stdout="", stderr=SKEW + "\n")
    fake_cb = SimpleNamespace(_run_driver=lambda *a, **k: proc)
    with patch.object(driver, "_cb", lambda: fake_cb):
        st = driver.cua_driver_runtime_contract_status("/bin/cua-driver")
    assert st["ready"] is False and "contract skew" in st["reason"] and "0.9.0" in st["reason"]


def test_runtime_contract_status_other_failure_and_whitespace_stderr():
    proc = SimpleNamespace(returncode=1, stdout="", stderr="boom\n")
    with patch.object(driver, "_cb", lambda: SimpleNamespace(_run_driver=lambda *a, **k: proc)):
        assert driver.cua_driver_runtime_contract_status("/bin/x")["reason"] == "boom"

    blank_err = SimpleNamespace(returncode=1, stdout="stdout fallback\n", stderr="   \n  ")
    with patch.object(driver, "_cb", lambda: SimpleNamespace(_run_driver=lambda *a, **k: blank_err)):
        assert driver.cua_driver_runtime_contract_status("/bin/x")["reason"] == "stdout fallback"


def test_flatten_unwraps_nested_groups_and_dedupes():
    inner = ValueError("real")
    group = BaseExceptionGroup("unhandled errors in a TaskGroup", [ExceptionGroup("x", [inner, inner]), OSError("b")])
    assert _flatten_exception(group) == [inner, group.exceptions[1]]
    assert _flatten_exception(inner) == [inner]


def test_describe_setup_error_hides_taskgroup_wrapper():
    exc = ExceptionGroup("unhandled errors in a TaskGroup", [RuntimeError("connection closed")])
    text = describe_setup_error(exc, "some stderr line")
    assert "TaskGroup" not in text and "RuntimeError: connection closed" in text and "some stderr line" in text


def test_describe_setup_error_detects_skew_in_stderr_only():
    exc = ExceptionGroup("unhandled errors in a TaskGroup", [RuntimeError("Connection closed")])
    text = describe_setup_error(exc, "x\n" + SKEW, "/bin/cua-driver")
    assert "contract skew" in text and "0.9.0" in text and "TaskGroup" not in text


def test_describe_setup_error_plain_and_none_stderr():
    assert describe_setup_error(RuntimeError("nope")) == "RuntimeError: nope"
    assert describe_setup_error(RuntimeError("nope"), None) == "RuntimeError: nope"


def test_read_stderr_tail_bounded_subprocess_stringio_and_closed():
    # Real subprocess writing directly to the TemporaryFile fd (mirrors stdio_client child).
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as fh:
        subprocess.run(
            [sys.executable, "-c", f"import sys; sys.stderr.write('x' * 5000 + '\\n{SKEW}\\n')"],
            stderr=fh,
            check=True,
        )
        tail = _read_stderr_tail(fh, limit=250)
        assert len(tail) <= 250
        assert SKEW in tail

    # Closed handle never raises.
    closed_fh = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
    closed_fh.close()
    assert _read_stderr_tail(closed_fh) == ""

    # Pure text stream without .buffer falls back cleanly.
    assert _read_stderr_tail(io.StringIO("abcdef"), limit=3) == "def"


def test_cli_json_fast_fails_on_skew_without_false_positive_on_valid_json():
    with pytest.raises(RuntimeError, match="cua-driver contract skew"):
        cli_json("", SKEW, "get_window_state")
    assert cli_json("", "transient eagain", "get_window_state") is _NO_JSON
    screen_json = json.dumps({"tree_markdown": SKEW})
    assert cli_json(screen_json, "", "get_window_state") == {"tree_markdown": SKEW}


def test_start_raises_actionable_error_for_skew(monkeypatch):
    s = _CuaDriverSession.__new__(_CuaDriverSession)
    s._transport_generation = 0
    s._bridge = SimpleNamespace(_loop=object())  # type: ignore[assignment]

    async def fake_lifecycle(self):  # what a failed startup leaves behind
        self._startup_command = "/opt/pinned/cua-driver"
        self._setup_error = ExceptionGroup("unhandled errors in a TaskGroup", [RuntimeError("closed")])
        self._startup_stderr = SKEW
        self._ready_event.set()

    monkeypatch.setattr(_CuaDriverSession, "_lifecycle_coro", fake_lifecycle)
    monkeypatch.setattr(driver, "resolve_cua_driver_cmd", lambda *a, **k: "/bin/other")
    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe",
                        lambda coro, loop: (asyncio.run(coro), object())[1])
    with pytest.raises(RuntimeError) as ei:
        s._start_lifecycle_locked()
    assert "contract skew" in str(ei.value) and "TaskGroup" not in str(ei.value)
    assert "/opt/pinned/cua-driver" in str(ei.value)
    assert isinstance(ei.value.__cause__, ExceptionGroup)


@pytest.mark.parametrize("mode", ["normal", "fail_init", "no_errlog"])
def test_lifecycle_errlog_cleanup_and_oserror_fallback(mode):
    created: list[io.TextIOWrapper] = []
    real_open = session_mod._open_errlog

    def spy_open():
        if mode == "no_errlog":
            return None
        fh = real_open()
        assert fh is not None
        created.append(fh)
        return fh

    session = _CuaDriverSession(SimpleNamespace(_loop=None))  # type: ignore[arg-type]
    seen_kwargs: list[dict] = []

    async def drive():
        with patch.object(session_mod, "_open_errlog", side_effect=spy_open), \
             patch("tools.computer_use.cua_backend_driver.resolve_cua_driver_cmd", return_value="/bin/cua-driver"), \
             patch("tools.computer_use.cua_backend_driver._resolve_mcp_invocation",
                   return_value=("/bin/cua-driver", ["mcp"])), \
             patch("tools.computer_use.cua_backend.sandbox_mcp_invocation", return_value=None), \
             patch("mcp.StdioServerParameters", return_value=MagicMock()), \
             patch("mcp.client.stdio.stdio_client") as mock_stdio, \
             patch("mcp.ClientSession") as mock_client:

            def fake_stdio(params, **kwargs):
                seen_kwargs.append(kwargs)
                cm = MagicMock()
                errlog = kwargs.get("errlog")
                if mode == "fail_init" and errlog is not None:
                    errlog.write(SKEW + "\n")
                    errlog.flush()
                cm.__aenter__ = AsyncMock(return_value=(MagicMock(), MagicMock()))
                cm.__aexit__ = AsyncMock(return_value=None)
                return cm

            mock_stdio.side_effect = fake_stdio
            live = MagicMock()
            if mode == "fail_init":
                live.initialize = AsyncMock(
                    side_effect=ExceptionGroup("unhandled errors in a TaskGroup", [RuntimeError("Connection closed")]))
            else:
                live.initialize = AsyncMock()
                live.list_tools = AsyncMock(return_value=MagicMock(tools=[]))
            mock_client.return_value.__aenter__ = AsyncMock(return_value=live)
            mock_client.return_value.__aexit__ = AsyncMock(return_value=None)

            async def stop_once_ready():
                while session._shutdown_event is None or not session._ready_event.is_set():
                    await asyncio.sleep(0)
                session._shutdown_event.set()

            stopper = asyncio.create_task(stop_once_ready())
            try:
                if mode == "fail_init":
                    with pytest.raises(ExceptionGroup):
                        await session._lifecycle_coro()
                else:
                    await session._lifecycle_coro()
            finally:
                stopper.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await stopper

    asyncio.run(drive())
    if mode == "no_errlog":
        assert created == [] and seen_kwargs == [{}]
    else:
        assert len(created) == 1 and created[0].closed
        assert "errlog" in seen_kwargs[0]
    if mode == "fail_init":
        assert SKEW in session._startup_stderr
    else:
        assert session._startup_stderr == ""


def test_doctor_prints_skew_remediation(monkeypatch, capsys):
    monkeypatch.setattr(driver, "resolve_cua_driver_cmd", lambda override=None: "/bin/cua-driver")

    def boom(*a, **k):
        raise RuntimeError(f"cua-driver mcp produced no response for 'initialize'. stderr tail: ['{SKEW}']")
    monkeypatch.setattr(doctor, "_drive_health_report", boom)
    assert doctor.run_doctor() == 2
    err = capsys.readouterr().err
    assert "contract skew" in err and "0.9.0" in err and "hermes computer-use install" in err


def test_mcp_rpc_survives_broken_stdin_and_reports_stderr():
    class In:
        def write(self, _): raise BrokenPipeError()
        def flush(self): pass
    proc = SimpleNamespace(stdin=In(), stdout=SimpleNamespace(readline=lambda: ""),
                           stderr=SimpleNamespace(read=lambda: SKEW + "\n"))
    with pytest.raises(RuntimeError, match="does not match SDK"):
        doctor._mcp_rpc(proc, 1, "initialize", {})  # type: ignore[arg-type]
