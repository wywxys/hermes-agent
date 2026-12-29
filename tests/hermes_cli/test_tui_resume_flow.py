from argparse import Namespace
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from hermes_cli import main_tui_launch, session_worktree


def _args(**overrides):
    base = {
        "continue_last": None,
        "model": None,
        "provider": None,
        "resume": None,
        "toolsets": None,
        "tui": True,
        "tui_dev": False,
    }
    base.update(overrides)
    return Namespace(**base)


def _raise_exit(rc):
    raise SystemExit(rc)


@pytest.fixture
def main_mod(monkeypatch):
    import hermes_cli.main as mod

    monkeypatch.setattr(mod, "_has_any_provider_configured", lambda: True)
    return mod


def test_exit_after_oneshot_flushes_stdio_and_calls_os_exit(
    monkeypatch, main_mod
):
    flushed = []
    exits = []

    class FakeStream:
        def __init__(self, name):
            self.name = name

        def flush(self):
            flushed.append(self.name)

    def fake_exit(rc):
        exits.append(rc)
        raise SystemExit(rc)

    monkeypatch.setattr(main_mod.sys, "stdout", FakeStream("stdout"))
    monkeypatch.setattr(main_mod.sys, "stderr", FakeStream("stderr"))
    monkeypatch.setattr(main_mod.os, "_exit", fake_exit)
    monkeypatch.setattr("logging.shutdown", lambda: None)

    with pytest.raises(SystemExit) as exc:
        main_mod._exit_after_oneshot(17)

    assert exc.value.code == 17
    assert exits == [17]
    assert flushed == ["stdout", "stderr"]


def test_launch_tui_exports_model_provider_and_toolsets(monkeypatch, main_mod):
    monkeypatch.setenv("HERMES_PYTHON", sys.executable)
    captured = {}
    active_path_during_call = None

    monkeypatch.setattr(main_tui_launch, "_make_tui_argv",
        lambda tui_dir, tui_dev, notices=None: (["node", "dist/entry.js"], Path(".")),
    )

    def fake_call(argv, cwd=None, env=None):
        nonlocal active_path_during_call
        captured.update({"argv": argv, "cwd": cwd, "env": env})
        active_path_during_call = Path(env["HERMES_TUI_ACTIVE_SESSION_FILE"])
        assert active_path_during_call.exists()
        return 1

    monkeypatch.setattr(main_mod.subprocess, "call", fake_call)

    with pytest.raises(SystemExit):
        main_mod._launch_tui(
            model="nous/hermes-test", provider="nous", toolsets="web, terminal"
        )

    env = captured["env"]
    assert env["HERMES_MODEL"] == "nous/hermes-test"
    assert env["HERMES_INFERENCE_MODEL"] == "nous/hermes-test"
    assert env["HERMES_TUI_PROVIDER"] == "nous"
    assert env["HERMES_INFERENCE_PROVIDER"] == "nous"
    assert env["HERMES_TUI_TOOLSETS"] == "web,terminal"
    active_path = Path(env["HERMES_TUI_ACTIVE_SESSION_FILE"])
    assert active_path.name.startswith("hermes-tui-active-session-")
    assert active_path.suffix == ".json"
    assert active_path_during_call == active_path
    assert not active_path.exists()
    assert env["NODE_ENV"] == "production"


def test_launch_tui_prefers_launch_cwd_over_inherited_hermes_cwd(monkeypatch, main_mod, tmp_path):
    """The directory `hermes --tui` was run from outranks an inherited HERMES_CWD.

    A shell export - or an outer `hermes --tui` - leaves HERMES_CWD naming a real but stale
    directory, and the gateway Ink's client starts runs the session in whatever it names,
    so the session reads files and completions from the wrong project (#49637).
    """
    stale = tmp_path / "stale-project"
    launch = tmp_path / "launch-project"
    stale.mkdir()
    launch.mkdir()
    monkeypatch.setenv("HERMES_PYTHON", sys.executable)
    monkeypatch.setenv("HERMES_CWD", str(stale))
    monkeypatch.chdir(launch)

    captured = {}
    monkeypatch.setattr(main_tui_launch, "_make_tui_argv",
        lambda tui_dir, tui_dev, notices=None: (["node", "dist/entry.js"], Path(".")),
    )
    monkeypatch.setattr(main_mod.subprocess, "call",
        lambda argv, cwd=None, env=None: captured.update({"env": env}) or 1,
    )

    with pytest.raises(SystemExit):
        main_mod._launch_tui()

    handed_to_tui = Path(captured["env"]["HERMES_CWD"]).resolve()
    assert handed_to_tui == launch.resolve(), "the TUI gateway must start where the user launched"
    assert handed_to_tui != stale.resolve()


def test_launch_tui_worktree_still_outranks_the_launch_cwd(monkeypatch, main_mod, tmp_path):
    """`--worktree` names an explicit destination, so it keeps precedence over the launch cwd."""
    worktree = tmp_path / "worktree"
    launch = tmp_path / "launch-project"
    worktree.mkdir()
    launch.mkdir()
    monkeypatch.setenv("HERMES_PYTHON", sys.executable)
    monkeypatch.setenv("HERMES_CWD", str(tmp_path))
    monkeypatch.chdir(launch)

    captured = {}
    monkeypatch.setattr(session_worktree, "create", lambda: {"path": str(worktree)})
    monkeypatch.setattr(main_tui_launch, "_make_tui_argv",
        lambda tui_dir, tui_dev, notices=None: (["node", "dist/entry.js"], Path(".")),
    )
    monkeypatch.setattr(main_mod.subprocess, "call",
        lambda argv, cwd=None, env=None: captured.update({"env": env}) or 1,
    )

    with pytest.raises(SystemExit):
        main_mod._launch_tui(worktree=True)

    assert captured["env"]["HERMES_CWD"] == str(worktree)
    assert captured["env"]["TERMINAL_CWD"] == str(worktree)
    assert Path(captured["env"]["HERMES_CWD"]).resolve() != launch.resolve()


@pytest.mark.parametrize("backend", ["local", "docker"])
def test_launch_tui_local_session_starts_in_launch_dir_not_terminal_cwd(monkeypatch, main_mod, tmp_path, backend):
    """A local TUI follows the classic CLI rule: the launch dir beats an absolute terminal.cwd (#84015).

    Remote backends keep terminal.cwd: the launch dir names nothing on the sandbox.
    """
    configured = tmp_path / "configured-home"
    launch = tmp_path / "launch-project"
    configured.mkdir()
    launch.mkdir()
    (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(
        f"terminal:\n  backend: {backend}\n  cwd: {configured}\n", encoding="utf-8")
    monkeypatch.delenv("TERMINAL_ENV", raising=False)
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    monkeypatch.setenv("HERMES_PYTHON", sys.executable)
    monkeypatch.setenv("HERMES_TUI_CWD", str(tmp_path))  # stale, from an outer launcher
    monkeypatch.chdir(launch)

    captured = {}
    monkeypatch.setattr(main_tui_launch, "_make_tui_argv",
        lambda tui_dir, tui_dev, notices=None: (["node", "dist/entry.js"], Path(".")),
    )
    monkeypatch.setattr(main_mod.subprocess, "call",
        lambda argv, cwd=None, env=None: captured.update({"env": env}) or 1,
    )

    with pytest.raises(SystemExit):
        main_mod._launch_tui()

    env = captured["env"]
    if backend == "local":
        assert Path(env["HERMES_TUI_CWD"]).resolve() == launch.resolve()
        assert Path(env["TERMINAL_CWD"]).resolve() == launch.resolve()
    else:
        assert "HERMES_TUI_CWD" not in env
        assert Path(env["TERMINAL_CWD"]).resolve() == configured.resolve()


@pytest.mark.parametrize("flag", ["HERMES_SAFE_MODE", "HERMES_IGNORE_USER_CONFIG"])
def test_launch_tui_bypass_without_model_refuses_before_the_tui_starts(monkeypatch, main_mod, capsys, flag):
    """`hermes --tui --safe-mode` (or an exported HERMES_IGNORE_USER_CONFIG=1) reads no profile
    default model: the owner refuses session.create with bare invalid_params, so the launcher must
    say "pass --model" before spawning the TUI, as classic chat does."""
    monkeypatch.setenv(flag, "1")
    monkeypatch.delenv("HERMES_MODEL", raising=False)
    monkeypatch.setenv("HERMES_PYTHON", sys.executable)  # never resolve a python over the real PATH
    monkeypatch.setattr(main_tui_launch, "_make_tui_argv",
                        lambda tui_dir, tui_dev, notices=None: (["node", "dist/entry.js"], Path(".")))
    spawned = []
    monkeypatch.setattr(main_mod.subprocess, "call", lambda argv, cwd=None, env=None: spawned.append(env) or 0)
    with pytest.raises(SystemExit) as exc:
        main_mod._launch_tui()
    assert exc.value.code == 1 and spawned == []
    assert "pass --model explicitly" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main_mod._launch_tui(model="stub-model")
    assert spawned and spawned[-1][flag] == "1" and spawned[-1]["HERMES_MODEL"] == "stub-model"


def test_launch_tui_missing_node_exits_1_without_spawning_child(monkeypatch, main_mod, tmp_path, capsys):
    """#177946: when Node.js is missing, _launch_tui prints a diagnostic mentioning `hermes --cli` and exits 1."""
    import pm

    prebuilt = tmp_path / "prebuilt-tui"
    entry = prebuilt / "dist" / "entry.js"
    entry.parent.mkdir(parents=True)
    entry.write_text("// stub prebuilt tui\n", encoding="utf-8")

    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    monkeypatch.setenv("HERMES_PYTHON", sys.executable)
    monkeypatch.setenv("HERMES_TUI_DIR", str(prebuilt))
    monkeypatch.delenv("HERMES_NODE", raising=False)
    monkeypatch.setattr(pm, "ensure", lambda name: SimpleNamespace(env={"PATH": ""}))

    run_calls = []
    subproc_calls = []
    monkeypatch.setattr(main_tui_launch, "_run_tui", lambda *a, **kw: run_calls.append((a, kw)) or 0)
    monkeypatch.setattr(main_tui_launch.subprocess, "call", lambda *a, **kw: subproc_calls.append((a, kw)) or 0)

    with pytest.raises(SystemExit) as exc:
        main_mod._launch_tui()

    assert exc.value.code == 1
    assert run_calls == []
    assert subproc_calls == []
    out = capsys.readouterr().out
    assert "Node.js is required for the TUI" in out
    assert "hermes --cli" in out


def test_launch_tui_missing_node_install_error_exits_1_cleanly(monkeypatch, main_mod, tmp_path, capsys):
    """#177946: InstallError from pm.ensure('node') (e.g. HERMES_DISABLE_LAZY_INSTALLS=1) degrades to the clean exit-1 diagnostic."""
    import pm

    prebuilt = tmp_path / "prebuilt-tui"
    entry = prebuilt / "dist" / "entry.js"
    entry.parent.mkdir(parents=True)
    entry.write_text("// stub prebuilt tui\n", encoding="utf-8")

    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    monkeypatch.setenv("HERMES_PYTHON", sys.executable)
    monkeypatch.setenv("HERMES_TUI_DIR", str(prebuilt))
    monkeypatch.delenv("HERMES_NODE", raising=False)
    monkeypatch.setattr(
        pm,
        "ensure",
        lambda name: (_ for _ in ()).throw(pm.InstallError(name, "lazy installs disabled")),
    )
    monkeypatch.setattr(main_tui_launch.shutil, "which", lambda bin, path=None: None)

    run_calls = []
    subproc_calls = []
    monkeypatch.setattr(main_tui_launch, "_run_tui", lambda *a, **kw: run_calls.append((a, kw)) or 0)
    monkeypatch.setattr(main_tui_launch.subprocess, "call", lambda *a, **kw: subproc_calls.append((a, kw)) or 0)

    with pytest.raises(SystemExit) as exc:
        main_mod._launch_tui()

    assert exc.value.code == 1
    assert run_calls == []
    assert subproc_calls == []
    out = capsys.readouterr().out
    assert "Node.js is required for the TUI" in out
    assert "hermes --cli" in out


def test_tui_node_bin_install_error_falls_back_to_system_path(monkeypatch, tmp_path):
    """#177946: when pm.ensure('node') raises InstallError, _tui_node_bin still accepts a system node on PATH."""
    import pm

    system_node = str(tmp_path / "node")
    monkeypatch.delenv("HERMES_NODE", raising=False)
    monkeypatch.setattr(
        pm,
        "ensure",
        lambda name: (_ for _ in ()).throw(pm.InstallError(name, "lazy installs disabled")),
    )
    monkeypatch.setattr(
        main_tui_launch.shutil,
        "which",
        lambda bin, path=None: system_node if bin == "node" and path is None else None,
    )

    assert main_tui_launch._tui_node_bin("node") == system_node


def test_ensure_tui_workspace_missing_and_unrecoverable_exits_1_with_cli_hint(monkeypatch, tmp_path, capsys):
    """#177946: unrecoverable missing ui-tui/ prints recovery steps including `hermes --cli` and exits 1."""
    missing = tmp_path / "ui-tui"
    monkeypatch.setattr(main_tui_launch, "_restore_tui_workspace", lambda path: False)

    with pytest.raises(SystemExit) as exc:
        main_tui_launch._ensure_tui_workspace(missing)

    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "TUI workspace is missing" in err
    assert "hermes --cli" in err


@pytest.mark.parametrize(
    ("stdin_tty", "stdout_tty"),
    [(False, False), (False, True), (True, False)],
)
def test_resolve_use_tui_non_tty_falls_back_for_ambient_prefs_only(monkeypatch, stdin_tty, stdout_tty):
    """#177946: ambient TUI preferences fall back to classic CLI if stdin or stdout is not a TTY; explicit flags stay True."""
    monkeypatch.setattr(main_tui_launch.sys, "stdin", SimpleNamespace(isatty=lambda: stdin_tty))
    monkeypatch.setattr(main_tui_launch.sys, "stdout", SimpleNamespace(isatty=lambda: stdout_tty))

    # Ambient HERMES_TUI=1 falls back to classic CLI when non-TTY.
    monkeypatch.setenv("HERMES_TUI", "1")
    assert main_tui_launch._resolve_use_tui(Namespace(cli=False, tui=False, tui_native=False)) is False

    # Ambient display.interface: tui falls back to classic CLI when non-TTY.
    monkeypatch.delenv("HERMES_TUI", raising=False)
    (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(
        "display:\n  interface: tui\n", encoding="utf-8"
    )
    assert main_tui_launch._resolve_use_tui(Namespace(cli=False, tui=False, tui_native=False)) is False

    # Explicit --tui and --tui-native still select TUI even when non-TTY.
    assert main_tui_launch._resolve_use_tui(Namespace(cli=False, tui=True, tui_native=False)) is True
    assert main_tui_launch._resolve_use_tui(Namespace(cli=False, tui=False, tui_native=True)) is True


def test_resolve_use_tui_tty_enables_ambient_prefs_and_cli_overrides(monkeypatch):
    """#177946: with both stdin and stdout as TTYs, ambient HERMES_TUI=1 / display.interface: tui enable TUI and --cli overrides."""
    tty = SimpleNamespace(isatty=lambda: True)
    monkeypatch.setattr(main_tui_launch.sys, "stdin", tty)
    monkeypatch.setattr(main_tui_launch.sys, "stdout", tty)

    monkeypatch.setenv("HERMES_TUI", "1")
    assert main_tui_launch._resolve_use_tui(Namespace(cli=False, tui=False, tui_native=False)) is True
    assert main_tui_launch._resolve_use_tui(Namespace(cli=True, tui=False, tui_native=False)) is False

    monkeypatch.delenv("HERMES_TUI", raising=False)
    (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(
        "display:\n  interface: tui\n", encoding="utf-8"
    )
    assert main_tui_launch._resolve_use_tui(Namespace(cli=False, tui=False, tui_native=False)) is True
    assert main_tui_launch._resolve_use_tui(Namespace(cli=True, tui=False, tui_native=False)) is False


def test_make_tui_argv_source_checkout_install_error_without_bundle_exits_1(monkeypatch, tmp_path, capsys):
    """#177946: source checkout without dist/entry.js exits 1 with hermes --cli hint on PM InstallError."""
    from hermes_cli import source_build
    from pm import InstallError

    tui_dir = tmp_path / "ui-tui"
    tui_dir.mkdir()
    (tui_dir / "package.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(main_tui_launch, "_find_bundled_tui", lambda: None)
    monkeypatch.setattr(main_tui_launch, "_tui_need_rebuild", lambda _d: True)
    monkeypatch.delenv("HERMES_TUI_DIR", raising=False)

    def _refuse_env():
        raise InstallError("pnpm", "not installed and lazy installs are disabled")

    monkeypatch.setattr(source_build, "source_build_env", _refuse_env)

    with pytest.raises(SystemExit) as exc:
        main_tui_launch._make_tui_argv(tui_dir, tui_dev=False)

    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "hermes --cli" in err
