"""Find agent CLIs on the machine the backend runs on (only when the user asks: "Search this computer").

The result only says what is there: installed (bool), a version number, logged_in (True / False / None when it
can't be told cheaply, e.g. a login kept in the OS keychain) and whether Tensorizer's adapter is experimental.
Executable paths stay on the server (`executable()`), and no file contents or keys are ever read or returned.
"""

from __future__ import annotations

import re
import shutil  # noqa: F401 - kept at module scope so tests can monkeypatch scan.shutil
import subprocess
import sys  # noqa: F401 - kept at module scope so tests can monkeypatch scan.sys
from pathlib import Path

from . import registry

VERSION_TIMEOUT_S = 5.0
_VERSION = re.compile(r"\d+\.\d+(?:\.\d+)?(?:[-.][0-9A-Za-z]+)?")

_found: dict[str, str] = {}  # id → executable path, from the last scan (server-side only)


def _version(path: str) -> str | None:
    """`<cli> --version`, reduced to the version number (so no paths or banners leak)."""
    try:
        out = subprocess.run(
            [path, "--version"],
            capture_output=True,
            text=True,
            timeout=VERSION_TIMEOUT_S,
            stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    m = _VERSION.search(out.stdout or out.stderr or "")
    return m.group(0)[:32] if m else None


def _keychain_item(service: str) -> bool:
    """Is there a macOS Keychain item for `service`? `security find-generic-password` without -w prints only its
    attributes (never the password), so this needs no Keychain permission prompt."""
    try:
        done = subprocess.run(
            ["security", "find-generic-password", "-s", service],
            capture_output=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0


def logged_in(cli_id: str) -> bool | None:
    """True: logged in or API-key variable set; False: explicitly not logged in; None: unknown."""
    plugin = registry.get(cli_id)
    if plugin is None:
        return None
    return plugin.check_login(executable(cli_id))


def scan() -> list[dict]:
    """Every registered agent plugin with its status (JSON-safe: booleans, a version number, labels)."""
    out = []
    for plugin in registry.all_plugins():
        path = plugin.find_executable()
        if path:
            _found[plugin.id] = path
        else:
            _found.pop(plugin.id, None)
        out.append(
            {
                "id": plugin.id,
                "label": plugin.label,
                "installed": path is not None,
                "version": _version(path) if path else None,
                "logged_in": plugin.check_login(path) if path else False,
                "experimental": plugin.experimental,
                "docs": plugin.docs,
                "models": plugin.list_models(path) if path else list(plugin.models),
            }
        )
    return out


def executable(cli_id: str) -> str | None:
    """Where the CLI is (from the last scan, else looked up now)."""
    if cli_id in _found and Path(_found[cli_id]).exists():
        return _found[cli_id]
    plugin = registry.get(cli_id)
    path = plugin.find_executable() if plugin else None
    if path:
        _found[cli_id] = path
    return path
