"""Agent plugin registry (built-in adapters plus optional `tensorizer.agents` entry points)."""

from __future__ import annotations

from importlib import metadata

from .base import AgentPlugin

_plugins: dict[str, AgentPlugin] = {}
_loaded = False


def _ensure_loaded() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    from . import antigravity, claude_code, codex, opencode

    for plugin in (claude_code.PLUGIN, antigravity.PLUGIN, codex.PLUGIN, opencode.PLUGIN):
        _plugins.setdefault(plugin.id, plugin)
    try:
        eps = metadata.entry_points(group="tensorizer.agents")
    except Exception:  # noqa: BLE001 - optional third-party discovery should never break startup
        return
    for ep in eps:
        try:
            obj = ep.load()
            plugin = obj() if isinstance(obj, type) else obj
            if isinstance(plugin, AgentPlugin):
                _plugins.setdefault(plugin.id, plugin)
        except Exception:  # noqa: BLE001 - skip broken third-party plugins
            continue


def register(plugin: AgentPlugin) -> None:
    """Register (or replace) an agent plugin by id."""
    _ensure_loaded()
    _plugins[plugin.id] = plugin


def unregister(agent_id: str) -> AgentPlugin | None:
    """Remove a registered agent plugin by id."""
    _ensure_loaded()
    return _plugins.pop(agent_id, None)


def all_plugins() -> list[AgentPlugin]:
    """All registered agent plugins in display order."""
    _ensure_loaded()
    return list(_plugins.values())


def get(agent_id: str) -> AgentPlugin | None:
    """Look up an agent plugin by id."""
    _ensure_loaded()
    return _plugins.get(agent_id)


def ids() -> tuple[str, ...]:
    """Registered plugin ids."""
    _ensure_loaded()
    return tuple(_plugins)
