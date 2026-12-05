"""Plugin adapters that let the AI Assistant drive different coding agents on one problem's workspace.

Every agent implements `base.AgentPlugin` (or `base.CliAgentPlugin` for subprocess CLIs) and registers itself in
`registry.py` (or via a `tensorizer.agents` entry point). `agent.chat` adds session/files/problem around them, so all
agents look the same to the page.

- base, registry: the `AgentPlugin` / `CliAgentPlugin` interfaces, `TurnContext`, and plugin discovery.
- claude_code: Claude Code through the Claude Agent SDK (this machine's login, or an API key / OpenRouter).
- antigravity, codex, opencode: subprocess CLI plugins wired to Tensorizer's MCP server (`mcp_server.py`) with a
  token scoped to the chat's workspace (OpenCode remains experimental).
- scan: probes every registered plugin on this machine (installed, version, login status).
"""
