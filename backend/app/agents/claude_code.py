"""Claude Code adapter: the Claude Agent SDK driving the Claude Code CLI on one problem's workspace.

Read / Write / Edit / Glob / Grep confined to the workspace folder, plus `run_problem` as an in-process MCP tool.
Used for the LOCAL mode (this machine's own Claude Code login) and the API mode (the visitor's Anthropic key, or an
OpenRouter key through OpenRouter's Anthropic-compatible endpoint), which differ only in `env`.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path

from .base import AgentPlugin, TurnContext

MODELS = ("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5")
# OpenRouter through its Anthropic-compatible endpoint, as documented for Claude Code:
# https://openrouter.ai/docs/guides/guides/claude-code-integration (ids from GET https://openrouter.ai/api/v1/models)
OPENROUTER_BASE = "https://openrouter.ai/api"
OPENROUTER_MODELS = ("anthropic/claude-opus-5.5", "anthropic/claude-sonnet-5.5", "anthropic/claude-haiku-5.5")
PROVIDERS = {"anthropic": list(MODELS), "openrouter": list(OPENROUTER_MODELS)}


def _inside(path: str, root: Path) -> bool:
    try:
        return Path(path).resolve().is_relative_to(root.resolve())
    except (OSError, ValueError):
        return False


def short(data: dict) -> dict:
    """Tool inputs for display: long strings (whole files) trimmed."""
    return {k: (v[:300] + "…" if isinstance(v, str) and len(v) > 300 else v) for k, v in data.items()}


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
    return json.dumps(content)[:2000]


async def run(
    s,
    message: str,
    *,
    model: str,
    env: dict[str, str],
    system_prompt: str,
    max_turns: int,
    run_tool: Callable[[dict], Awaitable[tuple[str, bool]]],
    sink: asyncio.Queue,
    secrets: list[str],
    login_hint: str,
) -> AsyncIterator[dict]:
    """One turn. Yields text, tool, tool_result, run (via `sink`), done {cost_usd} or error."""
    from claude_agent_sdk import (
        AssistantMessage,
        ClaudeAgentOptions,
        ClaudeSDKClient,
        ResultMessage,
        TextBlock,
        ToolResultBlock,
        ToolUseBlock,
        UserMessage,
        create_sdk_mcp_server,
        tool,
    )
    from claude_agent_sdk.types import PermissionResultAllow, PermissionResultDeny, StreamEvent

    @tool(
        "run_problem",
        "Render the problem with the current files (and optional parameter overrides). "
        "Returns the terminal output and whether an animation/plot was produced.",
        {"type": "object", "properties": {"params": {"type": "object"}}},
    )
    async def run_problem(args: dict) -> dict:
        text, is_error = await run_tool(args.get("params") or {})
        return {"content": [{"type": "text", "text": text}], **({"is_error": True} if is_error else {})}

    @tool(
        "ask_user",
        "Ask the user a multiple-choice question in the chat when a decision is theirs. Give 2-4 short options "
        "(a few words each); they can also type their own answer. Then end your turn: the answer arrives as the "
        "next message.",
        {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "options": {"type": "array", "items": {"type": "string"}},
                "multi": {"type": "boolean", "description": "true: the user may pick several options"},
            },
            "required": ["question", "options"],
        },
    )
    async def ask_user(args: dict) -> dict:
        from ..agent import ask_in_session

        text, is_error = ask_in_session(s, args.get("question", ""), args.get("options") or [], bool(args.get("multi")))
        return {"content": [{"type": "text", "text": text}], **({"is_error": True} if is_error else {})}

    async def can_use_tool(name: str, data: dict, _context) -> PermissionResultAllow | PermissionResultDeny:
        path = data.get("file_path") or data.get("path") or data.get("notebook_path")
        if path is not None and not _inside(path, s.workspace):
            return PermissionResultDeny(message="Only the files of this problem can be read or changed.")
        return PermissionResultAllow(updated_input=data)

    options = ClaudeAgentOptions(
        cwd=str(s.workspace),
        tools=["Read", "Write", "Edit", "Glob", "Grep"],
        disallowed_tools=["Bash", "WebFetch", "WebSearch", "Task"],
        allowed_tools=["mcp__tensorizer__run_problem", "mcp__tensorizer__ask_user"],
        mcp_servers={"tensorizer": create_sdk_mcp_server("tensorizer", tools=[run_problem, ask_user])},
        can_use_tool=can_use_tool,
        permission_mode="default",
        system_prompt={"type": "preset", "preset": "claude_code", "append": system_prompt},
        model=model,
        max_turns=max_turns,
        include_partial_messages=True,
        setting_sources=[],
        resume=s.claude_session,
        env=env,
    )

    def scrub(text: str) -> str:
        for secret in secrets:
            if secret:
                text = text.replace(secret, "***")
        return text

    async def drive() -> None:
        try:
            async with ClaudeSDKClient(options=options) as client:
                await client.query(message)
                async for m in client.receive_response():
                    await sink.put(("sdk", m))
        except Exception as e:  # noqa: BLE001 - shown to the user, never contains the key
            text = scrub(str(e))
            if "logged in" in text.lower() or "auth" in text.lower():
                text += login_hint
            await sink.put({"type": "error", "message": text[:500]})
        finally:
            await sink.put(None)

    task = asyncio.create_task(drive())
    try:
        while (item := await sink.get()) is not None:
            if isinstance(item, dict):
                yield item
                continue
            m = item[1]
            if isinstance(m, StreamEvent):
                ev = m.event
                if ev.get("type") == "content_block_delta" and ev.get("delta", {}).get("type") == "text_delta":
                    yield {"type": "text", "delta": ev["delta"]["text"]}
            elif isinstance(m, AssistantMessage):
                for b in m.content:
                    if isinstance(b, ToolUseBlock):
                        yield {"type": "tool", "id": b.id, "name": b.name, "input": short(b.input)}
                    elif isinstance(b, TextBlock) and not options.include_partial_messages:
                        yield {"type": "text", "delta": b.text}
            elif isinstance(m, UserMessage) and isinstance(m.content, list):
                for b in m.content:
                    if isinstance(b, ToolResultBlock):
                        yield {
                            "type": "tool_result",
                            "id": b.tool_use_id,
                            "ok": not b.is_error,
                            "text": text_of(b.content)[:2000],
                        }
            elif isinstance(m, ResultMessage):
                s.claude_session = m.session_id
                yield {"type": "done", "cost_usd": m.total_cost_usd}
    finally:
        task.cancel()  # the visitor pressed stop or closed the tab: end Claude Code too


def _bundled_claude() -> str | None:
    """The Claude Code CLI shipped inside claude-agent-sdk."""
    try:
        import claude_agent_sdk
    except ImportError:
        return None
    for p in sorted((Path(claude_agent_sdk.__file__).parent / "_bundled").glob("claude*")):
        if p.is_file():
            return str(p)
    return None


def _claude_account() -> bool:
    """Claude Code's config (~/.claude.json, or .claude.json in CLAUDE_CONFIG_DIR) names the signed-in account
    under "oauthAccount" after `claude` /login. Only the key's presence is read."""
    folder = os.environ.get("CLAUDE_CONFIG_DIR")
    path = Path(folder) / ".claude.json" if folder else Path.home() / ".claude.json"
    try:
        with open(path, encoding="utf-8") as f:
            return bool(json.load(f).get("oauthAccount"))
    except (OSError, ValueError, AttributeError):
        return False


class ClaudeCodePlugin(AgentPlugin):
    id = "claude-code"
    label = "Claude Code"
    commands = ("claude",)
    docs = "https://docs.claude.com/en/docs/claude-code"
    experimental = False
    models = MODELS
    needs_mcp = False

    def find_executable(self) -> str | None:
        return super().find_executable() or _bundled_claude()

    def check_login(self, exe: str | None) -> bool | None:
        from . import scan

        cfg = Path(os.environ["CLAUDE_CONFIG_DIR"]) if os.environ.get("CLAUDE_CONFIG_DIR") else Path.home() / ".claude"
        if (cfg / ".credentials.json").is_file() or bool(os.environ.get("ANTHROPIC_API_KEY")):
            return True
        if _claude_account():  # a subscription login (on macOS its token is in the Keychain, not in a file)
            return True
        if sys.platform == "darwin":
            return True if scan._keychain_item("Claude Code-credentials") else None
        return False

    async def run(self, ctx: TurnContext, exe: str | None) -> AsyncIterator[dict]:
        env = {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "CLAUDE_CONFIG_DIR": str(ctx.work_dir / ".claude")}
        if not ctx.api_mode:
            env.pop("CLAUDE_CONFIG_DIR")  # use this machine's own Claude Code login
        elif ctx.provider == "openrouter":  # exactly the variables OpenRouter documents for Claude Code
            env.update(
                ANTHROPIC_BASE_URL=OPENROUTER_BASE,
                ANTHROPIC_AUTH_TOKEN=ctx.api_key or "",
                ANTHROPIC_API_KEY="",
            )
        else:
            env["ANTHROPIC_API_KEY"] = ctx.api_key or ""  # the visitor's key, for this chat's Claude Code process only
        hint = (
            " — check the API key in the Agent settings."
            if ctx.api_mode
            else " — Claude Code isn't logged in on this computer; switch the Agent to API and enter a key."
        )
        async for event in run(
            ctx.session,
            ctx.message,
            model=ctx.model or MODELS[0],
            env=env,
            system_prompt=ctx.system_prompt,
            max_turns=ctx.max_turns,
            run_tool=ctx.run_tool,
            sink=ctx.sink,
            secrets=ctx.secrets,
            login_hint=hint,
        ):
            yield event


PLUGIN = ClaudeCodePlugin()
