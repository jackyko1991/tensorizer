"""Common plugin interface for local coding agents (SDK or CLI subprocess)."""

from __future__ import annotations

import asyncio
import re
import shutil
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_CLI_MODEL = re.compile(r"^[\w./:~@-]{1,100}$")  # a model name a CLI may get on its command line


@dataclass(frozen=True)
class TurnContext:
    """Everything an agent plugin needs to run one user turn."""

    session: Any
    message: str
    model: str | None
    system_prompt: str
    max_turns: int
    client_id: str
    work_dir: Path
    run_tool: Callable[[dict], Awaitable[tuple[str, bool]]]
    sink: asyncio.Queue
    mcp_base: str | None = None
    api_key: str | None = None
    provider: str = "anthropic"
    secrets: list[str] = field(default_factory=list)
    api_mode: bool = False


@dataclass
class CliSpec:
    """Per-turn launch configuration returned by `CliAgentPlugin.prepare_turn`."""

    argv: list[str]
    prompt: str
    mapper: Any
    env: dict[str, str] = field(default_factory=dict)
    cleanup: Callable[[], None] | None = None


class AgentPlugin(ABC):
    """Base plugin contract for coding agents wired into Tensorizer's AI Assistant."""

    id: str
    label: str
    commands: tuple[str, ...]
    docs: str
    experimental: bool = False
    models: tuple[str, ...] = ()
    needs_mcp: bool = True

    def find_executable(self) -> str | None:
        for name in self.commands:
            if path := shutil.which(name):
                return path
        return None

    def check_login(self, exe: str | None) -> bool | None:
        return None

    def list_models(self, exe: str | None) -> list[str]:
        return list(self.models)

    def resolve_model(self, model: str | None) -> str | None:
        if self.models:
            return model if model in self.models else self.models[0]
        return model if model and _CLI_MODEL.match(model) else None

    @abstractmethod
    def run(self, ctx: TurnContext, exe: str | None) -> AsyncIterator[dict]:
        """Execute one turn and yield panel NDJSON events."""


class CliAgentPlugin(AgentPlugin):
    """Base plugin for CLI agents run as subprocesses with Tensorizer's MCP server."""

    def resolve_model(self, model: str | None) -> str | None:
        return model if model and _CLI_MODEL.match(model) else None

    @abstractmethod
    def prepare_turn(self, ctx: TurnContext, exe: str, prompt: str, mcp_url: str) -> CliSpec:
        """Build the subprocess command, environment, stdin prompt, event mapper, and optional cleanup."""

    async def run(self, ctx: TurnContext, exe: str | None) -> AsyncIterator[dict]:
        from .. import agent, mcp_server
        from . import cli

        assert exe is not None and ctx.mcp_base is not None
        s = ctx.session
        if s.cli_agent != self.id:  # a different CLI can't resume another one's conversation
            s.cli_session, s.cli_agent = None, self.id
        token = mcp_server.session_token(s.id, ctx.client_id)
        mcp_url = f"{ctx.mcp_base.rstrip('/')}/mcp/{token}"
        first = s.cli_session is None
        rules = (
            f"{ctx.system_prompt}\n\nTo render the problem, call the MCP tool "
            "`run_problem` of the `tensorizer` server (shell commands are disabled); to ask the user a "
            "multiple-choice question, call its `ask_user` tool.\n\n---\n\n"
        )
        prompt = (rules if first else "") + ctx.message
        spec = self.prepare_turn(ctx, exe, prompt, mcp_url)
        try:
            async for event in cli.run(
                spec.argv,
                s.workspace,
                spec.env,
                spec.prompt,
                spec.mapper,
                ctx.sink,
                [*ctx.secrets, token],
                self.label,
            ):
                yield event
        finally:
            s.cli_session = getattr(spec.mapper, "session", None) or s.cli_session
            if spec.cleanup is not None:
                spec.cleanup()
            mcp_server.revoke(token)
            agent._persist(s)
