"""Antigravity CLI (`agy`) adapter.

Command (https://antigravity.google/docs/cli/headless):

    agy --input-format stream-json --output-format stream-json --disable-slash-commands
        --settings <settings_file> [--model <slug>] [--conversation <id>]

The prompt goes in on stdin as a single NDJSON user event (`{"event": "user", "message": {"content": ...}}`), and
stdin is closed so `agy` runs one turn and exits. Per-session settings live outside the workspace in
`WORK_ROOT/<session>/antigravity-settings.json` (`accept-edits`, `allowNonWorkspaceAccess: false`, `mcp(tensorizer/*)`
allowed, shell/web denied); the per-turn MCP URL is written to `<workspace>/.agents/mcp_config.json` with `run_problem`
eager-loaded and cleaned up when the turn ends.

stream-json events: `init` {conversation_id, init}, `step_update` {step_update: {conversation_id, step_index, state,
step_type, text_delta, tool_name, tool_info}}, `result` {result: {conversation_id, status, response, error}}.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path

from .base import _CLI_MODEL, CliAgentPlugin, CliSpec, TurnContext
from .cli import RUN_TOOL, tool_input, tool_name

LABEL = "Antigravity CLI"
LOGIN_TIMEOUT_S = 5.0
MODELS = (
    "gemini-4-neon-high",
    "gemini-4-neon-medium",
    "gemini-4-carbon-high",
    "gemini-4-hydrogen-high",
    "gemini-4-hydrogen-low",
    "claude-opus-5-5-high",
    "claude-sonnet-5-5-high",
)


def command(exe: str, settings_file: Path, model: str | None, resume: str | None) -> list[str]:
    argv = [
        exe,
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--disable-slash-commands",
        "--settings",
        str(settings_file),
    ]
    if model:
        argv += ["--model", model]
    if resume:
        argv += ["--conversation", resume]
    return argv


def stdin_message(prompt: str) -> str:
    return json.dumps({"event": "user", "message": {"content": prompt}}) + "\n"


def settings(workspace: Path) -> dict:
    trusted = list(dict.fromkeys([str(workspace), str(workspace.resolve())]))
    return {
        "agentMode": "accept-edits",
        "allowNonWorkspaceAccess": False,
        "toolPermission": "request-review",
        "trustedWorkspaces": trusted,
        "permissions": {
            "allow": ["mcp(tensorizer/*)"],
            "deny": ["command(*)", "read_url(*)", "execute_url(*)"],
        },
    }


def mcp_config(mcp_url: str) -> dict:
    return {
        "mcpServers": {
            "tensorizer": {
                "serverUrl": mcp_url,
                "timeoutSeconds": 600,
                "enabledTools": ["run_problem", "wait_render", "ask_user"],
                "tools": {"run_problem": {"eager": True}},
            }
        }
    }


def prepare(workspace: Path, settings_file: Path, mcp_url: str) -> Callable[[], None]:
    settings_file.parent.mkdir(parents=True, exist_ok=True)
    settings_file.write_text(json.dumps(settings(workspace), indent=2), encoding="utf-8")
    agents_dir = workspace / ".agents"
    agents_dir.mkdir(exist_ok=True)
    mcp_file = agents_dir / "mcp_config.json"
    mcp_file.write_text(json.dumps(mcp_config(mcp_url), indent=2), encoding="utf-8")

    def cleanup() -> None:
        mcp_file.unlink(missing_ok=True)
        try:
            agents_dir.rmdir()
        except OSError:
            pass
        settings_file.unlink(missing_ok=True)

    return cleanup


class Mapper:
    """Antigravity stream-json events → panel events. `session` is the conversation_id for `--conversation`."""

    def __init__(self) -> None:
        self.session: str | None = None
        self._last = "start"
        self._shown: set[str] = set()
        self._done: set[str] = set()
        self._saw_text = False

    def __call__(self, e: dict) -> list[dict]:
        ev = e.get("event")
        if ev == "init":
            self.session = e.get("conversation_id") or self.session
            return []
        if ev == "step_update":
            step = e.get("step_update") or {}
            self.session = step.get("conversation_id") or e.get("conversation_id") or self.session
            stype = step.get("step_type")
            if stype == "agent_response":
                delta = step.get("text_delta")
                if isinstance(delta, str) and delta:
                    sep = "\n\n" if self._last == "tool" else ""
                    self._last = "text"
                    self._saw_text = True
                    return [{"type": "text", "delta": sep + delta}]
                return []
            if stype == "tool":
                tid = f"step_{step.get('step_index', '')}"
                state = step.get("state")
                info = step.get("tool_info") or {}
                raw_name = str(info.get("name") or step.get("tool_name") or "")
                params = info.get("parameters") or {}
                if raw_name == "call_mcp_tool" and isinstance(params, dict):
                    tn = str(params.get("ToolName") or "")
                    srv = str(params.get("ServerName") or "")
                    name = RUN_TOOL if tn == "run_problem" else f"mcp__{srv}__{tn}"
                    args = tool_input(params.get("Arguments"))
                else:
                    name = tool_name(raw_name)
                    args = tool_input(params)
                out = []
                if tid not in self._shown:
                    self._shown.add(tid)
                    self._last = "tool"
                    out.append({"type": "tool", "id": tid, "name": name, "input": args})
                if state in ("DONE", "ERROR") and tid not in self._done:
                    self._done.add(tid)
                    err = info.get("error")
                    ok = state != "ERROR" and not err
                    text = (err.get("message") if isinstance(err, dict) else err) if err else info.get("output")
                    out.append({"type": "tool_result", "id": tid, "ok": ok, "text": str(text or "")[:2000]})
                return out
            return []
        if ev == "result":
            res = e.get("result") or {}
            self.session = res.get("conversation_id") or e.get("conversation_id") or self.session
            status = str(res.get("status") or "")
            if status and status != "SUCCESS":
                return [{"type": "error", "message": str(res.get("error") or f"Antigravity CLI failed ({status})")}]
            resp = res.get("response")
            if not self._saw_text and isinstance(resp, str) and resp:
                self._saw_text = True
                self._last = "text"
                return [{"type": "text", "delta": resp}]
        return []


class AntigravityPlugin(CliAgentPlugin):
    id = "antigravity"
    label = LABEL
    commands = ("agy",)
    docs = "https://antigravity.google/docs/cli/reference"
    experimental = False
    models = MODELS

    def list_models(self, exe: str | None) -> list[str]:
        if exe:
            try:
                out = subprocess.run(
                    [exe, "models"],
                    capture_output=True,
                    text=True,
                    timeout=LOGIN_TIMEOUT_S,
                    stdin=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except (OSError, subprocess.SubprocessError):
                out = None
            if out is not None and getattr(out, "returncode", 0) == 0:
                found: list[str] = []
                for line in (out.stdout or "").splitlines():
                    if "\t" not in line:
                        continue
                    slug = line.split("\t", 1)[0].strip()
                    if _CLI_MODEL.match(slug) and slug not in found:
                        found.append(slug)
                if found:
                    return found
        return list(self.models)

    def check_login(self, exe: str | None) -> bool | None:
        if os.environ.get("GEMINI_API_KEY"):
            return True
        if not exe:
            return None
        try:
            out = subprocess.run(
                [exe, "usage", "--json"],
                capture_output=True,
                text=True,
                timeout=LOGIN_TIMEOUT_S,
                stdin=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if getattr(out, "returncode", 0) == 0:
            try:
                data = json.loads(out.stdout or "")
            except ValueError:
                return None
            return True if isinstance(data, dict) and data.get("status") == "SUCCESS" else None
        msg = f"{out.stdout or ''}\n{out.stderr or ''}".lower()
        return (
            False
            if any(k in msg for k in ("auth", "login", "log in", "logged in", "sign in", "unauthenticated"))
            else None
        )

    def prepare_turn(self, ctx: TurnContext, exe: str, prompt: str, mcp_url: str) -> CliSpec:
        settings_file = ctx.work_dir / "antigravity-settings.json"
        cleanup = prepare(ctx.session.workspace, settings_file, mcp_url)
        argv = command(exe, settings_file, ctx.model, ctx.session.cli_session)
        return CliSpec(argv=argv, prompt=stdin_message(prompt), mapper=Mapper(), cleanup=cleanup)


PLUGIN = AntigravityPlugin()
