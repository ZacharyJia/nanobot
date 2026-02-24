"""Agent loop: the core processing engine."""

from __future__ import annotations

import asyncio
import json
import re
from contextlib import AsyncExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from loguru import logger

from nanobot.agent.context import ContextBuilder
from nanobot.agent.memory import MemoryStore
from nanobot.agent.orchestration import (
    ManagerDecision,
    ProjectTask,
    ReviewDecision,
    extract_json_object,
    make_work_id,
    parse_manager_decision,
    parse_project_tasks,
    parse_review_decision,
)
from nanobot.agent.subagent import SubagentManager
from nanobot.agent.tools.cron import CronTool
from nanobot.agent.tools.filesystem import EditFileTool, ListDirTool, ReadFileTool, WriteFileTool
from nanobot.agent.tools.message import MessageTool
from nanobot.agent.tools.registry import ToolRegistry
from nanobot.agent.tools.shell import ExecTool
from nanobot.agent.tools.spawn import SpawnTool
from nanobot.agent.tools.web import WebFetchTool, WebSearchTool
from nanobot.bus.events import InboundMessage, OutboundMessage
from nanobot.bus.queue import MessageBus
from nanobot.providers.base import LLMProvider
from nanobot.session.manager import Session, SessionManager

if TYPE_CHECKING:
    from nanobot.config.schema import ChannelsConfig, ExecToolConfig
    from nanobot.cron.service import CronService


class AgentLoop:
    """
    The agent loop is the core processing engine.

    It:
    1. Receives messages from the bus
    2. Builds context with history, memory, skills
    3. Calls the LLM
    4. Executes tool calls
    5. Sends responses back
    """

    EXECUTOR_TOOL_BUDGET = 20
    EXECUTOR_PAUSE_MARKER = "[EXECUTOR_PAUSE]"

    def __init__(
        self,
        bus: MessageBus,
        provider: LLMProvider,
        workspace: Path,
        model: str | None = None,
        max_iterations: int = 40,
        temperature: float = 0.1,
        max_tokens: int = 4096,
        memory_window: int = 100,
        brave_api_key: str | None = None,
        exec_config: ExecToolConfig | None = None,
        cron_service: CronService | None = None,
        restrict_to_workspace: bool = False,
        session_manager: SessionManager | None = None,
        mcp_servers: dict | None = None,
        channels_config: ChannelsConfig | None = None,
    ):
        from nanobot.config.schema import ExecToolConfig
        self.bus = bus
        self.channels_config = channels_config
        self.provider = provider
        self.workspace = workspace
        self.model = model or provider.get_default_model()
        self.max_iterations = max_iterations
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.memory_window = memory_window
        self.brave_api_key = brave_api_key
        self.exec_config = exec_config or ExecToolConfig()
        self.cron_service = cron_service
        self.restrict_to_workspace = restrict_to_workspace

        self.context = ContextBuilder(workspace)
        self.sessions = session_manager or SessionManager(workspace)
        self.tools = ToolRegistry()
        self.subagents = SubagentManager(
            provider=provider,
            workspace=workspace,
            bus=bus,
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            brave_api_key=brave_api_key,
            exec_config=self.exec_config,
            restrict_to_workspace=restrict_to_workspace,
        )

        self._running = False
        self._mcp_servers = mcp_servers or {}
        self._mcp_stack: AsyncExitStack | None = None
        self._mcp_connected = False
        self._mcp_connecting = False
        self._consolidating: set[str] = set()  # Session keys with consolidation in progress
        self._consolidation_tasks: set[asyncio.Task] = set()  # Strong refs to in-flight tasks
        self._consolidation_locks: dict[str, asyncio.Lock] = {}
        self._register_default_tools()

    def _register_default_tools(self) -> None:
        """Register the default set of tools."""
        allowed_dir = self.workspace if self.restrict_to_workspace else None
        for cls in (ReadFileTool, WriteFileTool, EditFileTool, ListDirTool):
            self.tools.register(cls(workspace=self.workspace, allowed_dir=allowed_dir))
        self.tools.register(ExecTool(
            working_dir=str(self.workspace),
            timeout=self.exec_config.timeout,
            restrict_to_workspace=self.restrict_to_workspace,
        ))
        self.tools.register(WebSearchTool(api_key=self.brave_api_key))
        self.tools.register(WebFetchTool())
        self.tools.register(MessageTool(send_callback=self.bus.publish_outbound))
        self.tools.register(SpawnTool(manager=self.subagents))
        if self.cron_service:
            self.tools.register(CronTool(self.cron_service))

    async def _connect_mcp(self) -> None:
        """Connect to configured MCP servers (one-time, lazy)."""
        if self._mcp_connected or self._mcp_connecting or not self._mcp_servers:
            return
        self._mcp_connecting = True
        from nanobot.agent.tools.mcp import connect_mcp_servers
        try:
            self._mcp_stack = AsyncExitStack()
            await self._mcp_stack.__aenter__()
            await connect_mcp_servers(self._mcp_servers, self.tools, self._mcp_stack)
            self._mcp_connected = True
        except Exception as e:
            logger.error("Failed to connect MCP servers (will retry next message): {}", e)
            if self._mcp_stack:
                try:
                    await self._mcp_stack.aclose()
                except Exception:
                    pass
                self._mcp_stack = None
        finally:
            self._mcp_connecting = False

    def _set_tool_context(self, channel: str, chat_id: str, message_id: str | None = None) -> None:
        """Update context for all tools that need routing info."""
        if message_tool := self.tools.get("message"):
            if isinstance(message_tool, MessageTool):
                message_tool.set_context(channel, chat_id, message_id)

        if spawn_tool := self.tools.get("spawn"):
            if isinstance(spawn_tool, SpawnTool):
                spawn_tool.set_context(channel, chat_id)

        if cron_tool := self.tools.get("cron"):
            if isinstance(cron_tool, CronTool):
                cron_tool.set_context(channel, chat_id)

    @staticmethod
    def _strip_think(text: str | None) -> str | None:
        """Remove <think>…</think> blocks that some models embed in content."""
        if not text:
            return None
        return re.sub(r"<think>[\s\S]*?</think>", "", text).strip() or None

    @staticmethod
    def _tool_hint(tool_calls: list) -> str:
        """Format tool calls as concise hint, e.g. 'web_search("query")'."""
        def _fmt(tc):
            val = next(iter(tc.arguments.values()), None) if tc.arguments else None
            if not isinstance(val, str):
                return tc.name
            return f'{tc.name}("{val[:40]}…")' if len(val) > 40 else f'{tc.name}("{val}")'
        return ", ".join(_fmt(tc) for tc in tool_calls)

    async def _run_agent_loop(
        self,
        initial_messages: list[dict],
        on_progress: Callable[..., Awaitable[None]] | None = None,
        max_tool_calls: int | None = None,
    ) -> tuple[str | None, list[str], list[dict]]:
        """Run the agent iteration loop. Returns (final_content, tools_used, messages)."""
        messages = initial_messages
        iteration = 0
        final_content = None
        tools_used: list[str] = []

        while iteration < self.max_iterations:
            iteration += 1

            response = await self.provider.chat(
                messages=messages,
                tools=self.tools.get_definitions(),
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            if response.has_tool_calls:
                remaining = None
                tool_calls_to_run = response.tool_calls
                if max_tool_calls is not None:
                    remaining = max_tool_calls - len(tools_used)
                    if remaining <= 0:
                        final_content = (
                            f"{self.EXECUTOR_PAUSE_MARKER} Tool-call budget reached ({max_tool_calls}). "
                            "Update notebook with latest progress and decide whether to continue."
                        )
                        break
                    tool_calls_to_run = response.tool_calls[:remaining]
                    truncated = len(tool_calls_to_run) < len(response.tool_calls)
                else:
                    truncated = False

                if on_progress:
                    clean = self._strip_think(response.content)
                    if clean:
                        await on_progress(clean)
                    if tool_calls_to_run:
                        await on_progress(self._tool_hint(tool_calls_to_run), tool_hint=True)

                tool_call_dicts = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False)
                        }
                    }
                    for tc in tool_calls_to_run
                ]
                messages = self.context.add_assistant_message(
                    messages, response.content, tool_call_dicts,
                    reasoning_content=response.reasoning_content,
                )

                for tool_call in tool_calls_to_run:
                    tools_used.append(tool_call.name)
                    args_str = json.dumps(tool_call.arguments, ensure_ascii=False)
                    logger.info("Tool call: {}({})", tool_call.name, args_str[:200])
                    result = await self.tools.execute(tool_call.name, tool_call.arguments)
                    messages = self.context.add_tool_result(
                        messages, tool_call.id, tool_call.name, result
                    )

                if truncated:
                    final_content = (
                        f"{self.EXECUTOR_PAUSE_MARKER} Tool-call budget reached ({max_tool_calls}). "
                        "Update notebook with latest progress and decide whether to continue."
                    )
                    break
            else:
                final_content = self._strip_think(response.content)
                break

        if final_content is None and iteration >= self.max_iterations:
            logger.warning("Max iterations ({}) reached", self.max_iterations)
            final_content = (
                f"I reached the maximum number of tool call iterations ({self.max_iterations}) "
                "without completing the task. You can try breaking the task into smaller steps."
            )

        return final_content, tools_used, messages

    async def _chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 512,
    ) -> dict[str, Any] | None:
        """Call provider once and parse JSON object from its response."""
        response = await self.provider.chat(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            tools=None,
            model=self.model,
            temperature=0.0,
            max_tokens=max_tokens,
        )
        clean = self._strip_think(response.content) or response.content
        return extract_json_object(clean)

    @staticmethod
    async def _notify_progress(
        on_progress: Callable[..., Awaitable[None]] | None,
        content: str,
        *,
        tool_hint: bool = False,
    ) -> None:
        if on_progress:
            try:
                await on_progress(content, tool_hint=tool_hint)
            except TypeError:
                await on_progress(content)

    async def _manager_decide_route(
        self,
        task: str,
        history: list[dict[str, Any]],
    ) -> ManagerDecision:
        """Manager role: classify task as quick reply / single task / project."""
        history_lines = []
        for m in history[-6:]:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                history_lines.append(m["content"][:120])
        history_context = "\n".join(f"- {line}" for line in history_lines) or "- (empty)"

        raw = await self._chat_json(
            system_prompt=(
                "You are the Manager role for an agent runtime. "
                "Route each user request into exactly one path.\n"
                "Rules:\n"
                "1) If the request can be finished in <=2 minutes and does not need project orchestration, "
                'route as "quick_reply".\n'
                '2) If it is one non-trivial objective, route as "single_task".\n'
                "3) If it needs decomposition into multiple coordinated subtasks, route as "
                '"project".\n'
                "Return JSON only: "
                '{"route":"quick_reply|single_task|project","estimated_minutes":1,"reason":"..."}'
            ),
            user_prompt=f"Recent user context:\n{history_context}\n\nCurrent request:\n{task}",
            max_tokens=220,
        )
        return parse_manager_decision(raw, task)

    async def _build_executor_plan(
        self,
        task: str,
        cycle: int,
        pending: str = "",
    ) -> str:
        """Executor Plan phase: build concise actionable steps."""
        response = await self.provider.chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are the Executor planner. Write a concise plan for this cycle. "
                        "Use 2-5 numbered steps and one short success criterion."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Task:\n{task}\n\nCycle: {cycle}\n"
                        + (f"Pending issues from prior cycle:\n{pending}\n\n" if pending else "")
                        + "Output a plain-text plan."
                    ),
                },
            ],
            tools=None,
            model=self.model,
            temperature=0.1,
            max_tokens=380,
        )
        plan = self._strip_think(response.content) or response.content or ""
        return plan.strip() or "1. Execute task carefully.\n2. Verify result.\nSuccess: task objective is satisfied."

    async def _review_executor_cycle(
        self,
        task: str,
        plan: str,
        result: str,
        cycle: int,
    ) -> ReviewDecision:
        """Executor Review phase: decide done/wait/need_more."""
        raw = await self._chat_json(
            system_prompt=(
                "You are the Executor reviewer. Judge whether the cycle outcome completed the task.\n"
                'Return JSON only: {"status":"done|wait|need_more","summary":"...","next_step":"..."}.\n'
                '"wait" is only for external dependency waiting. "need_more" means another plan/do/review cycle is required.\n'
                "If execution was interrupted due to tool budget, assume notebook has been updated, then decide whether to continue."
            ),
            user_prompt=(
                f"Task:\n{task}\n\nCycle: {cycle}\n\nPlan:\n{plan}\n\n"
                f"Execution result:\n{result[:2400]}"
            ),
            max_tokens=220,
        )
        return parse_review_decision(raw, result)

    @staticmethod
    def _ensure_notebook(path: Path, title: str, intro_lines: list[str]) -> None:
        """Create a notebook file once; content is then managed by the model."""
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            return
        intro = "\n".join(f"- {line}" for line in intro_lines)
        content = (
            f"# {title}\n\n"
            "This notebook is intentionally free-form. The executor should update it actively.\n\n"
            "## Context\n"
            f"{intro}\n"
        )
        path.write_text(content, encoding="utf-8")

    async def _run_single_task_executor(
        self,
        task: str,
        task_id: str,
        paper_path: Path,
        history: list[dict[str, Any]],
        channel: str,
        chat_id: str,
        media: list[str] | None = None,
        on_progress: Callable[..., Awaitable[None]] | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Run Plan/Do/Review loop for a single task and persist to task-local paper.md."""
        messages = self.context.build_messages(
            history=history,
            current_message=task,
            media=media if media else None,
            channel=channel,
            chat_id=chat_id,
        )
        pending = ""
        final_content = ""
        cycle = 0
        notebook_rule = (
            "Notebook ownership:\n"
            f"- Task ID: {task_id}\n"
            f"- Notebook path: {paper_path}\n"
            "- Maintain this notebook yourself using read_file/write_file/edit_file.\n"
            "- Format is free-form: notes, checklists, logs, drafts are all allowed.\n"
            "- Keep it accurate and up to date for each cycle."
        )

        while True:
            cycle += 1
            plan = await self._build_executor_plan(task, cycle=cycle, pending=pending)

            steer = (
                f"Manager -> Executor single-task cycle {cycle}.\n"
                + (f"Unresolved issues:\n{pending}\n\n" if pending else "")
                + f"Plan:\n{plan}\n\n"
                + f"{notebook_rule}\n\n"
                + f"- Execution slice tool budget: {self.EXECUTOR_TOOL_BUDGET} tool calls.\n"
                + "- If paused by budget, update notebook first, then decide whether to continue.\n\n"
                + "Execute now."
            )
            messages.append({"role": "user", "content": steer})
            await self._notify_progress(on_progress, f"[single-task] cycle {cycle} do", tool_hint=True)
            final_content, _, messages = await self._run_agent_loop(
                messages,
                on_progress=on_progress,
                max_tool_calls=self.EXECUTOR_TOOL_BUDGET,
            )
            final_content = final_content or ""

            if final_content.startswith(self.EXECUTOR_PAUSE_MARKER):
                review = await self._review_executor_cycle(
                    task=task,
                    plan=plan,
                    result=(
                        final_content
                        + "\nExecutor must update notebook with latest progress, then decide whether to continue."
                    ),
                    cycle=cycle,
                )
            else:
                review = await self._review_executor_cycle(task, plan, final_content, cycle=cycle)

            if review.status in {"done", "wait"}:
                break

            pending = review.next_step or review.summary or "Continue until the objective is complete."

        return final_content, messages

    async def _divide_project(self, task: str) -> list[ProjectTask]:
        """Project Divide phase: split one project into sub tasks."""
        raw = await self._chat_json(
            system_prompt=(
                "You are the Manager for project decomposition. "
                "Split the project into 2-8 independent, executable subtasks.\n"
                'Return JSON only: {"tasks":[{"title":"...","objective":"..."}]}'
            ),
            user_prompt=f"Project request:\n{task}",
            max_tokens=500,
        )
        return parse_project_tasks(raw, task)

    async def _manager_pick_project_task(
        self,
        project_goal: str,
        project_id: str,
        states: dict[str, dict[str, Any]],
    ) -> tuple[str, str | None, str]:
        """
        Manager scheduler for project mode.

        Returns: (action, task_seq, reason)
        action: run | finish
        """
        runnable = [
            seq for seq, st in states.items()
            if st["status"] not in {"done", "wait"}
        ]
        if not runnable:
            return "finish", None, "All subtasks are done/wait."

        state_lines = []
        for seq, st in states.items():
            state_lines.append(
                f"- {seq} | {st['title']} | status={st['status']} | cycles={st['cycles']} | "
                f"pending={str(st.get('pending', ''))[:120]}"
            )
        raw = await self._chat_json(
            system_prompt=(
                "You are Manager scheduler. Decide which ONE subtask Executor should run next.\n"
                'Return JSON only: {"action":"run|finish","task_seq":"01","reason":"..."}.\n'
                "Pick from runnable tasks only. Use finish only when project should stop now."
            ),
            user_prompt=(
                f"Project ID: {project_id}\n"
                f"Project goal:\n{project_goal}\n\n"
                "Subtask states:\n" + "\n".join(state_lines)
            ),
            max_tokens=260,
        )

        if raw and raw.get("action") == "finish":
            return "finish", None, str(raw.get("reason") or "Manager requested finish.")

        chosen = str(raw.get("task_seq")) if raw and raw.get("task_seq") else runnable[0]
        if chosen not in runnable:
            chosen = runnable[0]
        reason = str(raw.get("reason")) if raw else "Fallback to first runnable subtask."
        return "run", chosen, reason

    async def _manager_finalize_response(
        self,
        user_request: str,
        route: str,
        executor_output: str,
        context_note: str = "",
    ) -> str:
        """Manager role composes the final user-facing response."""
        if route == "quick_reply":
            return executor_output

        response = await self.provider.chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are the Manager role. Communicate with the user based on executor results.\n"
                        "Be concise and clear. Include current status and what will happen next."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"User request:\n{user_request}\n\n"
                        f"Route: {route}\n"
                        + (f"{context_note}\n\n" if context_note else "")
                        + f"Executor output:\n{executor_output}"
                    ),
                },
            ],
            tools=None,
            model=self.model,
            temperature=0.1,
            max_tokens=700,
        )
        content = self._strip_think(response.content) or response.content or ""
        return content.strip() or executor_output

    async def _run_project_subtask(
        self,
        task: ProjectTask,
        project_id: str,
        subtask_seq: str,
        project_file: Path,
        subtask_paper: Path,
        project_goal: str,
        cycle: int,
        pending: str,
        on_progress: Callable[..., Awaitable[None]] | None = None,
    ) -> dict[str, str]:
        """Run one project subtask for a single manager-scheduled execution slice."""
        notebook_rule = (
            "Notebook ownership:\n"
            f"- Project ID: {project_id}\n"
            f"- Project notebook: {project_file}\n"
            f"- Subtask notebook: {subtask_paper}\n"
            "- Maintain both notebooks actively with free-form content.\n"
            "- Use read_file/write_file/edit_file to keep them current each cycle."
        )

        plan = await self._build_executor_plan(
            task=f"{task.title}\nObjective: {task.objective}",
            cycle=cycle,
            pending=pending,
        )
        await self._notify_progress(on_progress, f"[project:{subtask_seq}] plan cycle {cycle}", tool_hint=True)
        await asyncio.sleep(0)  # Cooperative yield point.

        run_prompt = (
            f"Project goal:\n{project_goal}\n\n"
            f"Current subtask ({subtask_seq}): {task.title}\n"
            f"Subtask objective: {task.objective}\n\n"
            + (f"Unresolved issues from previous cycle:\n{pending}\n\n" if pending else "")
            + f"Plan for this cycle:\n{plan}\n\n"
            + f"{notebook_rule}\n\n"
            + f"- Execution slice tool budget: {self.EXECUTOR_TOOL_BUDGET} tool calls.\n"
            + "- If paused by budget, update notebooks first, then decide whether to continue.\n\n"
            "Execute this subtask only. Return concise actionable result."
        )
        last_result = await self.subagents.execute_inline(
            task=run_prompt,
            label=f"{subtask_seq}:{task.title}",
            max_iterations=self.max_iterations,
            max_tool_calls=self.EXECUTOR_TOOL_BUDGET,
        )
        await asyncio.sleep(0)  # Cooperative yield point.

        if last_result.startswith(self.EXECUTOR_PAUSE_MARKER):
            review = await self._review_executor_cycle(
                task=f"{task.title} / {task.objective}",
                plan=plan,
                result=(
                    last_result
                    + "\nExecutor must update project/subtask notebooks, then decide whether to continue."
                ),
                cycle=cycle,
            )
        else:
            review = await self._review_executor_cycle(
                task=f"{task.title} / {task.objective}",
                plan=plan,
                result=last_result,
                cycle=cycle,
            )

        return {
            "task_id": task.task_id,
            "subtask_seq": subtask_seq,
            "title": task.title,
            "status": review.status,
            "summary": review.summary,
            "result": last_result,
            "next_step": review.next_step,
        }

    async def _overall_project_review(
        self,
        project_goal: str,
        results: list[dict[str, str]],
    ) -> str:
        """Overall Review phase for the entire project."""
        payload = json.dumps(results, ensure_ascii=False)
        response = await self.provider.chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are the project reviewer. Produce the final user-facing project report.\n"
                        "Include: what is completed, what is waiting, and any next action needed."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Project goal:\n{project_goal}\n\nSubtask outcomes JSON:\n{payload}",
                },
            ],
            tools=None,
            model=self.model,
            temperature=0.1,
            max_tokens=800,
        )
        content = self._strip_think(response.content) or response.content or ""
        if content.strip():
            return content.strip()

        lines = [f"Project: {project_goal[:120]}", ""]
        for item in results:
            lines.append(f"- {item['task_id']} ({item['status']}): {item['summary'] or item['result'][:160]}")
        return "\n".join(lines)

    async def _run_project_executor(
        self,
        project_task: str,
        project_id: str,
        project_dir: Path,
        on_progress: Callable[..., Awaitable[None]] | None = None,
    ) -> str:
        """Run Divide -> manager-scheduled subtask slices -> Overall Review."""
        project_file = project_dir / "project.md"
        self._ensure_notebook(
            project_file,
            title=f"Project Notebook ({project_id})",
            intro_lines=[
                f"Project ID: {project_id}",
                f"Project goal: {project_task}",
                "This notebook is free-form and should be actively maintained by the executor.",
            ],
        )
        tasks = await self._divide_project(project_task)
        states: dict[str, dict[str, Any]] = {}
        for i, t in enumerate(tasks, start=1):
            seq = f"{i:02d}"
            subtask_paper = project_dir / seq / "paper.md"
            self._ensure_notebook(
                subtask_paper,
                title=f"Subtask Notebook ({project_id}/{seq})",
                intro_lines=[
                    f"Project ID: {project_id}",
                    f"Subtask seq: {seq}",
                    f"Title: {t.title}",
                    f"Objective: {t.objective}",
                    "This notebook is free-form and should be actively maintained by the executor.",
                ],
            )
            states[seq] = {
                "task": t,
                "title": t.title,
                "objective": t.objective,
                "status": "pending",
                "summary": "",
                "result": "",
                "pending": "",
                "cycles": 0,
                "paper": subtask_paper,
            }

        while True:
            action, seq, reason = await self._manager_pick_project_task(project_task, project_id, states)
            await self._notify_progress(
                on_progress,
                f"[manager] project schedule action={action} task={seq or '-'} reason={reason}",
                tool_hint=True,
            )
            if action == "finish":
                break
            if not seq or seq not in states:
                break

            st = states[seq]
            if st["status"] in {"done", "wait"}:
                continue

            st["cycles"] += 1
            try:
                result = await self._run_project_subtask(
                    st["task"],
                    project_id=project_id,
                    subtask_seq=seq,
                    project_file=project_file,
                    subtask_paper=st["paper"],
                    project_goal=project_task,
                    cycle=st["cycles"],
                    pending=st["pending"],
                    on_progress=on_progress,
                )
            except Exception as e:
                logger.exception("Project subtask {} failed", seq)
                result = {
                    "task_id": st["task"].task_id,
                    "subtask_seq": seq,
                    "title": st["title"],
                    "status": "need_more",
                    "summary": f"Subtask failed: {e}",
                    "result": f"Error: {e}",
                    "next_step": "Fix failure and continue.",
                }

            st["status"] = result["status"]
            st["summary"] = result["summary"]
            st["result"] = result["result"]
            st["pending"] = result.get("next_step", "") or result["summary"]

            if all(s["status"] in {"done", "wait"} for s in states.values()):
                break

        results = [
            {
                "task_id": st["task"].task_id,
                "subtask_seq": seq,
                "title": st["title"],
                "status": st["status"],
                "summary": st["summary"],
                "result": st["result"],
            }
            for seq, st in states.items()
        ]
        final = await self._overall_project_review(project_task, results)
        return final

    async def run(self) -> None:
        """Run the agent loop, processing messages from the bus."""
        self._running = True
        await self._connect_mcp()
        logger.info("Agent loop started")

        while self._running:
            try:
                msg = await asyncio.wait_for(
                    self.bus.consume_inbound(),
                    timeout=1.0
                )
                try:
                    response = await self._process_message(msg)
                    if response is not None:
                        await self.bus.publish_outbound(response)
                    elif msg.channel == "cli":
                        await self.bus.publish_outbound(OutboundMessage(
                            channel=msg.channel, chat_id=msg.chat_id, content="", metadata=msg.metadata or {},
                        ))
                except Exception as e:
                    logger.error("Error processing message: {}", e)
                    await self.bus.publish_outbound(OutboundMessage(
                        channel=msg.channel,
                        chat_id=msg.chat_id,
                        content=f"Sorry, I encountered an error: {str(e)}"
                    ))
            except asyncio.TimeoutError:
                continue

    async def close_mcp(self) -> None:
        """Close MCP connections."""
        if self._mcp_stack:
            try:
                await self._mcp_stack.aclose()
            except (RuntimeError, BaseExceptionGroup):
                pass  # MCP SDK cancel scope cleanup is noisy but harmless
            self._mcp_stack = None

    def stop(self) -> None:
        """Stop the agent loop."""
        self._running = False
        logger.info("Agent loop stopping")

    def _get_consolidation_lock(self, session_key: str) -> asyncio.Lock:
        lock = self._consolidation_locks.get(session_key)
        if lock is None:
            lock = asyncio.Lock()
            self._consolidation_locks[session_key] = lock
        return lock

    def _prune_consolidation_lock(self, session_key: str, lock: asyncio.Lock) -> None:
        """Drop lock entry if no longer in use."""
        if not lock.locked():
            self._consolidation_locks.pop(session_key, None)

    async def _process_message(
        self,
        msg: InboundMessage,
        session_key: str | None = None,
        on_progress: Callable[[str], Awaitable[None]] | None = None,
    ) -> OutboundMessage | None:
        """Process a single inbound message and return the response."""
        # System messages: parse origin from chat_id ("channel:chat_id")
        if msg.channel == "system":
            channel, chat_id = (msg.chat_id.split(":", 1) if ":" in msg.chat_id
                                else ("cli", msg.chat_id))
            logger.info("Processing system message from {}", msg.sender_id)
            key = f"{channel}:{chat_id}"
            session = self.sessions.get_or_create(key)
            self._set_tool_context(channel, chat_id, msg.metadata.get("message_id"))
            history = session.get_history(max_messages=self.memory_window)
            messages = self.context.build_messages(
                history=history,
                current_message=msg.content, channel=channel, chat_id=chat_id,
            )
            final_content, _, all_msgs = await self._run_agent_loop(messages)
            self._save_turn(session, all_msgs, 1 + len(history))
            self.sessions.save(session)
            return OutboundMessage(channel=channel, chat_id=chat_id,
                                  content=final_content or "Background task completed.")

        preview = msg.content[:80] + "..." if len(msg.content) > 80 else msg.content
        logger.info("Processing message from {}:{}: {}", msg.channel, msg.sender_id, preview)

        key = session_key or msg.session_key
        session = self.sessions.get_or_create(key)

        # Slash commands
        cmd = msg.content.strip().lower()
        if cmd == "/new":
            lock = self._get_consolidation_lock(session.key)
            self._consolidating.add(session.key)
            try:
                async with lock:
                    snapshot = session.messages[session.last_consolidated:]
                    if snapshot:
                        temp = Session(key=session.key)
                        temp.messages = list(snapshot)
                        if not await self._consolidate_memory(temp, archive_all=True):
                            return OutboundMessage(
                                channel=msg.channel, chat_id=msg.chat_id,
                                content="Memory archival failed, session not cleared. Please try again.",
                            )
            except Exception:
                logger.exception("/new archival failed for {}", session.key)
                return OutboundMessage(
                    channel=msg.channel, chat_id=msg.chat_id,
                    content="Memory archival failed, session not cleared. Please try again.",
                )
            finally:
                self._consolidating.discard(session.key)
                self._prune_consolidation_lock(session.key, lock)

            session.clear()
            self.sessions.save(session)
            self.sessions.invalidate(session.key)
            return OutboundMessage(channel=msg.channel, chat_id=msg.chat_id,
                                  content="New session started.")
        if cmd == "/help":
            return OutboundMessage(channel=msg.channel, chat_id=msg.chat_id,
                                  content="🐈 nanobot commands:\n/new — Start a new conversation\n/help — Show available commands")

        unconsolidated = len(session.messages) - session.last_consolidated
        if (unconsolidated >= self.memory_window and session.key not in self._consolidating):
            self._consolidating.add(session.key)
            lock = self._get_consolidation_lock(session.key)

            async def _consolidate_and_unlock():
                try:
                    async with lock:
                        await self._consolidate_memory(session)
                finally:
                    self._consolidating.discard(session.key)
                    self._prune_consolidation_lock(session.key, lock)
                    _task = asyncio.current_task()
                    if _task is not None:
                        self._consolidation_tasks.discard(_task)

            _task = asyncio.create_task(_consolidate_and_unlock())
            self._consolidation_tasks.add(_task)

        self._set_tool_context(msg.channel, msg.chat_id, msg.metadata.get("message_id"))
        if message_tool := self.tools.get("message"):
            if isinstance(message_tool, MessageTool):
                message_tool.start_turn()

        history = session.get_history(max_messages=self.memory_window)
        initial_messages = self.context.build_messages(
            history=history,
            current_message=msg.content,
            media=msg.media if msg.media else None,
            channel=msg.channel, chat_id=msg.chat_id,
        )

        async def _bus_progress(content: str, *, tool_hint: bool = False) -> None:
            meta = dict(msg.metadata or {})
            meta["_progress"] = True
            meta["_tool_hint"] = tool_hint
            await self.bus.publish_outbound(OutboundMessage(
                channel=msg.channel, chat_id=msg.chat_id, content=content, metadata=meta,
            ))

        progress_cb = on_progress or _bus_progress
        decision = await self._manager_decide_route(msg.content, history)
        await self._notify_progress(
            progress_cb,
            f"[manager] route={decision.route}, estimate={decision.estimated_minutes}m",
            tool_hint=True,
        )

        if decision.route == "quick_reply":
            final_content, _, all_msgs = await self._run_agent_loop(
                initial_messages, on_progress=progress_cb,
            )
        elif decision.route == "single_task":
            task_id = make_work_id("task", msg.content)
            task_dir = self.workspace / task_id
            paper_path = task_dir / "paper.md"
            self._ensure_notebook(
                paper_path,
                title=f"Task Notebook ({task_id})",
                intro_lines=[
                    f"Task ID: {task_id}",
                    f"Route: {decision.route}",
                    f"Estimate minutes: {decision.estimated_minutes}",
                    f"Initial request: {msg.content}",
                    "Use this as a free-form notebook and maintain it actively.",
                ],
            )
            final_content, all_msgs = await self._run_single_task_executor(
                task=msg.content,
                task_id=task_id,
                paper_path=paper_path,
                history=history,
                channel=msg.channel,
                chat_id=msg.chat_id,
                media=msg.media if msg.media else None,
                on_progress=progress_cb,
            )
            final_content = await self._manager_finalize_response(
                user_request=msg.content,
                route="single_task",
                executor_output=final_content or "",
                context_note=f"Task notebook: {paper_path}",
            )
            all_msgs.append({"role": "assistant", "content": final_content})
        else:
            project_id = make_work_id("project", msg.content)
            project_dir = self.workspace / project_id
            project_notebook = project_dir / "project.md"
            self._ensure_notebook(
                project_notebook,
                title=f"Project Notebook ({project_id})",
                intro_lines=[
                    f"Project ID: {project_id}",
                    f"Route: {decision.route}",
                    f"Estimate minutes: {decision.estimated_minutes}",
                    f"Initial request: {msg.content}",
                    "Use this as a free-form notebook and maintain it actively.",
                ],
            )
            final_content = await self._run_project_executor(
                project_task=msg.content,
                project_id=project_id,
                project_dir=project_dir,
                on_progress=progress_cb,
            )
            final_content = await self._manager_finalize_response(
                user_request=msg.content,
                route="project",
                executor_output=final_content or "",
                context_note=f"Project notebook: {project_notebook}",
            )
            all_msgs = list(initial_messages)
            all_msgs.append({"role": "assistant", "content": final_content})

        if final_content is None:
            final_content = "I've completed processing but have no response to give."

        preview = final_content[:120] + "..." if len(final_content) > 120 else final_content
        logger.info("Response to {}:{}: {}", msg.channel, msg.sender_id, preview)

        self._save_turn(session, all_msgs, 1 + len(history))
        self.sessions.save(session)

        if message_tool := self.tools.get("message"):
            if isinstance(message_tool, MessageTool) and message_tool._sent_in_turn:
                return None

        return OutboundMessage(
            channel=msg.channel, chat_id=msg.chat_id, content=final_content,
            metadata=msg.metadata or {},
        )

    _TOOL_RESULT_MAX_CHARS = 500

    def _save_turn(self, session: Session, messages: list[dict], skip: int) -> None:
        """Save new-turn messages into session, truncating large tool results."""
        from datetime import datetime
        for m in messages[skip:]:
            entry = {k: v for k, v in m.items() if k != "reasoning_content"}
            if entry.get("role") == "tool" and isinstance(entry.get("content"), str):
                content = entry["content"]
                if len(content) > self._TOOL_RESULT_MAX_CHARS:
                    entry["content"] = content[:self._TOOL_RESULT_MAX_CHARS] + "\n... (truncated)"
            entry.setdefault("timestamp", datetime.now().isoformat())
            session.messages.append(entry)
        session.updated_at = datetime.now()

    async def _consolidate_memory(self, session, archive_all: bool = False) -> bool:
        """Delegate to MemoryStore.consolidate(). Returns True on success."""
        return await MemoryStore(self.workspace).consolidate(
            session, self.provider, self.model,
            archive_all=archive_all, memory_window=self.memory_window,
        )

    async def process_direct(
        self,
        content: str,
        session_key: str = "cli:direct",
        channel: str = "cli",
        chat_id: str = "direct",
        on_progress: Callable[[str], Awaitable[None]] | None = None,
    ) -> str:
        """Process a message directly (for CLI or cron usage)."""
        await self._connect_mcp()
        msg = InboundMessage(channel=channel, sender_id="user", chat_id=chat_id, content=content)
        response = await self._process_message(msg, session_key=session_key, on_progress=on_progress)
        return response.content if response else ""
