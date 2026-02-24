"""Manager/Executor orchestration helpers."""

from __future__ import annotations

import json
import re
from hashlib import sha1
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal


Route = Literal["quick_reply", "single_task", "project"]
ReviewStatus = Literal["done", "wait", "need_more"]


@dataclass(slots=True)
class ManagerDecision:
    """Routing decision made by the Manager role."""

    route: Route
    estimated_minutes: int
    reason: str


@dataclass(slots=True)
class ReviewDecision:
    """Review outcome for an executor cycle."""

    status: ReviewStatus
    summary: str
    next_step: str


@dataclass(slots=True)
class ProjectTask:
    """A split task for project execution."""

    task_id: str
    title: str
    objective: str


def make_work_id(prefix: str, text: str) -> str:
    """Build a stable-looking unique work id for task/project folders."""
    safe_prefix = re.sub(r"[^a-z0-9]+", "-", prefix.lower()).strip("-") or "work"
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if not slug:
        slug = "item"
    slug = slug[:24].strip("-") or "item"
    digest = sha1(text.encode("utf-8")).hexdigest()[:8]
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{safe_prefix}-{slug}-{ts}-{digest}"


def extract_json_object(text: str | None) -> dict[str, Any] | None:
    """Try parsing the first JSON object in a text blob."""
    if not text:
        return None
    text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def fallback_manager_decision(task: str) -> ManagerDecision:
    """Rule-based manager routing fallback."""
    lower = task.lower()
    project_keywords = (
        "project",
        "projects",
        "architecture",
        "refactor",
        "parallel",
        "scheduler",
        "workflow",
        "roadmap",
        "milestone",
        "complex",
        "项目",
        "复杂",
        "并发",
        "调度",
        "架构",
        "拆分",
        "多任务",
    )
    quick_blockers = (
        "implement",
        "改造",
        "重构",
        "设计",
        "debug",
        "fix",
        "build",
        "write",
        "代码",
        "测试",
    )

    if any(word in lower for word in project_keywords):
        return ManagerDecision(route="project", estimated_minutes=20, reason="Detected multi-stage project work")
    if len(task) <= 80 and not any(word in lower for word in quick_blockers):
        return ManagerDecision(route="quick_reply", estimated_minutes=1, reason="Small request")
    return ManagerDecision(route="single_task", estimated_minutes=8, reason="Single non-trivial task")


def parse_manager_decision(raw: dict[str, Any] | None, task: str) -> ManagerDecision:
    """Parse decision JSON from LLM and clamp invalid values."""
    fallback = fallback_manager_decision(task)
    if not raw:
        return fallback

    route = raw.get("route")
    if route not in {"quick_reply", "single_task", "project"}:
        route = fallback.route
    est = raw.get("estimated_minutes", fallback.estimated_minutes)
    try:
        est = max(1, int(est))
    except (TypeError, ValueError):
        est = fallback.estimated_minutes
    reason = str(raw.get("reason") or fallback.reason)
    return ManagerDecision(route=route, estimated_minutes=est, reason=reason)


def fallback_review_decision(result: str) -> ReviewDecision:
    """Rule-based fallback for executor review."""
    lower = (result or "").lower()
    if "i reached the maximum number of tool call iterations" in lower or "error:" in lower:
        return ReviewDecision(status="need_more", summary="Execution hit errors/limits", next_step="Retry with narrower scope")
    if any(token in lower for token in ("wait", "pending", "await", "later", "外部", "等待")):
        return ReviewDecision(status="wait", summary="Waiting for external dependency", next_step="Resume when dependency is ready")
    return ReviewDecision(status="done", summary="Task appears complete", next_step="")


def parse_review_decision(raw: dict[str, Any] | None, result: str) -> ReviewDecision:
    """Parse review JSON and clamp invalid values."""
    fallback = fallback_review_decision(result)
    if not raw:
        return fallback

    status = raw.get("status")
    if status not in {"done", "wait", "need_more"}:
        status = fallback.status
    summary = str(raw.get("summary") or fallback.summary)
    next_step = str(raw.get("next_step") or fallback.next_step)
    return ReviewDecision(status=status, summary=summary, next_step=next_step)


def parse_project_tasks(raw: dict[str, Any] | None, user_task: str) -> list[ProjectTask]:
    """Parse task split JSON from LLM with deterministic fallback."""
    out: list[ProjectTask] = []
    if raw and isinstance(raw.get("tasks"), list):
        for i, item in enumerate(raw["tasks"][:8], start=1):
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            objective = str(item.get("objective") or "").strip()
            if not title and not objective:
                continue
            out.append(ProjectTask(task_id=f"T{i}", title=title or f"Task {i}", objective=objective or title))
    if out:
        return out

    # Fallback: split obvious bullet-like lines.
    candidate_lines = []
    for line in user_task.splitlines():
        clean = line.strip().lstrip("-*0123456789. ")
        if len(clean) >= 8 and line.strip() != clean:
            candidate_lines.append(clean)
    if candidate_lines:
        return [
            ProjectTask(task_id=f"T{i}", title=f"Subtask {i}", objective=line)
            for i, line in enumerate(candidate_lines[:8], start=1)
        ]

    return [ProjectTask(task_id="T1", title="Main task", objective=user_task.strip())]


def append_status(path: Path, section: str, lines: list[str]) -> None:
    """Append a status block to a trace file with lazy init."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        name = path.name.lower()
        if name == "paper.md":
            title = "Paper"
        elif name == "project.md":
            title = "Project"
        else:
            title = path.stem.replace("_", " ").title()
        path.write_text(
            f"# {title}\n\nAuto-generated execution trace for nanobot manager/executor loops.\n",
            encoding="utf-8",
        )

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    block = [f"\n## [{now}] {section}"]
    block.extend(f"- {line}" for line in lines)
    with path.open("a", encoding="utf-8") as f:
        f.write("\n".join(block) + "\n")
