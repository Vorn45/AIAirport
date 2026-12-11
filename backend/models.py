"""Core domain models for Leader-Staff orchestration, role boundaries, and locks."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class RoleType(str, Enum):
    LEADER = "leader"
    STAFF = "staff"


class ProviderName(str, Enum):
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    OPENAI = "openai"
    CLI = "cli"
    MOCK = "mock"


class TaskStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    SUBMITTED = "submitted"
    CHECKING = "checking"
    CHANGES_REQUESTED = "changes_requested"
    APPROVED = "approved"
    BLOCKED = "blocked"
    FAILED = "failed"
    # Split by the Leader into smaller checkpoint tasks after repeated failed reports (kept for history).
    REPLACED = "replaced"


# A task in one of these states needs no more work.
DONE_TASK_STATUSES = {TaskStatus.APPROVED, TaskStatus.REPLACED}


class GoalStatus(str, Enum):
    CREATED = "created"
    NEEDS_CLARIFICATION = "needs_clarification"
    PLANNING = "planning"
    EXECUTING = "executing"
    VERIFYING = "verifying"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"


class AgentRole(BaseModel):
    """Defines a Leader or Staff role, its AI model/provider, and path boundaries."""

    id: str
    name: str
    role_type: RoleType = RoleType.STAFF
    provider: ProviderName = ProviderName.MOCK
    model: str = "gemini-3.5-flash-lite"
    cli_command: str = ""
    description: str = ""
    allowed_paths: list[str] = Field(default_factory=list)
    denied_paths: list[str] = Field(default_factory=list)
    skills: list[str] = Field(
        default_factory=lambda: [
            "analyze_project",
            "read_file",
            "search_code",
            "patch_file",
            "write_file",
            "run_command",
        ]
    )
    can_write_files: bool = True
    # Roles the Leader created itself during recovery. They are saved and never auto-deleted.
    auto_created: bool = False
    created_reason: str = ""


class TeamConfig(BaseModel):
    """Team hierarchy configuration with one Leader and multiple Staff roles."""

    team_name: str = "Core Engineering Squad"
    max_review_rounds: int = 2
    default_verify_command: str = ""
    use_git_worktrees: bool = False
    max_skill_steps: int = 6
    # --- token savings ---
    max_run_tokens: int = 0  # hard budget per run across all models; 0 = unlimited
    # Skip the (expensive) Leader review when the automated check already failed for a real
    # code reason: the failure output goes straight back to Staff.
    skip_leader_review_on_failed_check: bool = True
    # Don't re-review output that is byte-identical to something already approved for the same goal
    # (recorded in <workspace>/.agentctl/MEMORY.md).
    reuse_reviewed_work: bool = True
    # --- self-recovery: when a Staff report is rejected repeatedly ---
    self_recovery: bool = True
    recovery_after_failures: int = 2  # rejected reports before the Leader steps in
    max_recovery_rounds: int = 1  # how many times one task may be split (stops endless loops)
    recovery_meeting: bool = True  # ask every Staff role for input first (one short call each)
    max_auto_staff: int = 3  # new Staff roles the Leader may create per recovery
    leader: AgentRole
    # Optional cheaper model that does the per-task review/check instead of the Leader.
    reviewer: AgentRole | None = None
    # Optional cheap model that writes the compact project memory digest reused across runs.
    memory: AgentRole | None = None
    staff: list[AgentRole] = Field(default_factory=list)

    def get_role(self, role_id: str) -> AgentRole | None:
        if self.leader.id == role_id:
            return self.leader
        for member in self.staff:
            if member.id == role_id:
                return member
        return None


class FileLock(BaseModel):
    """Exclusive ownership lock preventing multiple staff roles from editing the same path."""

    path_pattern: str
    task_id: str
    owner_role_id: str
    acquired_at: datetime = Field(default_factory=utc_now)


class FileChange(BaseModel):
    """A single file operation proposed and executed by a Staff agent."""

    path: str
    action: str = "write"  # write | delete
    summary: str = ""


class VerificationCheck(BaseModel):
    """Result of running an automated verification command (tests/lint/build)."""

    command: str
    exit_code: int
    passed: bool
    stdout: str = ""
    stderr: str = ""
    duration_ms: int = 0


class ReviewDecision(BaseModel):
    """Leader's check decision, comment, and next-step recommendation on a Staff task."""

    approved: bool
    feedback: str = ""
    next_steps: list[str] = Field(default_factory=list)
    updated_verify_command: str | None = None
    checked_at: datetime = Field(default_factory=utc_now)


class AgentTask(BaseModel):
    """A scoped unit of work assigned by the Leader to one Staff role."""

    id: str
    goal_id: str
    title: str
    description: str
    assigned_role_id: str
    owned_paths: list[str] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    verify_command: str = ""
    depends_on: list[str] = Field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    attempts: int = 0
    max_attempts: int = 3
    staff_notes: str = ""
    files_changed: list[FileChange] = Field(default_factory=list)
    diff_patch: str = ""
    worktree_branch: str = ""
    command_logs: list[VerificationCheck] = Field(default_factory=list)
    verification: VerificationCheck | None = None
    review: ReviewDecision | None = None
    review_history: list[ReviewDecision] = Field(default_factory=list)
    error: str = ""
    recovery_depth: int = 0  # 0 = original plan task, 1 = checkpoint created by a recovery
    parent_task_id: str = ""  # the task this checkpoint was split from


class EventLog(BaseModel):
    """Structured timeline event for CLI streaming and dashboard monitoring."""

    timestamp: datetime = Field(default_factory=utc_now)
    level: str = "info"  # info | warn | error | success
    actor: str
    event_type: str
    message: str
    task_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AttachmentRef(BaseModel):
    """Uploaded reference file attached to a GoalRun for Leader and Staff context."""

    id: str
    filename: str
    content_type: str = "application/octet-stream"
    size_bytes: int = 0
    stored_path: str = ""
    text_preview: str = ""


class GoalRun(BaseModel):
    """Full lifecycle record for a single user goal executed by Leader + Staff."""

    id: str
    goal: str
    workspace_dir: str
    team_name: str
    status: GoalStatus = GoalStatus.CREATED
    auto_approve: bool = True
    deep_mode: bool = True
    alignment_score: int = 0
    plan_summary: str = ""
    project_summary: dict[str, Any] = Field(default_factory=dict)
    goal_understanding: str = ""
    clarification_questions: list[str] = Field(default_factory=list)
    attachments: list[AttachmentRef] = Field(default_factory=list)
    tasks: list[AgentTask] = Field(default_factory=list)
    events: list[EventLog] = Field(default_factory=list)
    final_summary: str = ""
    usage: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class CreateGoalRequest(BaseModel):
    """API request payload for launching a new goal."""

    goal: str
    workspace_dir: str | None = None
    execute: bool = True
    plan_only: bool = False
    verify_command: str | None = None
    attachment_ids: list[str] = Field(default_factory=list)
    clarify_if_unclear: bool = False
    auto_approve: bool = True
    deep_mode: bool = True
