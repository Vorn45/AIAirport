import { AgentRole, AgentTask, EventLog, FileLock, GoalRun, TeamConfig } from "./api";

type RobotMood = "idle" | "working" | "checking" | "approved" | "error";

interface CartoonWorkflowProps {
  team: TeamConfig | null;
  run: GoalRun | null;
  locks: FileLock[];
  selectedTaskId: string | null;
  onSelectTask: (taskId: string) => void;
}

const ROLE_ACCENTS: Record<string, string> = {
  leader: "#a855f7",
  backend_dev: "#3b82f6",
  frontend_dev: "#ec4899",
  qa_engineer: "#22c55e",
  docs_writer: "#f59e0b",
};

function accentForRole(roleId: string): string {
  return ROLE_ACCENTS[roleId] ?? "#06b6d4";
}

function moodLabel(mood: RobotMood): string {
  switch (mood) {
    case "working":
      return "ACTIVE";
    case "checking":
      return "CHECKING";
    case "approved":
      return "APPROVED";
    case "error":
      return "FIX NEEDED";
    default:
      return "READY";
  }
}

function CartoonRobotSvg({
  mood,
  accent,
  isLeader = false,
  size = 76,
}: {
  mood: RobotMood;
  accent: string;
  isLeader?: boolean;
  size?: number;
}) {
  const eyeColor =
    mood === "error" ? "#fbbf24" : mood === "approved" ? "#4ade80" : "#5eead4";

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 120 124"
      className={`cartoon-bot cartoon-bot-${mood}`}
      aria-hidden="true"
    >
      <defs>
        <linearGradient id={`bodyGrad-${accent}`} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#ffffff" />
          <stop offset="65%" stopColor="#e2e8f0" />
          <stop offset="100%" stopColor="#cbd5e1" />
        </linearGradient>
        <linearGradient id="visorGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#0f172a" />
          <stop offset="100%" stopColor="#020617" />
        </linearGradient>
      </defs>

      {/* Floor shadow */}
      <ellipse cx="60" cy="116" rx="22" ry="4" fill="rgba(0,0,0,0.45)" className="cartoon-shadow" />

      {/* Leader crown / role halo */}
      {isLeader ? (
        <path
          d="M44 13 L50 5 L60 11 L70 5 L76 13 Z"
          fill="#c084fc"
          stroke="#f3e8ff"
          strokeWidth="1.5"
        />
      ) : (
        <rect x="48" y="8" width="24" height="7" rx="3.5" fill={accent} opacity="0.85" />
      )}

      {/* Ear pods */}
      <rect x="17" y="30" width="11" height="22" rx="5.5" fill="#cbd5e1" stroke={accent} strokeWidth="1.5" />
      <rect x="92" y="30" width="11" height="22" rx="5.5" fill="#cbd5e1" stroke={accent} strokeWidth="1.5" />

      {/* Head */}
      <rect
        x="24"
        y="14"
        width="72"
        height="52"
        rx="20"
        fill={`url(#bodyGrad-${accent})`}
        stroke={accent}
        strokeWidth="2"
      />
      {/* Head specular highlight */}
      <path d="M34 21 Q45 17 58 19" stroke="#ffffff" strokeWidth="2.5" strokeLinecap="round" fill="none" opacity="0.8" />

      {/* Dark rounded visor */}
      <rect x="32" y="22" width="56" height="36" rx="13" fill="url(#visorGrad)" />

      {/* Facial expression */}
      {mood === "approved" && (
        <>
          <path d="M40 39 Q46 32 52 39" stroke={eyeColor} strokeWidth="3.5" strokeLinecap="round" fill="none" />
          <path d="M68 39 Q74 32 80 39" stroke={eyeColor} strokeWidth="3.5" strokeLinecap="round" fill="none" />
          <path d="M53 46 Q60 53 67 46" stroke={eyeColor} strokeWidth="3" strokeLinecap="round" fill="none" />
        </>
      )}
      {mood === "error" && (
        <>
          <path d="M41 34 L50 40 M50 34 L41 40" stroke={eyeColor} strokeWidth="3" strokeLinecap="round" />
          <path d="M70 34 L79 40 M79 34 L70 40" stroke={eyeColor} strokeWidth="3" strokeLinecap="round" />
          <path d="M53 49 Q60 44 67 49" stroke={eyeColor} strokeWidth="2.8" strokeLinecap="round" fill="none" />
        </>
      )}
      {(mood === "idle" || mood === "working" || mood === "checking") && (
        <>
          <path
            d={mood === "working" ? "M40 39 Q46 31 52 39 Z" : "M40 39 Q46 33 52 39 Z"}
            fill={eyeColor}
            className="cartoon-eyes"
          />
          <path
            d={mood === "working" ? "M68 39 Q74 31 80 39 Z" : "M68 39 Q74 33 80 39 Z"}
            fill={eyeColor}
            className="cartoon-eyes"
          />
          <path d="M54 45 Q60 51 66 45 Z" fill={eyeColor} />
        </>
      )}

      {/* Neck */}
      <rect x="49" y="64" width="22" height="9" rx="4" fill="#94a3b8" />

      {/* Arms */}
      <ellipse
        cx="27"
        cy="86"
        rx="7.5"
        ry="15"
        transform={mood === "working" || mood === "approved" ? "rotate(18 27 86)" : "rotate(10 27 86)"}
        fill="#e2e8f0"
        className={mood === "working" ? "cartoon-arm-left" : ""}
      />
      <ellipse
        cx="93"
        cy="86"
        rx="7.5"
        ry="15"
        transform={mood === "working" || mood === "approved" ? "rotate(-22 93 86)" : "rotate(-10 93 86)"}
        fill="#e2e8f0"
        className={mood === "working" || mood === "checking" ? "cartoon-arm-right" : ""}
      />

      {/* Torso */}
      <path
        d="M35 72 Q60 67 85 72 Q88 99 60 108 Q32 99 35 72 Z"
        fill={`url(#bodyGrad-${accent})`}
        stroke={accent}
        strokeWidth="1.6"
      />
      {/* Chest seam + status core */}
      <path d="M38 89 L50 89 L53 93 L67 93 L70 89 L82 89" stroke="#94a3b8" strokeWidth="1.5" fill="none" />
      <circle cx="60" cy="81" r="4" fill={accent} className={mood === "working" || mood === "checking" ? "cartoon-core-pulse" : ""} />
    </svg>
  );
}

function getLatestActorEvent(events: EventLog[], roleId: string): EventLog | null {
  for (let i = events.length - 1; i >= 0; i -= 1) {
    if (events[i].actor === roleId) return events[i];
  }
  return null;
}

function deriveLeaderState(
  role: AgentRole,
  run: GoalRun | null
): { mood: RobotMood; bubble: string } {
  if (!run) {
    return {
      mood: "idle",
      bubble: "Ready! Give me one goal and I will assign Staff without conflicts.",
    };
  }
  const latest = getLatestActorEvent(run.events, role.id);
  if (run.status === "completed") {
    return {
      mood: "approved",
      bubble: run.final_summary || "All Staff tasks checked & approved!",
    };
  }
  if (run.status === "awaiting_approval") {
    return {
      mood: "approved",
      bubble: "Checked all Staff work cleanly — waiting for your Boss approval!",
    };
  }
  if (run.status === "failed") {
    return {
      mood: "error",
      bubble: run.final_summary || latest?.message || "Some tasks need fixes.",
    };
  }
  if (run.status === "needs_clarification") {
    return {
      mood: "checking",
      bubble: "I need a quick answer from you before assigning Staff.",
    };
  }
  if (run.status === "planning") {
    return {
      mood: "checking",
      bubble: latest?.message || "Reading project & planning safe Staff lanes...",
    };
  }
  if (run.status === "verifying") {
    return {
      mood: "checking",
      bubble: latest?.message || "Running final cross-staff audit across all deliverables...",
    };
  }
  const checkingTask = run.tasks.find((t) => t.status === "checking");
  if (checkingTask) {
    return {
      mood: "checking",
      bubble: `Checking ${checkingTask.assigned_role_id}: ${checkingTask.title}`,
    };
  }
  return {
    mood: "working",
    bubble: latest?.message || `Coordinating ${run.tasks.length} Staff task(s)...`,
  };
}

function deriveStaffState(
  role: AgentRole,
  run: GoalRun | null,
  locks: FileLock[]
): {
  mood: RobotMood;
  bubble: string;
  activeTask: AgentTask | null;
  roleLocks: FileLock[];
} {
  const roleLocks = locks.filter((l) => l.owner_role_id === role.id);
  if (!run) {
    return {
      mood: "idle",
      bubble: `Standby in lane: ${role.allowed_paths.slice(0, 2).join(", ") || "assigned"}`,
      activeTask: null,
      roleLocks,
    };
  }
  const tasks = run.tasks.filter((t) => t.assigned_role_id === role.id);
  if (tasks.length === 0) {
    return {
      mood: "idle",
      bubble: "No task assigned in this run.",
      activeTask: null,
      roleLocks,
    };
  }
  const activeTask =
    tasks.find((t) => ["in_progress", "checking", "submitted", "changes_requested"].includes(t.status)) ??
    tasks.find((t) => ["failed", "blocked"].includes(t.status)) ??
    tasks.find((t) => t.status === "pending") ??
    tasks[tasks.length - 1];

  const latest = getLatestActorEvent(run.events, role.id);
  if (activeTask.status === "in_progress") {
    const nextHint =
      activeTask.review && !activeTask.review.approved
        ? activeTask.review.next_steps?.[0] || activeTask.review.feedback
        : "";
    return {
      mood: "working",
      bubble: nextHint
        ? `Fixing Leader point: ${nextHint}`
        : latest?.message || `Working on: ${activeTask.title}`,
      activeTask,
      roleLocks,
    };
  }
  if (activeTask.status === "checking" || activeTask.status === "submitted") {
    return {
      mood: "checking",
      bubble: `Submitted '${activeTask.title}' for Leader check!`,
      activeTask,
      roleLocks,
    };
  }
  if (activeTask.status === "approved") {
    return {
      mood: "approved",
      bubble: `Done! Leader approved '${activeTask.title}'.`,
      activeTask,
      roleLocks,
    };
  }
  if (["failed", "blocked", "changes_requested"].includes(activeTask.status)) {
    const nextPoint = activeTask.review?.next_steps?.[0];
    return {
      mood: "error",
      bubble:
        nextPoint
          ? `Leader -> Next: ${nextPoint}`
          : activeTask.error || activeTask.review?.feedback || `Fixing '${activeTask.title}'`,
      activeTask,
      roleLocks,
    };
  }
  if (activeTask.status === "pending" && activeTask.review && !activeTask.review.approved) {
    return {
      mood: "working",
      bubble: `Fixing per Leader point: ${activeTask.review.next_steps?.[0] || activeTask.review.feedback}`,
      activeTask,
      roleLocks,
    };
  }
  return {
    mood: "idle",
    bubble: `Queued: ${activeTask.title}`,
    activeTask,
    roleLocks,
  };
}

export default function CartoonWorkflow({
  team,
  run,
  locks,
  selectedTaskId,
  onSelectTask,
}: CartoonWorkflowProps) {
  if (!team) {
    return (
      <p style={{ color: "var(--muted)", fontSize: "0.85rem" }}>
        Loading cartoon workflow team...
      </p>
    );
  }

  const leaderState = deriveLeaderState(team.leader, run);
  const staffStates = team.staff.map((role) => ({
    role,
    ...deriveStaffState(role, run, locks),
  }));
  const anyStaffActive = staffStates.some((s) => s.mood === "working" || s.mood === "checking");

  const stages = [
    { key: "goal", label: "1. Goal", active: run !== null, done: Boolean(run) },
    {
      key: "plan",
      label: "2. Plan",
      active: run?.status === "planning" || run?.status === "needs_clarification",
      done: Boolean(run && run.tasks.length > 0),
    },
    {
      key: "work",
      label: "3. Staff Work",
      active: run?.status === "executing",
      done: Boolean(run && run.tasks.length > 0 && run.tasks.every((t) => t.status === "approved" || t.status === "replaced")),
    },
    {
      key: "check",
      label: "4. Leader Check",
      active:
        run?.status === "verifying" ||
        Boolean(run?.tasks.some((t) => t.status === "checking")),
      done: run?.status === "completed" || run?.status === "awaiting_approval",
    },
    {
      key: "done",
      label: "5. Complete",
      active: run?.status === "awaiting_approval",
      done: run?.status === "completed",
    },
  ];

  const recentEvents = run ? run.events.slice(-5).reverse() : [];

  return (
    <div className="cartoon-stage">
      <div className="cartoon-header">
        <div>
          <div className="section-label" style={{ margin: 0 }}>
            Cartoon Action Workflow
          </div>
          <div style={{ fontSize: "0.76rem", color: "var(--muted)" }}>
            Live animated company floor showing Leader &amp; Staff in action.
          </div>
        </div>
        {run && (
          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
            {run.alignment_score !== undefined && run.alignment_score > 0 && (
              <span className={`cli-pill mono ${run.alignment_score >= 99 ? "ok" : ""}`}>
                {run.alignment_score}%
              </span>
            )}
            <span className={`badge ${run.status}`}>{run.status}</span>
          </div>
        )}
      </div>

      {/* Stage progress ribbon */}
      <div className="cartoon-stages">
        {stages.map((st) => (
          <div
            key={st.key}
            className={`cartoon-stage-pill ${st.active ? "active" : ""} ${st.done ? "done" : ""}`}
          >
            {st.label}
          </div>
        ))}
      </div>

      {/* Tech Lead cartoon desk */}
      <div
        className={`cartoon-pod cartoon-pod-leader cartoon-pod-${leaderState.mood}`}
        style={{ borderColor: accentForRole(team.leader.id) }}
      >
        <div className="cartoon-pod-left">
          <CartoonRobotSvg
            mood={leaderState.mood}
            accent={accentForRole(team.leader.id)}
            isLeader
            size={84}
          />
          <span className={`cartoon-mood-pill mood-${leaderState.mood}`}>
            {moodLabel(leaderState.mood)}
          </span>
        </div>
        <div className="cartoon-pod-right">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
            <strong style={{ fontSize: "0.9rem" }}>{team.leader.name}</strong>
            <span className="badge planning">LEADER</span>
          </div>
          <div className="mono" style={{ color: "var(--muted)", fontSize: "0.72rem" }}>
            {team.leader.provider}:{team.leader.model}
          </div>
          <div className="cartoon-speech">{leaderState.bubble}</div>
        </div>
      </div>

      {/* Animated workflow connector */}
      <div className={`cartoon-connector ${anyStaffActive ? "flowing" : ""}`}>
        <div className="cartoon-connector-line" />
        <span className="cartoon-connector-label mono">
          {anyStaffActive
            ? "Tech Lead <-> Staff tasks in flight..."
            : `Controls ${team.staff.length} Staff bots (zero-conflict lanes)`}
        </span>
      </div>

      {/* Staff cartoon pods */}
      <div className="cartoon-staff-grid">
        {staffStates.map(({ role, mood, bubble, activeTask, roleLocks }) => {
          const accent = accentForRole(role.id);
          const isSelected = Boolean(activeTask && activeTask.id === selectedTaskId);
          return (
            <div
              key={role.id}
              className={`cartoon-pod cartoon-pod-${mood} ${isSelected ? "selected" : ""}`}
              style={{
                borderColor: isSelected ? "#60a5fa" : accent,
                cursor: activeTask ? "pointer" : "default",
              }}
              title={activeTask ? `Click to inspect task: ${activeTask.title}` : role.name}
              onClick={() => {
                if (activeTask) onSelectTask(activeTask.id);
              }}
            >
              <div className="cartoon-pod-left">
                <CartoonRobotSvg mood={mood} accent={accent} size={68} />
                <span className={`cartoon-mood-pill mood-${mood}`}>{moodLabel(mood)}</span>
              </div>
              <div className="cartoon-pod-right">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 4 }}>
                  <strong style={{ fontSize: "0.84rem" }}>{role.name}</strong>
                  {activeTask && <span className={`badge ${activeTask.status}`}>{activeTask.status}</span>}
                </div>
                <div className="mono" style={{ color: "var(--muted)", fontSize: "0.7rem" }}>
                  {role.id} &middot; {role.provider}
                </div>
                <div className="cartoon-speech">{bubble}</div>
                {roleLocks.length > 0 && (
                  <div className="mono" style={{ color: "#fbbf24", fontSize: "0.7rem", marginTop: 4 }}>
                    Lock: {roleLocks.map((l) => l.path_pattern).join(", ")}
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>

      {/* Live Cartoon Action Feed */}
      <div className="card" style={{ marginTop: 4 }}>
        <div className="section-label">Latest Action Beats</div>
        {recentEvents.length === 0 ? (
          <p style={{ color: "var(--muted)", fontSize: "0.78rem", margin: "4px 0 0" }}>
            Run a goal to watch the bots plan, code, verify, and check live.
          </p>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 5, marginTop: 6 }}>
            {recentEvents.map((ev, idx) => (
              <div key={idx} className="mono" style={{ fontSize: "0.72rem", lineHeight: 1.35 }}>
                <span style={{ color: accentForRole(ev.actor), fontWeight: 700 }}>{ev.actor}</span>:{" "}
                <span style={{ color: "var(--text)" }}>{ev.message}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
