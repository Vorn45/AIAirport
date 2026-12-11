export type ProviderName = "anthropic" | "gemini" | "openai" | "cli" | "mock";

export interface AgentRole {
  id: string;
  name: string;
  role_type: "leader" | "staff";
  provider: ProviderName;
  model: string;
  cli_command: string;
  description: string;
  allowed_paths: string[];
  denied_paths: string[];
  skills: string[];
  can_write_files: boolean;
  auto_created?: boolean;
  created_reason?: string;
}

export interface TeamConfig {
  team_name: string;
  max_review_rounds: number;
  default_verify_command: string;
  use_git_worktrees: boolean;
  max_skill_steps: number;
  max_run_tokens?: number;
  skip_leader_review_on_failed_check?: boolean;
  self_recovery?: boolean;
  recovery_after_failures?: number;
  max_recovery_rounds?: number;
  recovery_meeting?: boolean;
  max_auto_staff?: number;
  leader: AgentRole;
  reviewer?: AgentRole | null;
  memory?: AgentRole | null;
  staff: AgentRole[];
}

export interface ModelOption {
  label: string;
  provider: ProviderName;
  cli_command: string;
  model: string;
}

export interface ModelGroup {
  id: string;
  label: string;
  kind: "cli" | "api" | "mock";
  connected: boolean;
  hint: string;
  models: ModelOption[];
}

export interface FileLock {
  path_pattern: string;
  task_id: string;
  owner_role_id: string;
  acquired_at: string;
}

export interface FileChange {
  path: string;
  action: string;
  summary: string;
}

export interface VerificationCheck {
  command: string;
  exit_code: number;
  passed: boolean;
  stdout: string;
  stderr: string;
  duration_ms: number;
}

export interface ReviewDecision {
  approved: boolean;
  feedback: string;
  next_steps?: string[];
  checked_at: string;
}

export interface AgentTask {
  id: string;
  goal_id: string;
  title: string;
  description: string;
  assigned_role_id: string;
  owned_paths: string[];
  acceptance_criteria: string[];
  verify_command: string;
  depends_on: string[];
  status: string;
  attempts: number;
  max_attempts: number;
  staff_notes: string;
  files_changed: FileChange[];
  diff_patch: string;
  worktree_branch: string;
  command_logs: VerificationCheck[];
  verification: VerificationCheck | null;
  review: ReviewDecision | null;
  review_history?: ReviewDecision[];
  error: string;
}

export interface EventLog {
  timestamp: string;
  level: string;
  actor: string;
  event_type: string;
  message: string;
  task_id: string | null;
}

export interface AttachmentRef {
  id: string;
  filename: string;
  content_type: string;
  size_bytes: number;
  stored_path: string;
  text_preview: string;
}

export interface GoalRun {
  id: string;
  goal: string;
  workspace_dir: string;
  team_name: string;
  status: string;
  auto_approve: boolean;
  deep_mode?: boolean;
  alignment_score?: number;
  plan_summary: string;
  project_summary: {
    purpose?: string;
    stack?: string[];
    file_count?: number;
    manifests?: string[];
  };
  goal_understanding: string;
  clarification_questions: string[];
  attachments: AttachmentRef[];
  tasks: AgentTask[];
  events: EventLog[];
  final_summary: string;
  created_at: string;
  updated_at: string;
}

export interface CLIInfo {
  installed: boolean;
  path: string;
}

export interface ProvidersStatus {
  api_keys: {
    anthropic: boolean;
    gemini: boolean;
    openai: boolean;
  };
  openai_base_url?: string;
  clis: Record<string, CLIInfo>;
}

export interface RolePerformance {
  role_id: string;
  name: string;
  role_type: string;
  provider: string;
  model: string;
  tasks_assigned: number;
  tasks_approved: number;
  tasks_failed: number;
  first_pass_approvals: number;
  revision_rounds: number;
  boundary_violations: number;
  checks_passed: number;
  checks_failed: number;
  files_delivered: number;
  reviews_conducted: number;
  performance_score: number;
}

export interface PerformanceSummary {
  total_runs: number;
  completed_runs: number;
  roles: RolePerformance[];
}

export interface WorkspaceInspection {
  workspace_dir: string;
  exists: boolean;
  file_count: number;
  stack: string[];
  role_file_counts: Record<string, number>;
  unowned_files: number;
  files: { path: string; allowed_roles: string[] }[];
}

export interface LearnProjectResult {
  path: string;
  project_purpose: string;
  architecture_notes: string;
  stack: string[];
  file_count: number;
  suggested_verify_command: string;
  suggested_staff: AgentRole[];
  role_rationales: Record<string, string>;
  applied: boolean;
  team: TeamConfig;
}

export interface BrowseEntry {
  name: string;
  path: string;
  is_git?: boolean;
}

export interface FilesystemBrowse {
  current_path: string;
  parent_path: string;
  shortcuts: BrowseEntry[];
  directories: BrowseEntry[];
  error?: string;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status} ${res.statusText}: ${text}`);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () =>
    request<{ status: string; version: string; default_workspace: string }>("/api/health"),
  listClis: () => request<Record<string, CLIInfo>>("/api/clis"),
  listSkills: () => request<Record<string, { name: string; description: string }>>("/api/skills"),
  listModels: (live = true) => request<ModelGroup[]>(`/api/models?live=${live}`),
  providersStatus: () => request<ProvidersStatus>("/api/providers/status"),
  saveProviderKeys: (payload: {
    anthropic_api_key?: string;
    gemini_api_key?: string;
    openai_api_key?: string;
    openai_base_url?: string;
  }) =>
    request<ProvidersStatus>("/api/providers/keys", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  testProvider: (payload: { provider: string; model: string; cli_command: string }) =>
    request<{ ok: boolean; response?: unknown; error?: string }>("/api/providers/test", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  launchCliLogin: (cliName: string) =>
    request<{ launched: boolean; message?: string; error?: string }>("/api/clis/login", {
      method: "POST",
      body: JSON.stringify({ cli_name: cliName }),
    }),
  getPerformance: () => request<PerformanceSummary>("/api/performance"),
  inspectWorkspace: (path: string) =>
    request<WorkspaceInspection>(`/api/workspace/inspect?path=${encodeURIComponent(path)}`),
  learnProjectRoles: (path: string, applyToTeam = false) =>
    request<LearnProjectResult>("/api/workspace/learn-roles", {
      method: "POST",
      body: JSON.stringify({ path, apply_to_team: applyToTeam }),
    }),
  cloneRepo: (payload: {
    repo_url: string;
    target_parent_dir?: string;
    folder_name?: string;
    auto_learn?: boolean;
  }) =>
    request<{
      cloned: boolean;
      path: string;
      repo_url: string;
      learned: LearnProjectResult;
    }>("/api/workspace/clone", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  browseFilesystem: (path: string) =>
    request<FilesystemBrowse>(`/api/filesystem/browse?path=${encodeURIComponent(path)}`),
  nativePickFolder: (initialDir: string) =>
    request<{ selected: string; cancelled: boolean; error?: string }>(
      `/api/filesystem/native-pick?initial_dir=${encodeURIComponent(initialDir)}`,
      { method: "POST" }
    ),
  getTeam: () => request<TeamConfig>("/api/team"),
  updateTeam: (team: TeamConfig) =>
    request<TeamConfig>("/api/team", { method: "PUT", body: JSON.stringify(team) }),
  listRuns: () => request<GoalRun[]>("/api/runs"),
  getRun: (id: string) => request<GoalRun>(`/api/runs/${id}`),
  deleteRun: (id: string) =>
    request<{ deleted: boolean }>(`/api/runs/${id}`, { method: "DELETE" }),
  createRun: (payload: {
    goal: string;
    workspace_dir?: string;
    execute?: boolean;
    plan_only?: boolean;
    verify_command?: string;
    attachment_ids?: string[];
    clarify_if_unclear?: boolean;
    auto_approve?: boolean;
    deep_mode?: boolean;
  }) => request<GoalRun>("/api/runs", { method: "POST", body: JSON.stringify(payload) }),
  approveAllRun: (id: string) =>
    request<GoalRun>(`/api/runs/${id}/approve-all`, { method: "POST" }),
  clarifyRun: (id: string, answer: string, proceed = true) =>
    request<GoalRun>(`/api/runs/${id}/clarify`, {
      method: "POST",
      body: JSON.stringify({ answer, proceed }),
    }),
  uploadFiles: (files: { filename: string; content_type: string; content_base64: string }[]) =>
    request<AttachmentRef[]>("/api/uploads", {
      method: "POST",
      body: JSON.stringify({ files }),
    }),
  executeRun: (id: string) => request<GoalRun>(`/api/runs/${id}/execute`, { method: "POST" }),
  manualReview: (runId: string, taskId: string, approved: boolean, feedback: string) =>
    request<GoalRun>(`/api/runs/${runId}/tasks/${taskId}/review`, {
      method: "POST",
      body: JSON.stringify({ approved, feedback }),
    }),
  listLocks: () => request<FileLock[]>("/api/locks"),
  releaseLock: (taskId: string) =>
    request<{ released: number }>(`/api/locks/${taskId}`, { method: "DELETE" }),
};
