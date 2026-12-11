import { ChangeEvent, DragEvent, useEffect, useRef, useState } from "react";
import {
  AgentRole,
  AgentTask,
  AttachmentRef,
  FileLock,
  FilesystemBrowse,
  GoalRun,
  LearnProjectResult,
  PerformanceSummary,
  ProviderName,
  ProvidersStatus,
  TeamConfig,
  WorkspaceInspection,
  api,
} from "./api";
import CartoonWorkflow from "./CartoonWorkflow";

type View = "threads" | "project" | "performance" | "team" | "locks";
type InspectorTab = "diff" | "checks" | "locks" | "action";

const PROVIDERS: ProviderName[] = ["mock", "cli", "anthropic", "gemini", "openai"];

function folderLabel(path: string): string {
  const parts = path.replace(/[\\/]+$/, "").split(/[\\/]/);
  return parts[parts.length - 1] || path;
}
const DEFAULT_SKILLS = [
  "analyze_project",
  "read_file",
  "search_code",
  "patch_file",
  "write_file",
  "run_command",
];

const MODEL_SUGGESTIONS = [
  "gemini-4-hydrogen-medium",
  "gemini-4-hydrogen-low",
  "gemini-4-hydrogen-high",
  "gemini-4-hydrogen-xhigh",
  "claude-sonnet-4-20250514",
  "claude-opus-4-20250514",
  "gemini-3.5-flash",
  "gemini-3.5-flash-lite",
  "gemini-flash-latest",
  "gpt-4.1",
  "gpt-4.1-mini",
  "qwen2.5-coder",
  "llama3.3",
  "mock-demo",
];

interface RoleModelChoice {
  provider: ProviderName;
  model: string;
  cli_command?: string;
}

const DEFAULT_CHOICE_BY_PROVIDER: Record<ProviderName, RoleModelChoice> = {
  anthropic: { provider: "anthropic", model: "claude-sonnet-4-20250514", cli_command: "" },
  gemini: { provider: "gemini", model: "gemini-3.5-flash", cli_command: "" },
  openai: { provider: "openai", model: "gpt-4.1", cli_command: "" },
  cli: { provider: "cli", model: "cli-claude", cli_command: "claude" },
  mock: { provider: "mock", model: "mock-demo", cli_command: "" },
};

function defaultChoiceForRole(
  role: AgentRole,
  nextProvider: ProviderName,
  ps: ProvidersStatus | null = null
): RoleModelChoice {
  if (nextProvider === "gemini" && role.role_type === "staff" && role.id !== "qa_engineer") {
    return { provider: "gemini", model: "gemini-3.5-flash-lite", cli_command: "" };
  }
  if (nextProvider === "openai" && role.role_type === "staff" && role.id !== "qa_engineer") {
    return { provider: "openai", model: "gpt-4.1-mini", cli_command: "" };
  }
  if (nextProvider === "cli") {
    const defaultCmd = ps?.clis?.agy?.installed ? "agy" : "claude";
    const cmd = role.cli_command || defaultCmd;
    if (cmd.toLowerCase() === "agy") {
      return {
        provider: "cli",
        model:
          role.role_type === "leader" || role.id === "qa_engineer"
            ? "gemini-4-hydrogen-medium"
            : "gemini-4-hydrogen-low",
        cli_command: "agy",
      };
    }
    return { provider: "cli", model: `cli-${cmd}`, cli_command: cmd };
  }
  return DEFAULT_CHOICE_BY_PROVIDER[nextProvider];
}

function missingKeyForProvider(
  provider: ProviderName,
  ps: ProvidersStatus | null,
  cliCmd = ""
): string | null {
  if (!ps) return null;
  if (provider === "anthropic" && !ps.api_keys.anthropic) return "ANTHROPIC_API_KEY";
  if (provider === "gemini" && !ps.api_keys.gemini) return "GEMINI_API_KEY";
  if (provider === "openai" && !ps.api_keys.openai) return "OPENAI_API_KEY";
  if (provider === "cli") {
    const cmd = (cliCmd || "claude").trim();
    if (ps.clis[cmd] && !ps.clis[cmd].installed) return `CLI '${cmd}'`;
  }
  return null;
}

interface TeamPreset {
  id: string;
  label: string;
  summary: string;
  leader: RoleModelChoice;
  staffDefault: RoleModelChoice;
  staffOverrides?: Record<string, RoleModelChoice>;
  defaultOpenAiBaseUrl?: string;
}

const TEAM_PRESETS: TeamPreset[] = [
  {
    id: "antigravity_cli",
    label: "Antigravity (agy Signed-In)",
    summary: "Uses your signed-in Antigravity CLI account (no API key needed)",
    leader: { provider: "cli", model: "gemini-4-hydrogen-medium", cli_command: "agy" },
    staffDefault: { provider: "cli", model: "gemini-4-hydrogen-low", cli_command: "agy" },
    staffOverrides: {
      qa_engineer: { provider: "cli", model: "gemini-4-hydrogen-medium", cli_command: "agy" },
    },
  },
  {
    id: "claude_leader_gemini_staff",
    label: "Claude Leader + Gemini Staff",
    summary: "Anthropic Claude leads & checks; Gemini 3.5 handles staff tasks",
    leader: { provider: "anthropic", model: "claude-sonnet-4-20250514", cli_command: "" },
    staffDefault: { provider: "gemini", model: "gemini-3.5-flash-lite", cli_command: "" },
    staffOverrides: {
      qa_engineer: { provider: "gemini", model: "gemini-3.5-flash", cli_command: "" },
    },
  },
  {
    id: "all_gemini",
    label: "All Gemini",
    summary: "Gemini 3.5 Flash for Leader/QA, Flash-Lite for Staff",
    leader: { provider: "gemini", model: "gemini-3.5-flash", cli_command: "" },
    staffDefault: { provider: "gemini", model: "gemini-3.5-flash-lite", cli_command: "" },
    staffOverrides: {
      qa_engineer: { provider: "gemini", model: "gemini-3.5-flash", cli_command: "" },
    },
  },
  {
    id: "all_claude",
    label: "All Claude",
    summary: "Anthropic Claude Sonnet 4 across Leader & all Staff",
    leader: { provider: "anthropic", model: "claude-sonnet-4-20250514", cli_command: "" },
    staffDefault: { provider: "anthropic", model: "claude-sonnet-4-20250514", cli_command: "" },
  },
  {
    id: "openai_squad",
    label: "OpenAI Squad",
    summary: "GPT-4.1 for Leader/QA and GPT-4.1 Mini for Staff",
    leader: { provider: "openai", model: "gpt-4.1", cli_command: "" },
    staffDefault: { provider: "openai", model: "gpt-4.1-mini", cli_command: "" },
    staffOverrides: {
      qa_engineer: { provider: "openai", model: "gpt-4.1", cli_command: "" },
    },
  },
  {
    id: "local_ollama",
    label: "Local Ollama",
    summary: "Local models via OpenAI-compatible http://localhost:11434/v1",
    leader: { provider: "openai", model: "qwen2.5-coder", cli_command: "" },
    staffDefault: { provider: "openai", model: "qwen2.5-coder", cli_command: "" },
    defaultOpenAiBaseUrl: "http://localhost:11434/v1",
  },
  {
    id: "cli_agents",
    label: "CLI Agents",
    summary: "Use local installed CLI agents (claude / codex / gemini)",
    leader: { provider: "cli", model: "cli-claude", cli_command: "claude" },
    staffDefault: { provider: "cli", model: "cli-claude", cli_command: "claude" },
  },
  {
    id: "mock_demo",
    label: "Mock Demo",
    summary: "Offline simulated squad (no API key or cost)",
    leader: { provider: "mock", model: "mock-demo", cli_command: "" },
    staffDefault: { provider: "mock", model: "mock-demo", cli_command: "" },
  },
];

const AI_LINK_GUIDES = [
  {
    name: "Antigravity (agy Account Sign-In)",
    steps: "No API key needed! Click 'Launch agy Sign-In' under Connect Keys / Account Sign-In (or run 'agy' once in terminal to sign in with Google). Then click 'Antigravity (agy Signed-In)'.",
  },
  {
    name: "Claude Account / Anthropic API",
    steps: "Account Sign-In: install Claude Code CLI and run 'claude login' with your Claude Pro/Max account. Or via API: paste key at console.anthropic.com (sk-ant-...) into ANTHROPIC_API_KEY.",
  },
  {
    name: "Gemini (Google AI Studio Key)",
    steps: "Create a key at aistudio.google.com/apikey and paste into GEMINI_API_KEY (or use Antigravity 'agy' CLI for Google account sign-in).",
  },
  {
    name: "OpenAI / Codex Account / OpenRouter",
    steps: "Account Sign-In: install OpenAI Codex CLI and run 'codex login' with ChatGPT Plus/Pro. Or via API: paste OPENAI_API_KEY (and optional Base URL for OpenRouter/Groq).",
  },
  {
    name: "Local Ollama (Free Offline)",
    steps: "Run 'ollama serve' and pull a model (e.g. 'ollama pull qwen2.5-coder'). Click Local Ollama preset, set Base URL to http://localhost:11434/v1, and save any dummy key like 'ollama'.",
  },
];

function DiffBlock({ patch }: { patch: string }) {
  if (!patch.trim()) {
    return <p style={{ color: "var(--muted)", fontSize: "0.84rem" }}>No diff captured yet.</p>;
  }
  return (
    <div className="diff-view">
      {patch.split("\n").map((line, i) => {
        let cls = "";
        if (line.startsWith("+") && !line.startsWith("+++")) cls = "diff-add";
        else if (line.startsWith("-") && !line.startsWith("---")) cls = "diff-del";
        else if (line.startsWith("@@") || line.startsWith("diff ")) cls = "diff-hunk";
        return (
          <div key={i} className={cls}>
            {line || " "}
          </div>
        );
      })}
    </div>
  );
}

export default function App() {
  const [view, setView] = useState<View>("threads");
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("diff");
  const [healthText, setHealthText] = useState("Connecting...");
  const [providersStatus, setProvidersStatus] = useState<ProvidersStatus | null>(null);
  const [performance, setPerformance] = useState<PerformanceSummary | null>(null);
  const [team, setTeam] = useState<TeamConfig | null>(null);
  const [runs, setRuns] = useState<GoalRun[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [selectedTaskId, setSelectedTaskId] = useState<string | null>(null);
  const [locks, setLocks] = useState<FileLock[]>([]);

  const [goal, setGoal] = useState("");
  const [workspaceDir, setWorkspaceDir] = useState("./demo_workspace");
  const [verifyCmd, setVerifyCmd] = useState("");
  const [scanPath, setScanPath] = useState("./demo_workspace");
  const [inspection, setInspection] = useState<WorkspaceInspection | null>(null);
  const [learnedProject, setLearnedProject] = useState<LearnProjectResult | null>(null);
  const [autoAssignOnSelect, setAutoAssignOnSelect] = useState(true);
  const [learningMsg, setLearningMsg] = useState("");
  const [cloneRepoUrl, setCloneRepoUrl] = useState("");
  const [cloneParentDir, setCloneParentDir] = useState("");
  const [browserOpen, setBrowserOpen] = useState(false);
  const [browseData, setBrowseData] = useState<FilesystemBrowse | null>(null);
  const [skillCatalog, setSkillCatalog] = useState<Record<string, { name: string; description: string }>>({});
  const [newRoleId, setNewRoleId] = useState("");
  const [newRoleName, setNewRoleName] = useState("");
  const [newRolePaths, setNewRolePaths] = useState("");
  const [attachments, setAttachments] = useState<AttachmentRef[]>([]);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [clarifyFirst, setClarifyFirst] = useState(false);
  const [autoApprove, setAutoApprove] = useState(true);
  const [deepMode, setDeepMode] = useState(true);
  const [clarifyAnswer, setClarifyAnswer] = useState("");
  const [bossNote, setBossNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [anthropicKey, setAnthropicKey] = useState("");
  const [geminiKey, setGeminiKey] = useState("");
  const [openaiKey, setOpenaiKey] = useState("");
  const [openaiBaseUrl, setOpenaiBaseUrl] = useState("");
  const [showKeySetup, setShowKeySetup] = useState(false);
  const [showLinkGuide, setShowLinkGuide] = useState(false);
  const [keysSavedMsg, setKeysSavedMsg] = useState("");
  const [teamSavedMsg, setTeamSavedMsg] = useState("");
  const [testResults, setTestResults] = useState<Record<string, { ok: boolean; text: string }>>({});
  const [editingPathsId, setEditingPathsId] = useState<string | null>(null);
  const [editAllowedText, setEditAllowedText] = useState("");
  const [editDeniedText, setEditDeniedText] = useState("");

  async function refreshAll() {
    try {
      const [h, ps, perf, t, r, l, sk] = await Promise.all([
        api.health(),
        api.providersStatus(),
        api.getPerformance(),
        api.getTeam(),
        api.listRuns(),
        api.listLocks(),
        api.listSkills(),
      ]);
      setHealthText(`v${h.version} online`);
      setProvidersStatus(ps);
      setOpenaiBaseUrl(ps.openai_base_url || "");
      setPerformance(perf);
      setTeam(t);
      setRuns(r);
      setLocks(l);
      setSkillCatalog(sk);
      if (!selectedRunId && r.length > 0) {
        setSelectedRunId(r[0].id);
        if (r[0].tasks.length > 0) {
          setSelectedTaskId(r[0].tasks[0].id);
        }
      }
      setError("");
    } catch (err) {
      setHealthText("Disconnected");
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  useEffect(() => {
    void refreshAll();
  }, []);

  const selectedRun = runs.find((r) => r.id === selectedRunId) ?? null;
  const selectedTask: AgentTask | null =
    selectedRun?.tasks.find((t) => t.id === selectedTaskId) ??
    selectedRun?.tasks[0] ??
    null;

  useEffect(() => {
    if (!selectedRun) return;
    const active = ![
      "completed",
      "failed",
      "awaiting_approval",
      "needs_clarification",
    ].includes(selectedRun.status);
    if (!active) return;
    const timer = window.setInterval(() => {
      void api.getRun(selectedRun.id).then((updated) => {
        setRuns((prev) => prev.map((r) => (r.id === updated.id ? updated : r)));
        if (!selectedTaskId && updated.tasks.length > 0) {
          setSelectedTaskId(updated.tasks[0].id);
        }
      });
      void api.listLocks().then(setLocks);
      void api.getPerformance().then(setPerformance);
      void api.getTeam().then(setTeam);
    }, 750);
    return () => window.clearInterval(timer);
  }, [selectedRun?.id, selectedRun?.status, selectedTaskId]);

  async function uploadFileList(fileList: FileList | null) {
    if (!fileList || fileList.length === 0) return;
    setBusy(true);
    setError("");
    try {
      const payload = await Promise.all(
        Array.from(fileList).map(async (file) => {
          const buf = new Uint8Array(await file.arrayBuffer());
          let bin = "";
          const chunk = 0x8000;
          for (let i = 0; i < buf.length; i += chunk) {
            bin += String.fromCharCode(...buf.subarray(i, i + chunk));
          }
          return {
            filename: file.name,
            content_type: file.type || "application/octet-stream",
            content_base64: btoa(bin),
          };
        })
      );
      const uploaded = await api.uploadFiles(payload);
      setAttachments((prev) => [...prev, ...uploaded]);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function handleFileInput(e: ChangeEvent<HTMLInputElement>) {
    await uploadFileList(e.target.files);
    e.target.value = "";
  }

  async function handleDropFiles(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    await uploadFileList(e.dataTransfer.files);
  }

  async function handleLaunch(planOnly: boolean, customGoal?: string) {
    const goalText = (customGoal ?? goal).trim();
    if (!goalText) return;
    setBusy(true);
    setError("");
    try {
      const created = await api.createRun({
        goal: goalText,
        workspace_dir: workspaceDir.trim() || undefined,
        execute: !planOnly,
        plan_only: planOnly,
        verify_command: verifyCmd.trim() || undefined,
        attachment_ids: customGoal ? [] : attachments.map((a) => a.id),
        clarify_if_unclear: customGoal || autoApprove ? false : clarifyFirst,
        auto_approve: customGoal ? true : autoApprove,
        deep_mode: customGoal ? true : deepMode,
      });
      setRuns((prev) => [created, ...prev]);
      setSelectedRunId(created.id);
      setSelectedTaskId(created.tasks[0]?.id ?? null);
      setView("threads");
      if (!customGoal) {
        setGoal("");
        setAttachments([]);
      }
      void api.getPerformance().then(setPerformance);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function handleClarifySubmit(runId: string, proceed = true) {
    setBusy(true);
    setError("");
    try {
      const updated = await api.clarifyRun(runId, clarifyAnswer, proceed);
      setRuns((prev) =>
        prev.map((r) => (r.id === updated.id ? { ...updated, status: "executing" } : r))
      );
      setClarifyAnswer("");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function handleApproveAll(runId: string) {
    setBusy(true);
    setError("");
    try {
      const updated = await api.approveAllRun(runId);
      setRuns((prev) => prev.map((r) => (r.id === updated.id ? updated : r)));
      void api.getPerformance().then(setPerformance);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function handleExecutePlanned(runId: string) {
    setBusy(true);
    try {
      const updated = await api.executeRun(runId);
      setRuns((prev) =>
        prev.map((r) => (r.id === updated.id ? { ...updated, status: "executing" } : r))
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function handleDeleteRun(runId: string) {
    try {
      await api.deleteRun(runId);
      setRuns((prev) => {
        const next = prev.filter((r) => r.id !== runId);
        if (selectedRunId === runId) {
          setSelectedRunId(next[0]?.id ?? null);
          setSelectedTaskId(next[0]?.tasks[0]?.id ?? null);
        }
        return next;
      });
      void api.getPerformance().then(setPerformance);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  async function handleScanProject(overridePath?: string) {
    const target = overridePath ?? scanPath;
    setBusy(true);
    setError("");
    try {
      const res = await api.inspectWorkspace(target);
      setInspection(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function handleLearnProject(overridePath?: string, applyToTeam = true) {
    const target = (overridePath ?? scanPath ?? workspaceDir).trim() || workspaceDir;
    setBusy(true);
    setError("");
    setLearningMsg("Tech Lead is reading & learning the project structure...");
    try {
      const res = await api.learnProjectRoles(target, applyToTeam);
      setLearnedProject(res);
      if (res.applied) {
        setTeam(res.team);
        setVerifyCmd(res.suggested_verify_command || "");
        setLearningMsg(
          `Tech Lead learned project (${res.stack.join(", ") || "Multi-file"}) and assigned ${res.suggested_staff.length} conflict-free Staff roles.`
        );
        void api.getPerformance().then(setPerformance);
      } else {
        setLearningMsg(`Tech Lead analyzed project and prepared ${res.suggested_staff.length} suggested roles.`);
      }
      const insp = await api.inspectWorkspace(target);
      setInspection(insp);
    } catch (err) {
      setLearningMsg("");
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function handleCloneRepo() {
    const url = cloneRepoUrl.trim();
    if (!url) return;
    setBusy(true);
    setError("");
    setLearningMsg(`Cloning ${url} and having Tech Lead learn the project...`);
    try {
      const res = await api.cloneRepo({
        repo_url: url,
        target_parent_dir: cloneParentDir.trim() || undefined,
        auto_learn: autoAssignOnSelect,
      });
      setScanPath(res.path);
      setWorkspaceDir(res.path);
      setLearnedProject(res.learned);
      setCloneRepoUrl("");
      if (res.learned.applied) {
        setTeam(res.learned.team);
        setVerifyCmd(res.learned.suggested_verify_command || "");
        setLearningMsg(
          `Cloned into ${res.path}. Tech Lead learned (${res.learned.stack.join(", ") || "Multi-file"}) and assigned ${res.learned.suggested_staff.length} Staff roles.`
        );
        void api.getPerformance().then(setPerformance);
      } else {
        setLearningMsg(`Cloned repository into ${res.path}.`);
      }
      const insp = await api.inspectWorkspace(res.path);
      setInspection(insp);
    } catch (err) {
      setLearningMsg("");
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function openFolderBrowser(startPath = "") {
    setBrowserOpen(true);
    try {
      const data = await api.browseFilesystem(startPath);
      setBrowseData(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  async function handleNativePick() {
    setBusy(true);
    try {
      const res = await api.nativePickFolder(scanPath || workspaceDir);
      if (res.selected) {
        setScanPath(res.selected);
        setWorkspaceDir(res.selected);
        setVerifyCmd("");
        await handleScanProject(res.selected);
        if (autoAssignOnSelect) {
          await handleLearnProject(res.selected, true);
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function chooseFolderFromBrowser(chosenPath: string) {
    setBrowserOpen(false);
    setScanPath(chosenPath);
    setWorkspaceDir(chosenPath);
    setVerifyCmd("");
    await handleScanProject(chosenPath);
    if (autoAssignOnSelect) {
      await handleLearnProject(chosenPath, true);
    }
  }

  async function handleBossReview(approved: boolean) {
    if (!selectedRun || !selectedTask) return;
    setBusy(true);
    try {
      const updated = await api.manualReview(selectedRun.id, selectedTask.id, approved, bossNote);
      setRuns((prev) => prev.map((r) => (r.id === updated.id ? updated : r)));
      setBossNote("");
      void api.getPerformance().then(setPerformance);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function persistTeam(nextTeam: TeamConfig, okMessage = "Team configuration saved.") {
    setTeam(nextTeam);
    setBusy(true);
    setTeamSavedMsg("");
    try {
      const saved = await api.updateTeam(nextTeam);
      setTeam(saved);
      setTeamSavedMsg(okMessage);
      void api.getPerformance().then(setPerformance);
      setError("");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function handleSaveTeam() {
    if (!team) return;
    await persistTeam(team, "Team configuration saved.");
  }

  async function handleSaveKeys() {
    setBusy(true);
    setKeysSavedMsg("");
    setError("");
    try {
      const payload: {
        anthropic_api_key?: string;
        gemini_api_key?: string;
        openai_api_key?: string;
        openai_base_url?: string;
      } = {
        openai_base_url: openaiBaseUrl.trim(),
      };
      if (anthropicKey.trim()) payload.anthropic_api_key = anthropicKey.trim();
      if (geminiKey.trim()) payload.gemini_api_key = geminiKey.trim();
      if (openaiKey.trim()) payload.openai_api_key = openaiKey.trim();
      const updated = await api.saveProviderKeys(payload);
      setProvidersStatus(updated);
      setAnthropicKey("");
      setGeminiKey("");
      setOpenaiKey("");
      setOpenaiBaseUrl(updated.openai_base_url || "");
      setKeysSavedMsg("API keys saved to .env and active now.");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function handleLaunchCliLogin(cliName: string) {
    setBusy(true);
    setError("");
    setKeysSavedMsg("");
    try {
      const res = await api.launchCliLogin(cliName);
      if (res.launched) {
        setKeysSavedMsg(res.message || `Opened terminal sign-in for ${cliName}.`);
      } else {
        setError(res.error || `Could not launch ${cliName} sign-in.`);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function handleTestRole(role: AgentRole) {
    setBusy(true);
    setError("");
    setTestResults((prev) => ({ ...prev, [role.id]: { ok: true, text: "Testing connection..." } }));
    try {
      const res = await api.testProvider({
        provider: role.provider,
        model: role.model,
        cli_command: role.cli_command,
      });
      setTestResults((prev) => ({
        ...prev,
        [role.id]: {
          ok: res.ok,
          text: res.ok
            ? `Connected (${role.provider}/${role.model})`
            : `Failed: ${res.error || "Unknown error"}`,
        },
      }));
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setTestResults((prev) => ({ ...prev, [role.id]: { ok: false, text: `Failed: ${msg}` } }));
    } finally {
      setBusy(false);
    }
  }

  async function applyTeamPreset(preset: TeamPreset) {
    if (!team) return;
    const applyChoice = (role: AgentRole, choice: RoleModelChoice): AgentRole => ({
      ...role,
      provider: choice.provider,
      model: choice.model,
      cli_command: choice.cli_command ?? "",
    });
    const nextTeam: TeamConfig = {
      ...team,
      leader: applyChoice(team.leader, preset.leader),
      staff: team.staff.map((s) =>
        applyChoice(s, preset.staffOverrides?.[s.id] ?? preset.staffDefault)
      ),
    };
    setTeam(nextTeam);
    setTeamSavedMsg("");
    setTestResults({});
    if (preset.defaultOpenAiBaseUrl && !openaiBaseUrl.trim()) {
      setOpenaiBaseUrl(preset.defaultOpenAiBaseUrl);
    }
    const missingKeys = Array.from(
      new Set(
        [nextTeam.leader, ...nextTeam.staff]
          .map((r) => missingKeyForProvider(r.provider, providersStatus, r.cli_command))
          .filter((x): x is string => Boolean(x))
      )
    );
    if (missingKeys.length > 0 && preset.id !== "cli_agents") {
      setShowKeySetup(true);
    }
    setBusy(true);
    try {
      const saved = await api.updateTeam(nextTeam);
      setTeam(saved);
      setTeamSavedMsg(
        missingKeys.length > 0
          ? `Saved preset "${preset.label}" — still needs ${missingKeys.join(", ")} (paste it above, or pick a Ready preset).`
          : `Applied preset "${preset.label}" and saved.`
      );
      setError("");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  function startEditPaths(role: AgentRole) {
    setEditingPathsId(role.id);
    setEditAllowedText(role.allowed_paths.join(", "));
    setEditDeniedText(role.denied_paths.join(", "));
  }

  function saveEditPaths(roleId: string) {
    if (!team) return;
    const parseGlobs = (raw: string) =>
      raw
        .split(",")
        .map((x) => x.trim())
        .filter(Boolean);
    const allowed = parseGlobs(editAllowedText);
    if (allowed.length === 0) {
      setError("Each staff role needs at least one allowed path glob.");
      return;
    }
    const nextTeam = buildUpdatedTeam(team, roleId, {
      allowed_paths: allowed,
      denied_paths: parseGlobs(editDeniedText),
    });
    setEditingPathsId(null);
    void persistTeam(nextTeam, `Saved updated paths for '${roleId}'.`);
  }

  function removeStaffRole(roleId: string) {
    if (!team) return;
    const nextTeam = { ...team, staff: team.staff.filter((s) => s.id !== roleId) };
    void persistTeam(nextTeam, `Removed role '${roleId}' and saved.`);
  }

  function buildUpdatedTeam(base: TeamConfig, roleId: string, patch: Partial<AgentRole>): TeamConfig {
    if (base.leader.id === roleId) {
      return { ...base, leader: { ...base.leader, ...patch } };
    }
    return {
      ...base,
      staff: base.staff.map((s) => (s.id === roleId ? { ...s, ...patch } : s)),
    };
  }

  function updateRole(roleId: string, patch: Partial<AgentRole>) {
    if (!team) return;
    setTeam(buildUpdatedTeam(team, roleId, patch));
  }

  function changeRoleProvider(role: AgentRole, nextProvider: ProviderName) {
    if (!team) return;
    const choice = defaultChoiceForRole(role, nextProvider, providersStatus);
    const nextTeam = buildUpdatedTeam(team, role.id, {
      provider: choice.provider,
      model: choice.model,
      cli_command: choice.cli_command ?? "",
    });
    setTestResults((prev) => {
      const copy = { ...prev };
      delete copy[role.id];
      return copy;
    });
    void persistTeam(
      nextTeam,
      `Saved ${role.id} -> ${choice.provider} / ${choice.cli_command || choice.model}.`
    );
  }

  function toggleRoleSkill(roleId: string, skillId: string) {
    if (!team) return;
    const role = team.leader.id === roleId ? team.leader : team.staff.find((s) => s.id === roleId);
    if (!role) return;
    const current = role.skills || [];
    const next = current.includes(skillId)
      ? current.filter((x) => x !== skillId)
      : [...current, skillId];
    const nextTeam = buildUpdatedTeam(team, roleId, { skills: next });
    void persistTeam(nextTeam, `Saved skills for '${roleId}'.`);
  }

  function handleAddStaffRole() {
    if (!team) return;
    const id = newRoleId.trim().toLowerCase().replace(/[^a-z0-9_]/g, "_");
    const name = newRoleName.trim() || id;
    const paths = newRolePaths
      .split(",")
      .map((p) => p.trim())
      .filter(Boolean);
    if (!id || paths.length === 0) {
      setError("Enter a Role ID and at least one allowed path (e.g., db/**).");
      return;
    }
    if (team.leader.id === id || team.staff.some((s) => s.id === id)) {
      setError(`Role '${id}' already exists.`);
      return;
    }
    const created: AgentRole = {
      id,
      name,
      role_type: "staff",
      provider: team.staff[0]?.provider ?? "mock",
      model: team.staff[0]?.model ?? "gemini-3.5-flash-lite",
      cli_command: team.staff[0]?.cli_command ?? "",
      description: `Custom staff role owning ${paths.join(", ")}`,
      allowed_paths: paths,
      denied_paths: [],
      skills: ["read_file", "search_code", "patch_file", "write_file"],
      can_write_files: true,
    };
    const nextTeam = { ...team, staff: [...team.staff, created] };
    setNewRoleId("");
    setNewRoleName("");
    setNewRolePaths("");
    void persistTeam(nextTeam, `Added Staff role '${id}' and saved.`);
  }

  const anyLiveKey =
    providersStatus &&
    (providersStatus.api_keys.anthropic ||
      providersStatus.api_keys.gemini ||
      providersStatus.api_keys.openai);
  const anyLiveRole =
    team &&
    (team.leader.provider !== "mock" || team.staff.some((s) => s.provider !== "mock"));

  return (
    <div className={`shell ${view === "threads" ? "" : "wide"}`}>
      {/* LEFT SIDEBAR */}
      <aside className="sidebar">
        <div className="brand-box" style={{ display: "flex", flexDirection: "column", alignItems: "center", textAlign: "center", gap: 4 }}>
          <img
            src="/favicon.svg"
            alt="AIAirport logo"
            style={{ width: 64, height: 53, display: "block" }}
          />
          <h1 style={{ fontSize: "1.18rem", letterSpacing: "-0.02em" }}>AIAirport</h1>
          <p>
            Leader &amp; Staff Control &middot; {healthText}
          </p>
        </div>

        <nav className="nav-stack">
          <button
            className={`nav-btn ${view === "threads" ? "active" : ""}`}
            onClick={() => setView("threads")}
          >
            Goal Threads ({runs.length})
          </button>
          <button
            className={`nav-btn ${view === "project" ? "active" : ""}`}
            onClick={() => {
              setView("project");
              if (!inspection) void handleScanProject();
            }}
          >
            Project Access Map
          </button>
          <button
            className={`nav-btn ${view === "performance" ? "active" : ""}`}
            onClick={() => {
              setView("performance");
              void api.getPerformance().then(setPerformance);
            }}
          >
            Role Performance (KPI)
          </button>
          <button
            className={`nav-btn ${view === "team" ? "active" : ""}`}
            onClick={() => setView("team")}
          >
            Company Roles &amp; AI Links
          </button>
          <button
            className={`nav-btn ${view === "locks" ? "active" : ""}`}
            onClick={() => setView("locks")}
          >
            Active Locks ({locks.length})
          </button>
        </nav>

        <div>
          <div className="section-label">Connection Status</div>
          <div className="cli-pills">
            <span className={`cli-pill mono ${anyLiveKey || anyLiveRole ? "ok" : ""}`}>
              {anyLiveRole ? "Live AI" : "Mock Demo"}
            </span>
            {providersStatus &&
              Object.entries(providersStatus.clis).map(([name, info]) => (
                <span
                  key={name}
                  className={`cli-pill mono ${info.installed ? "ok" : ""}`}
                  title={info.path || "Not installed"}
                >
                  {name}: {info.installed ? "ready" : "off"}
                </span>
              ))}
          </div>
        </div>

        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span className="section-label">Project Runs</span>
          <button
            className="secondary"
            style={{ padding: "3px 8px", fontSize: "0.74rem" }}
            onClick={() => void refreshAll()}
          >
            Sync
          </button>
        </div>

        <div className="thread-list">
          {runs.length === 0 ? (
            <p style={{ color: "var(--muted)", fontSize: "0.82rem" }}>
              No runs yet. Click &ldquo;Try Sample Goal&rdquo; in the center!
            </p>
          ) : (
            runs.map((r) => (
              <div
                key={r.id}
                className={`thread-item ${selectedRun?.id === r.id ? "selected" : ""}`}
                title={`${r.id} — ${r.workspace_dir}`}
                onClick={() => {
                  setSelectedRunId(r.id);
                  setSelectedTaskId(r.tasks[0]?.id ?? null);
                  setView("threads");
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 6 }}>
                  <div style={{ fontSize: "0.84rem", fontWeight: 600, flex: 1, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                    {r.goal}
                  </div>
                  <button
                    type="button"
                    title="Delete run"
                    style={{
                      background: "transparent",
                      border: "none",
                      color: "var(--muted)",
                      cursor: "pointer",
                      padding: "0 2px",
                      fontSize: "0.9rem",
                      lineHeight: 1,
                    }}
                    onClick={(e) => {
                      e.stopPropagation();
                      void handleDeleteRun(r.id);
                    }}
                  >
                    &times;
                  </button>
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 6, gap: 6 }}>
                  <span className="mono" style={{ color: "var(--muted)", fontSize: "0.72rem", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                    {folderLabel(r.workspace_dir)}
                  </span>
                  <span className={`badge ${r.status}`}>{r.status}</span>
                </div>
              </div>
            ))
          )}
        </div>
      </aside>

      {/* CENTER WORKSPACE */}
      <main className="center-pane">
        {team && (
          <div className="org-strip">
            <div className="org-chip" style={{ borderColor: "var(--accent)", color: "#93c5fd" }}>
              <strong>{team.use_git_worktrees ? "WORKTREES" : "ONE ZONE"}</strong>
            </div>
            <div className="org-chip leader">
              <strong>LEADER</strong>
              <span className="mono" style={{ color: "var(--muted)" }}>
                {team.leader.cli_command || team.leader.model}
              </span>
            </div>
            <span style={{ color: "var(--muted)" }}>&rarr;</span>
            {team.staff.map((s) => (
              <div key={s.id} className="org-chip">
                <strong>{s.id}</strong>
                <span className="mono" style={{ color: "var(--muted)" }}>
                  {s.cli_command || s.model}
                </span>
              </div>
            ))}
          </div>
        )}

        <div className="center-scroll">
          {error && <div className="error-banner">{error}</div>}
          {learningMsg && (
            <div
              className="card mono"
              style={{
                marginBottom: 12,
                borderColor: "rgba(168, 85, 247, 0.55)",
                color: "#d8b4fe",
                fontSize: "0.8rem",
              }}
            >
              {learningMsg}
            </div>
          )}

          {view === "threads" && (
            <>
              {!selectedRun ? (
                <div className="card">
                  <h2 style={{ marginTop: 0 }}>Welcome to AIAirport</h2>
                  <p style={{ color: "var(--muted)" }}>
                    Point this system at any project folder (via <strong>Project Access Map</strong>
                    ), give your <strong>Leader</strong> one goal below, and each{" "}
                    <strong>Staff role</strong> works only inside its own files with exclusive
                    locks, automated tests, Leader review, and Role Performance KPIs.
                  </p>
                  <div style={{ display: "flex", gap: 10, flexWrap: "wrap", marginTop: 12 }}>
                    <button
                      className="primary"
                      disabled={busy}
                      onClick={() =>
                        void handleLaunch(
                          false,
                          "Build a status microservice with HTML dashboard, unit tests, and documentation"
                        )
                      }
                    >
                      Try Sample Goal Now
                    </button>
                    <button className="secondary" onClick={() => setView("project")}>
                      1. Attach Existing Project Folder
                    </button>
                    <button className="secondary" onClick={() => setView("team")}>
                      2. Connect Real AI (Claude / Gemini)
                    </button>
                  </div>
                </div>
              ) : (
                <>
                  <div style={{ display: "flex", justifyContent: "space-between", gap: 12, flexWrap: "wrap" }}>
                    <div>
                      <h2 style={{ margin: 0, fontSize: "1.15rem" }}>{selectedRun.goal}</h2>
                      <div className="mono" style={{ color: "var(--muted)", marginTop: 4 }}>
                        Project: {selectedRun.workspace_dir}
                      </div>
                    </div>
                    <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                      {selectedRun.alignment_score !== undefined && selectedRun.alignment_score > 0 && (
                        <span
                          className={`cli-pill mono ${selectedRun.alignment_score >= 99 ? "ok" : ""}`}
                          title="Leader verification score against 100% of human goal requirements"
                        >
                          Alignment: {selectedRun.alignment_score}%
                        </span>
                      )}
                      <span className={`badge ${selectedRun.status}`}>{selectedRun.status}</span>
                      {selectedRun.status === "planning" && selectedRun.tasks.length > 0 && (
                        <button
                          className="primary"
                          disabled={busy}
                          onClick={() => void handleExecutePlanned(selectedRun.id)}
                        >
                          Execute Plan
                        </button>
                      )}
                      {selectedRun.status === "awaiting_approval" && (
                        <button
                          className="primary"
                          disabled={busy}
                          onClick={() => void handleApproveAll(selectedRun.id)}
                        >
                          Approve All &amp; Complete
                        </button>
                      )}
                      {selectedRun.status === "failed" && selectedRun.tasks.length > 0 && (
                        <button
                          className="primary"
                          disabled={busy}
                          onClick={() => void handleExecutePlanned(selectedRun.id)}
                        >
                          Retry Failed Tasks
                        </button>
                      )}
                    </div>
                  </div>

                  {(selectedRun.project_summary?.purpose || selectedRun.goal_understanding) && (
                    <div className="card" style={{ marginTop: 12, borderColor: "rgba(59, 130, 246, 0.4)" }}>
                      <div className="section-label">Project Object &amp; Goal Understanding</div>
                      {selectedRun.project_summary?.purpose && (
                        <div style={{ fontSize: "0.84rem", marginTop: 4 }}>
                          <strong>Project:</strong> {selectedRun.project_summary.purpose}{" "}
                          {selectedRun.project_summary.stack?.length ? (
                            <span className="mono" style={{ color: "#93c5fd" }}>
                              [{selectedRun.project_summary.stack.join(", ")}]
                            </span>
                          ) : null}
                        </div>
                      )}
                      {selectedRun.goal_understanding && (
                        <div style={{ fontSize: "0.84rem", marginTop: 4, color: "var(--muted)" }}>
                          <strong>Goal Brief:</strong> {selectedRun.goal_understanding}
                        </div>
                      )}
                    </div>
                  )}

                  {selectedRun.status === "needs_clarification" && (
                    <div className="card" style={{ marginTop: 12, borderColor: "var(--yellow)" }}>
                      <span className="badge changes_requested">LEADER NEEDS CLARIFICATION</span>
                      <p style={{ fontSize: "0.86rem", margin: "8px 0 6px" }}>
                        Your goal is a bit short/unclear. Please answer so the Leader &amp; Staff build exactly what you want:
                      </p>
                      <ul style={{ margin: "0 0 10px", paddingLeft: 18, fontSize: "0.85rem" }}>
                        {selectedRun.clarification_questions.map((q, idx) => (
                          <li key={idx}>{q}</li>
                        ))}
                      </ul>
                      <div style={{ display: "flex", gap: 8 }}>
                        <input
                          value={clarifyAnswer}
                          onChange={(e) => setClarifyAnswer(e.target.value)}
                          placeholder="Type your clarification (e.g. Use Express.js with GET /health endpoint)..."
                        />
                        <button
                          className="primary"
                          disabled={busy || !clarifyAnswer.trim()}
                          onClick={() => void handleClarifySubmit(selectedRun.id, true)}
                        >
                          Answer &amp; Run
                        </button>
                        <button
                          className="secondary"
                          disabled={busy}
                          onClick={() => void handleClarifySubmit(selectedRun.id, true)}
                        >
                          Proceed Anyway
                        </button>
                      </div>
                    </div>
                  )}

                  {selectedRun.plan_summary && (
                    <p style={{ color: "var(--muted)", marginTop: 10 }}>
                      <strong>Leader Plan:</strong> {selectedRun.plan_summary}
                    </p>
                  )}

                  {selectedRun.attachments && selectedRun.attachments.length > 0 && (
                    <div className="cli-pills" style={{ marginTop: 8 }}>
                      {selectedRun.attachments.map((att) => (
                        <span key={att.id} className="cli-pill ok mono">
                          &#128206; {att.filename} ({Math.max(1, Math.round(att.size_bytes / 1024))} KB)
                        </span>
                      ))}
                    </div>
                  )}

                  <div className="task-grid">
                    {selectedRun.tasks.map((t) => (
                      <button
                        key={t.id}
                        className={`task-card ${selectedTask?.id === t.id ? "selected" : ""}`}
                        onClick={() => setSelectedTaskId(t.id)}
                      >
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                          <span className="mono">{t.id}</span>
                          <span className={`badge ${t.status}`}>{t.status}</span>
                        </div>
                        <h4 style={{ margin: "7px 0 4px" }}>{t.title}</h4>
                        <div style={{ fontSize: "0.8rem", color: "var(--muted)" }}>
                          Staff: <strong>{t.assigned_role_id}</strong> &middot; Attempt {t.attempts}/{t.max_attempts}
                        </div>
                        <div className="mono" style={{ color: "#86efac", marginTop: 5 }}>
                          {t.owned_paths.join(", ")}
                        </div>
                        {t.worktree_branch && (
                          <div className="mono" style={{ color: "#c4b5fd", marginTop: 3 }}>
                            branch: {t.worktree_branch}
                          </div>
                        )}
                        {t.review && !t.review.approved && (
                          <div
                            style={{
                              marginTop: 6,
                              padding: "4px 6px",
                              borderRadius: 6,
                              background: "rgba(234, 179, 8, 0.12)",
                              border: "1px solid rgba(234, 179, 8, 0.35)",
                              color: "#fde68a",
                              fontSize: "0.74rem",
                            }}
                          >
                            <strong>Leader &rarr; {t.assigned_role_id}:</strong>{" "}
                            {t.review.next_steps?.[0] || t.review.feedback}
                          </div>
                        )}
                      </button>
                    ))}
                  </div>

                  {selectedRun.final_summary && (
                    <p style={{ marginTop: 14 }}>
                      <strong>Outcome:</strong> {selectedRun.final_summary}
                    </p>
                  )}

                  <div className="section-label" style={{ marginTop: 18 }}>
                    Live Orchestration Timeline
                  </div>
                  <div className="events-box">
                    {selectedRun.events.map((evt, idx) => (
                      <div key={idx} className="event-line mono">
                        <span style={{ color: "var(--muted)" }}>
                          {new Date(evt.timestamp).toLocaleTimeString()}
                        </span>{" "}
                        <strong style={{ color: "var(--accent)" }}>{evt.actor}</strong>
                        {evt.task_id ? ` [${evt.task_id}]` : ""}: {evt.message}
                      </div>
                    ))}
                  </div>
                </>
              )}
            </>
          )}

          {view === "project" && (
            <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
              <div className="card">
                <h2 style={{ marginTop: 0, fontSize: "1.1rem" }}>
                  Clone Git Repository &amp; Auto-Learn
                </h2>
                <p style={{ color: "var(--muted)", fontSize: "0.84rem", marginTop: 4 }}>
                  Paste any GitHub / GitLab URL to clone it locally and let Tech Lead inspect its codebase &amp; assign Staff roles right away.
                </p>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 240px auto", gap: 8 }}>
                  <input
                    value={cloneRepoUrl}
                    onChange={(e) => setCloneRepoUrl(e.target.value)}
                    placeholder="https://github.com/owner/repo.git"
                  />
                  <input
                    value={cloneParentDir}
                    onChange={(e) => setCloneParentDir(e.target.value)}
                    placeholder="Parent folder (optional, e.g. D:\Year4)"
                  />
                  <button
                    className="primary"
                    disabled={busy || !cloneRepoUrl.trim()}
                    onClick={() => void handleCloneRepo()}
                  >
                    Clone &amp; Learn
                  </button>
                </div>
              </div>

              <div className="card">
                <h2 style={{ marginTop: 0, fontSize: "1.1rem" }}>
                  Attach Your Project &amp; Inspect Role Access
                </h2>
                <p style={{ color: "var(--muted)", fontSize: "0.86rem", marginTop: 4 }}>
                  Enter any existing project folder path (e.g., <span className="mono">D:\Year4\MyApp</span>)
                  to scan its files and see which Staff role can access each file without conflicts.
                </p>
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                  <input
                    style={{ flex: 1, minWidth: 240 }}
                    value={scanPath}
                    onChange={(e) => setScanPath(e.target.value)}
                    placeholder="Enter folder path on your PC..."
                  />
                  <button
                    className="secondary"
                    disabled={busy}
                    onClick={() => void openFolderBrowser("")}
                  >
                    Browse PC
                  </button>
                  <button
                    className="secondary"
                    disabled={busy}
                    onClick={() => void handleNativePick()}
                  >
                    OS Picker
                  </button>
                  <button className="secondary" disabled={busy} onClick={() => void handleScanProject()}>
                    Scan Project
                  </button>
                  <button
                    className="primary"
                    disabled={busy}
                    title="Have Tech Lead inspect the project manifests & codebase and assign project-specific Staff roles"
                    onClick={() => void handleLearnProject(scanPath, true)}
                  >
                    Leader Learn &amp; Assign Roles
                  </button>
                  <button
                    className="secondary"
                    onClick={() => {
                      setWorkspaceDir(scanPath);
                      setView("threads");
                    }}
                  >
                    Use This Project
                  </button>
                </div>
                <label
                  style={{
                    display: "inline-flex",
                    alignItems: "center",
                    gap: 6,
                    marginTop: 10,
                    fontSize: "0.8rem",
                    color: "var(--muted)",
                    cursor: "pointer",
                  }}
                >
                  <input
                    type="checkbox"
                    style={{ width: "auto" }}
                    checked={autoAssignOnSelect}
                    onChange={(e) => setAutoAssignOnSelect(e.target.checked)}
                  />
                  Automatically have Tech Lead learn project &amp; assign tailored Staff roles when I select a folder
                </label>
                {learningMsg && (
                  <div className="mono" style={{ marginTop: 8, color: "#86efac", fontSize: "0.8rem" }}>
                    {learningMsg}
                  </div>
                )}
              </div>

              {learnedProject && (
                <div className="card" style={{ borderColor: "var(--purple)" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <div>
                      <span className="badge planning">LEADER PROJECT KNOWLEDGE &amp; ASSIGNED ROLES</span>
                      <h3 style={{ margin: "6px 0 2px" }}>{learnedProject.project_purpose}</h3>
                      {learnedProject.architecture_notes && (
                        <p style={{ margin: 0, fontSize: "0.83rem", color: "var(--muted)" }}>
                          {learnedProject.architecture_notes}
                        </p>
                      )}
                    </div>
                    {!learnedProject.applied && (
                      <button
                        className="primary"
                        disabled={busy}
                        onClick={() => void handleLearnProject(learnedProject.path, true)}
                      >
                        Apply Roles to Squad
                      </button>
                    )}
                  </div>
                  <div className="cli-pills" style={{ marginTop: 8 }}>
                    <span className="cli-pill ok mono">
                      Stack: {learnedProject.stack.join(", ") || "General"}
                    </span>
                    <span className="cli-pill mono">Files: {learnedProject.file_count}</span>
                    {learnedProject.suggested_verify_command && (
                      <span className="cli-pill ok mono">
                        Verify Cmd: {learnedProject.suggested_verify_command}
                      </span>
                    )}
                    <span className={`cli-pill mono ${learnedProject.applied ? "ok" : ""}`}>
                      {learnedProject.applied ? "Applied to Team Squad" : "Preview Only"}
                    </span>
                  </div>
                  <div className="staff-grid" style={{ marginTop: 10 }}>
                    {learnedProject.suggested_staff.map((r) => (
                      <div key={r.id} className="card" style={{ padding: 10 }}>
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                          <strong>{r.name}</strong>
                          <span className="mono" style={{ color: "var(--muted)" }}>{r.id}</span>
                        </div>
                        <div style={{ fontSize: "0.78rem", color: "var(--muted)", margin: "4px 0 6px" }}>
                          {learnedProject.role_rationales[r.id] || r.description}
                        </div>
                        <div className="mono" style={{ color: "#86efac", fontSize: "0.74rem" }}>
                          Owns: {r.allowed_paths.join(", ")}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {inspection && (
                <div className="card">
                  <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
                    <div>
                      <div className="mono">{inspection.workspace_dir}</div>
                      <div style={{ fontSize: "0.84rem", color: "var(--muted)", marginTop: 4 }}>
                        {inspection.exists
                          ? `${inspection.file_count} files found · Stack: ${
                              inspection.stack.join(", ") || "General"
                            }`
                          : "Folder does not exist yet (it will be created automatically when you run a goal)."}
                      </div>
                    </div>
                    <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                      {Object.entries(inspection.role_file_counts).map(([roleId, count]) => (
                        <span key={roleId} className="cli-pill ok mono">
                          {roleId}: {count} files
                        </span>
                      ))}
                      <span className="cli-pill mono">unowned: {inspection.unowned_files}</span>
                    </div>
                  </div>

                  {inspection.files.length > 0 && (
                    <div className="events-box" style={{ maxHeight: 340 }}>
                      {inspection.files.map((f) => (
                        <div
                          key={f.path}
                          className="event-line mono"
                          style={{ display: "flex", justifyContent: "space-between", gap: 12 }}
                        >
                          <span>{f.path}</span>
                          <span style={{ color: f.allowed_roles.length ? "#86efac" : "var(--muted)" }}>
                            {f.allowed_roles.length ? f.allowed_roles.join(", ") : "protected / unowned"}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {view === "performance" && performance && (
            <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
              <div className="card">
                <h2 style={{ margin: 0, fontSize: "1.1rem" }}>Company Role Performance (KPIs)</h2>
                <p style={{ color: "var(--muted)", fontSize: "0.85rem", margin: "4px 0 0" }}>
                  Total Goal Runs: <strong>{performance.total_runs}</strong> &middot; Completed:{" "}
                  <strong>{performance.completed_runs}</strong>
                </p>
              </div>

              <div className="staff-grid">
                {performance.roles.map((r) => (
                  <div key={r.role_id} className="card">
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <span className={`badge ${r.role_type === "leader" ? "planning" : "completed"}`}>
                        {r.role_type}
                      </span>
                      <strong style={{ fontSize: "1.1rem", color: r.performance_score >= 80 ? "var(--green)" : "var(--yellow)" }}>
                        {r.performance_score}/100
                      </strong>
                    </div>
                    <h4 style={{ margin: "8px 0 2px" }}>
                      {r.name} (<span className="mono">{r.role_id}</span>)
                    </h4>
                    <div className="mono" style={{ color: "var(--muted)", marginBottom: 10 }}>
                      {r.provider}:{r.model}
                    </div>
                    <div style={{ height: 6, background: "var(--panel-alt)", borderRadius: 999, overflow: "hidden", marginBottom: 10 }}>
                      <div
                        style={{
                          width: `${r.performance_score}%`,
                          height: "100%",
                          background: r.performance_score >= 80 ? "var(--green)" : "var(--yellow)",
                        }}
                      />
                    </div>
                    {r.role_type === "leader" ? (
                      <div style={{ fontSize: "0.82rem", color: "var(--muted)" }}>
                        Reviews conducted: <strong>{r.reviews_conducted}</strong>
                      </div>
                    ) : (
                      <div style={{ fontSize: "0.82rem", color: "var(--muted)", display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4 }}>
                        <span>Assigned: <strong>{r.tasks_assigned}</strong></span>
                        <span>Approved: <strong>{r.tasks_approved}</strong></span>
                        <span>1st-Pass: <strong>{r.first_pass_approvals}</strong></span>
                        <span>Revisions: <strong>{r.revision_rounds}</strong></span>
                        <span>Checks OK: <strong>{r.checks_passed}</strong></span>
                        <span>Violations: <strong>{r.boundary_violations}</strong></span>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          {view === "team" && team && (
            <div>
              <datalist id="model-suggestions">
                {MODEL_SUGGESTIONS.map((m) => (
                  <option key={m} value={m} />
                ))}
              </datalist>

              {providersStatus && (
                <div className="card" style={{ marginBottom: 14 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
                    <div className="section-label" style={{ margin: 0 }}>Connected AI Credentials &amp; CLIs</div>
                    <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                      <button
                        className="primary"
                        style={{ padding: "5px 10px", fontSize: "0.78rem" }}
                        onClick={() => setShowKeySetup((v) => !v)}
                      >
                        {showKeySetup ? "Hide Connect Setup" : "Connect Keys / Sign In"}
                      </button>
                      <button
                        className="secondary"
                        style={{ padding: "5px 10px", fontSize: "0.78rem" }}
                        disabled={busy}
                        onClick={() => void handleTestRole(team.leader)}
                      >
                        Test Leader ({team.leader.provider})
                      </button>
                      <button
                        className="secondary"
                        style={{ padding: "5px 10px", fontSize: "0.78rem" }}
                        onClick={() => setShowLinkGuide((v) => !v)}
                      >
                        {showLinkGuide ? "Hide Link Guide" : "? How to Link AI"}
                      </button>
                    </div>
                  </div>
                  <div className="cli-pills" style={{ marginTop: 8 }}>
                    <span className={`cli-pill mono ${providersStatus.api_keys.anthropic ? "ok" : ""}`}>
                      ANTHROPIC_API_KEY: {providersStatus.api_keys.anthropic ? "configured" : "not set"}
                    </span>
                    <span className={`cli-pill mono ${providersStatus.api_keys.gemini ? "ok" : ""}`}>
                      GEMINI_API_KEY: {providersStatus.api_keys.gemini ? "configured" : "not set"}
                    </span>
                    <span className={`cli-pill mono ${providersStatus.api_keys.openai ? "ok" : ""}`}>
                      OPENAI_API_KEY: {providersStatus.api_keys.openai ? "configured" : "not set"}
                    </span>
                    {Object.entries(providersStatus.clis).map(([name, info]) => (
                      <span key={name} className={`cli-pill mono ${info.installed ? "ok" : ""}`}>
                        CLI {name}: {info.installed ? "installed" : "not found"}
                      </span>
                    ))}
                  </div>
                  {testResults[team.leader.id] && (
                    <div
                      className="mono"
                      style={{
                        marginTop: 8,
                        fontSize: "0.8rem",
                        color: testResults[team.leader.id].ok ? "#86efac" : "#fca5a5",
                      }}
                    >
                      Leader test: {testResults[team.leader.id].text}
                    </div>
                  )}

                  {showKeySetup && (
                    <div style={{ marginTop: 12, paddingTop: 12, borderTop: "1px solid var(--border)" }}>
                      <div style={{ marginBottom: 12, padding: 10, borderRadius: 8, background: "rgba(15, 23, 42, 0.55)", border: "1px solid var(--border)" }}>
                        <div className="section-label">Option 1: Sign In with AI Account (No API Key Needed)</div>
                        <div style={{ fontSize: "0.78rem", color: "var(--muted)", marginBottom: 8 }}>
                          Use your signed-in subscription/Google account via official local CLIs (<span className="mono">agy</span>, <span className="mono">claude</span>, <span className="mono">codex</span>):
                        </div>
                        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                          <button
                            className="secondary"
                            disabled={busy || !providersStatus.clis.agy?.installed}
                            style={{ padding: "5px 10px", fontSize: "0.78rem" }}
                            title="Open interactive Antigravity CLI (Google account sign-in)"
                            onClick={() => void handleLaunchCliLogin("agy")}
                          >
                            {providersStatus.clis.agy?.installed
                              ? "Sign In / Open Antigravity (agy)"
                              : "Antigravity (agy not installed)"}
                          </button>
                          <button
                            className="secondary"
                            disabled={busy || !providersStatus.clis.claude?.installed}
                            style={{ padding: "5px 10px", fontSize: "0.78rem" }}
                            title="Run 'claude login' to sign in with your Claude Pro/Max account"
                            onClick={() => void handleLaunchCliLogin("claude")}
                          >
                            {providersStatus.clis.claude?.installed
                              ? "Sign In Claude Code (claude login)"
                              : "Claude CLI (not installed)"}
                          </button>
                          <button
                            className="secondary"
                            disabled={busy || !providersStatus.clis.codex?.installed}
                            style={{ padding: "5px 10px", fontSize: "0.78rem" }}
                            title="Run 'codex login' to sign in with your ChatGPT account"
                            onClick={() => void handleLaunchCliLogin("codex")}
                          >
                            {providersStatus.clis.codex?.installed
                              ? "Sign In Codex (codex login)"
                              : "Codex CLI (not installed)"}
                          </button>
                        </div>
                      </div>

                      <div className="section-label" style={{ marginBottom: 4 }}>Option 2: Connect via API Key (Direct REST API)</div>
                      <div style={{ fontSize: "0.82rem", color: "var(--muted)", marginBottom: 8 }}>
                        Paste only the keys you want to add or update (stored in <span className="mono">.env</span>, never displayed back). Leave a field blank to keep its existing value.
                      </div>
                      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 8 }}>
                        <div>
                          <div className="section-label">Claude / Anthropic Key</div>
                          <input
                            type="password"
                            value={anthropicKey}
                            placeholder={providersStatus.api_keys.anthropic ? "Configured (paste to replace)" : "sk-ant-..."}
                            onChange={(e) => setAnthropicKey(e.target.value)}
                          />
                        </div>
                        <div>
                          <div className="section-label">Gemini API Key</div>
                          <input
                            type="password"
                            value={geminiKey}
                            placeholder={providersStatus.api_keys.gemini ? "Configured (paste to replace)" : "AIza... or AQ..."}
                            onChange={(e) => setGeminiKey(e.target.value)}
                          />
                        </div>
                        <div>
                          <div className="section-label">OpenAI / OpenRouter / Ollama Key</div>
                          <input
                            type="password"
                            value={openaiKey}
                            placeholder={providersStatus.api_keys.openai ? "Configured (paste to replace)" : "sk-... or 'ollama'"}
                            onChange={(e) => setOpenaiKey(e.target.value)}
                          />
                        </div>
                        <div>
                          <div className="section-label">OpenAI-Compatible Base URL (Optional)</div>
                          <input
                            value={openaiBaseUrl}
                            placeholder="https://api.openai.com/v1 or http://localhost:11434/v1"
                            onChange={(e) => setOpenaiBaseUrl(e.target.value)}
                          />
                        </div>
                      </div>
                      <div style={{ display: "flex", gap: 10, alignItems: "center", marginTop: 10 }}>
                        <button className="primary" disabled={busy} onClick={() => void handleSaveKeys()}>
                          Save Keys to .env
                        </button>
                        {keysSavedMsg && (
                          <span className="mono" style={{ color: "#86efac", fontSize: "0.8rem" }}>
                            {keysSavedMsg}
                          </span>
                        )}
                      </div>
                    </div>
                  )}

                  {showLinkGuide && (
                    <div style={{ marginTop: 12, paddingTop: 12, borderTop: "1px solid var(--border)" }}>
                      <div className="section-label" style={{ marginBottom: 6 }}>Step-by-Step Guide to Link Each AI</div>
                      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(250px, 1fr))", gap: 8 }}>
                        {AI_LINK_GUIDES.map((g) => (
                          <div
                            key={g.name}
                            style={{
                              background: "rgba(15, 23, 42, 0.55)",
                              border: "1px solid var(--border)",
                              borderRadius: 8,
                              padding: 10,
                            }}
                          >
                            <div style={{ fontWeight: 600, fontSize: "0.84rem", marginBottom: 4 }}>{g.name}</div>
                            <div style={{ fontSize: "0.78rem", color: "var(--muted)", lineHeight: 1.45 }}>
                              {g.steps}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}

              <div className="card" style={{ marginBottom: 14 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
                  <div>
                    <div className="section-label" style={{ margin: 0 }}>Quick Prepare Role Presets (1-Click Setup)</div>
                    <div style={{ fontSize: "0.8rem", color: "var(--muted)", marginTop: 2 }}>
                      Choose a ready-made AI team template to configure Leader &amp; Staff models at once.
                    </div>
                  </div>
                </div>
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginTop: 10 }}>
                  {TEAM_PRESETS.map((preset) => {
                    const needs = [preset.leader, preset.staffDefault]
                      .map((c) => missingKeyForProvider(c.provider, providersStatus, c.cli_command))
                      .filter((x): x is string => Boolean(x));
                    const ready = needs.length === 0;
                    return (
                      <button
                        key={preset.id}
                        className="secondary"
                        disabled={busy}
                        title={
                          ready
                            ? `${preset.summary} (Ready to use)`
                            : `${preset.summary} (Needs: ${Array.from(new Set(needs)).join(", ")})`
                        }
                        style={{
                          padding: "6px 10px",
                          fontSize: "0.78rem",
                          borderColor: ready ? "rgba(34, 197, 94, 0.45)" : undefined,
                        }}
                        onClick={() => void applyTeamPreset(preset)}
                      >
                        {preset.label}{" "}
                        <span style={{ color: ready ? "#86efac" : "#fbbf24", fontSize: "0.72rem" }}>
                          ({ready ? "Ready" : needs[0]?.startsWith("CLI") ? "CLI Missing" : "Needs Key"})
                        </span>
                      </button>
                    );
                  })}
                </div>
                {teamSavedMsg && (
                  <div
                    className="mono"
                    style={{
                      marginTop: 8,
                      fontSize: "0.8rem",
                      color: teamSavedMsg.includes("still needs") ? "#fbbf24" : "#86efac",
                    }}
                  >
                    {teamSavedMsg}
                  </div>
                )}
              </div>

              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 14 }}>
                <div>
                  <h2 style={{ margin: 0, fontSize: "1.1rem" }}>Leader &amp; Staff Hierarchy</h2>
                  <p style={{ margin: "2px 0 0", color: "var(--muted)", fontSize: "0.84rem" }}>
                    Separate each Staff role&rsquo;s allowed paths so agents never conflict.
                  </p>
                </div>
                <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
                  <select
                    style={{ width: 210 }}
                    value={team.use_git_worktrees ? "worktree" : "one_zone"}
                    onChange={(e) =>
                      setTeam({ ...team, use_git_worktrees: e.target.value === "worktree" })
                    }
                  >
                    <option value="one_zone">One Zone (Direct Shared Folder)</option>
                    <option value="worktree">Git Worktree Branches</option>
                  </select>
                  <button className="primary" disabled={busy} onClick={() => void handleSaveTeam()}>
                    Save Team Config
                  </button>
                </div>
              </div>

              <div className="card" style={{ borderColor: "var(--purple)", marginBottom: 14 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                  <span className="badge planning">LEADER &middot; CHECK STAFF &amp; FULL CONTROL</span>
                  <button
                    className="secondary"
                    style={{ padding: "3px 8px", fontSize: "0.74rem" }}
                    disabled={busy}
                    onClick={() => void handleTestRole(team.leader)}
                  >
                    Test Role
                  </button>
                </div>
                <h3 style={{ margin: "6px 0 4px" }}>
                  {team.leader.name} (<span className="mono">{team.leader.id}</span>)
                </h3>
                <p style={{ margin: "0 0 10px", color: "var(--muted)", fontSize: "0.84rem" }}>
                  Controls all Staff roles, separates file ownership boundaries, checks every Staff task, and runs the final cross-staff audit.
                </p>
                <div style={{ display: "grid", gridTemplateColumns: "140px 1fr 1fr", gap: 8 }}>
                  <select
                    value={team.leader.provider}
                    onChange={(e) =>
                      changeRoleProvider(team.leader, e.target.value as ProviderName)
                    }
                  >
                    {PROVIDERS.map((p) => (
                      <option key={p} value={p}>
                        {p}
                      </option>
                    ))}
                  </select>
                  <input
                    list="model-suggestions"
                    value={team.leader.model}
                    placeholder="Model (e.g. gemini-3.5-flash)"
                    onChange={(e) => updateRole(team.leader.id, { model: e.target.value })}
                  />
                  <input
                    value={team.leader.cli_command}
                    placeholder="CLI cmd (if provider=cli, e.g. claude)"
                    onChange={(e) => updateRole(team.leader.id, { cli_command: e.target.value })}
                  />
                </div>
                {missingKeyForProvider(team.leader.provider, providersStatus, team.leader.cli_command) && (
                  <div className="mono" style={{ marginTop: 8, fontSize: "0.78rem", color: "#fbbf24" }}>
                    Needs {missingKeyForProvider(team.leader.provider, providersStatus, team.leader.cli_command)} — click &ldquo;Connect AI Keys&rdquo; above to paste it, or switch provider.
                  </div>
                )}

                <div
                  style={{
                    marginTop: 10,
                    padding: 10,
                    borderRadius: 8,
                    background: "rgba(15, 23, 42, 0.5)",
                    border: "1px solid var(--border)",
                  }}
                >
                  <div className="mono" style={{ color: "#86efac", fontSize: "0.78rem" }}>
                    Scope: {team.leader.allowed_paths.join(", ") || "**"} (Full oversight across entire project)
                  </div>
                  <div className="mono" style={{ color: "#c4b5fd", fontSize: "0.78rem", marginTop: 4 }}>
                    Controls All Staff ({team.staff.length}): {team.staff.map((s) => s.id).join(", ")}
                  </div>
                  <div className="mono" style={{ color: "var(--muted)", fontSize: "0.76rem", marginTop: 4 }}>
                    Check Gates: Plan without conflicts &rarr; Check every Staff deliverable &rarr; Final Cross-Staff Audit
                  </div>

                  <div style={{ display: "grid", gridTemplateColumns: "150px 140px 1fr", gap: 8, marginTop: 10 }}>
                    <div>
                      <div className="section-label">Max Review Rounds</div>
                      <input
                        type="number"
                        min={0}
                        max={5}
                        value={team.max_review_rounds}
                        onChange={(e) =>
                          setTeam({ ...team, max_review_rounds: Math.max(0, Number(e.target.value) || 0) })
                        }
                      />
                    </div>
                    <div>
                      <div className="section-label">Max Skill Steps</div>
                      <input
                        type="number"
                        min={1}
                        max={15}
                        value={team.max_skill_steps}
                        onChange={(e) =>
                          setTeam({ ...team, max_skill_steps: Math.max(1, Number(e.target.value) || 1) })
                        }
                      />
                    </div>
                    <div>
                      <div className="section-label">Global Verify Command (Enforced by Leader)</div>
                      <input
                        value={team.default_verify_command}
                        placeholder="Optional global check (e.g. pytest, npm test, mvn test)"
                        onChange={(e) => setTeam({ ...team, default_verify_command: e.target.value })}
                      />
                    </div>
                  </div>
                </div>

                <div className="cli-pills" style={{ marginTop: 10 }}>
                  {(Object.keys(skillCatalog).length ? Object.keys(skillCatalog) : DEFAULT_SKILLS).map((sk) => (
                    <label
                      key={sk}
                      className={`cli-pill mono ${(team.leader.skills || []).includes(sk) ? "ok" : ""}`}
                      style={{ cursor: "pointer", display: "inline-flex", alignItems: "center", gap: 4 }}
                      title={skillCatalog[sk]?.description || sk}
                    >
                      <input
                        type="checkbox"
                        style={{ width: "auto" }}
                        checked={(team.leader.skills || []).includes(sk)}
                        onChange={() => toggleRoleSkill(team.leader.id, sk)}
                      />
                      {sk}
                    </label>
                  ))}
                </div>
              </div>

              <div className="staff-grid">
                {team.staff.map((staff) => (
                  <div key={staff.id} className="card">
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                      <span className="badge completed">STAFF</span>
                      <div style={{ display: "flex", gap: 6 }}>
                        <button
                          className="secondary"
                          style={{ padding: "2px 7px", fontSize: "0.72rem" }}
                          disabled={busy}
                          onClick={() => void handleTestRole(staff)}
                        >
                          Test
                        </button>
                        <button
                          className="secondary"
                          style={{ padding: "2px 7px", fontSize: "0.72rem" }}
                          onClick={() =>
                            editingPathsId === staff.id ? setEditingPathsId(null) : startEditPaths(staff)
                          }
                        >
                          {editingPathsId === staff.id ? "Cancel" : "Edit Paths"}
                        </button>
                        {team.staff.length > 1 && (
                          <button
                            className="secondary"
                            style={{ padding: "2px 7px", fontSize: "0.72rem", color: "#fca5a5" }}
                            onClick={() => removeStaffRole(staff.id)}
                          >
                            Remove
                          </button>
                        )}
                      </div>
                    </div>
                    <h4 style={{ margin: "6px 0 4px" }}>
                      {staff.name} (<span className="mono">{staff.id}</span>)
                    </h4>
                    <p style={{ margin: "0 0 10px", color: "var(--muted)", fontSize: "0.82rem" }}>
                      {staff.description}
                    </p>
                    <div style={{ display: "flex", flexDirection: "column", gap: 6, marginBottom: 8 }}>
                      <div style={{ display: "grid", gridTemplateColumns: "110px 1fr", gap: 6 }}>
                        <select
                          value={staff.provider}
                          onChange={(e) =>
                            changeRoleProvider(staff, e.target.value as ProviderName)
                          }
                        >
                          {PROVIDERS.map((p) => (
                            <option key={p} value={p}>
                              {p}
                            </option>
                          ))}
                        </select>
                        <input
                          list="model-suggestions"
                          value={staff.model}
                          onChange={(e) => updateRole(staff.id, { model: e.target.value })}
                        />
                      </div>
                      {staff.provider === "cli" && (
                        <input
                          value={staff.cli_command}
                          placeholder="CLI command (claude | codex | gemini)"
                          onChange={(e) => updateRole(staff.id, { cli_command: e.target.value })}
                        />
                      )}
                    </div>
                    {testResults[staff.id] && (
                      <div
                        className="mono"
                        style={{
                          marginBottom: 6,
                          fontSize: "0.76rem",
                          color: testResults[staff.id].ok ? "#86efac" : "#fca5a5",
                        }}
                      >
                        {testResults[staff.id].text}
                      </div>
                    )}
                    {editingPathsId === staff.id ? (
                      <div style={{ display: "flex", flexDirection: "column", gap: 6, marginBottom: 8 }}>
                        <div className="section-label">Allowed Paths (comma-separated globs)</div>
                        <input
                          value={editAllowedText}
                          onChange={(e) => setEditAllowedText(e.target.value)}
                          placeholder="e.g. src/**, *.py"
                        />
                        <div className="section-label">Denied Paths (optional)</div>
                        <input
                          value={editDeniedText}
                          onChange={(e) => setEditDeniedText(e.target.value)}
                          placeholder="e.g. tests/**"
                        />
                        <button
                          className="primary"
                          style={{ padding: "4px 8px", fontSize: "0.76rem", alignSelf: "flex-start" }}
                          onClick={() => saveEditPaths(staff.id)}
                        >
                          Apply Paths
                        </button>
                      </div>
                    ) : (
                      <>
                        <div className="mono" style={{ color: "#86efac" }}>
                          Allowed: {staff.allowed_paths.join(", ")}
                        </div>
                        <div className="mono" style={{ color: "#fca5a5", marginTop: 4 }}>
                          Denied: {staff.denied_paths.join(", ") || "none"}
                        </div>
                      </>
                    )}
                    <div className="cli-pills" style={{ marginTop: 8 }}>
                      {(Object.keys(skillCatalog).length ? Object.keys(skillCatalog) : DEFAULT_SKILLS).map((sk) => (
                        <label
                          key={sk}
                          className={`cli-pill mono ${(staff.skills || []).includes(sk) ? "ok" : ""}`}
                          style={{ cursor: "pointer", display: "inline-flex", alignItems: "center", gap: 4 }}
                          title={skillCatalog[sk]?.description || sk}
                        >
                          <input
                            type="checkbox"
                            style={{ width: "auto" }}
                            checked={(staff.skills || []).includes(sk)}
                            onChange={() => toggleRoleSkill(staff.id, sk)}
                          />
                          {sk}
                        </label>
                      ))}
                    </div>
                  </div>
                ))}
              </div>

              <div className="card" style={{ marginTop: 14 }}>
                <div className="section-label">Add Custom Staff Role</div>
                <div style={{ display: "grid", gridTemplateColumns: "160px 200px 1fr auto", gap: 8, marginTop: 8 }}>
                  <input
                    value={newRoleId}
                    onChange={(e) => setNewRoleId(e.target.value)}
                    placeholder="id (e.g. db_dev)"
                  />
                  <input
                    value={newRoleName}
                    onChange={(e) => setNewRoleName(e.target.value)}
                    placeholder="Display Name"
                  />
                  <input
                    value={newRolePaths}
                    onChange={(e) => setNewRolePaths(e.target.value)}
                    placeholder="Allowed paths (e.g. db/**, *.sql)"
                  />
                  <button className="secondary" onClick={handleAddStaffRole}>
                    + Add Staff
                  </button>
                </div>
              </div>
            </div>
          )}

          {view === "locks" && (
            <div className="card">
              <h2 style={{ marginTop: 0, fontSize: "1.1rem" }}>Active Exclusive File Locks</h2>
              {locks.length === 0 ? (
                <p style={{ color: "var(--muted)" }}>
                  No active locks. Locks are acquired per Staff task and released once Leader
                  verification completes.
                </p>
              ) : (
                locks.map((l) => (
                  <div
                    key={`${l.task_id}-${l.path_pattern}`}
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      padding: "10px 0",
                      borderBottom: "1px solid var(--border)",
                    }}
                  >
                    <div className="mono">
                      <strong>{l.path_pattern}</strong> &rarr; {l.task_id} ({l.owner_role_id})
                    </div>
                    <button
                      className="secondary"
                      onClick={() =>
                        void api.releaseLock(l.task_id).then(() => api.listLocks().then(setLocks))
                      }
                    >
                      Release
                    </button>
                  </div>
                ))
              )}
            </div>
          )}
        </div>

        {/* BOTTOM GOAL COMPOSER */}
        <div
          className="composer"
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => void handleDropFiles(e)}
        >
          <input
            ref={fileInputRef}
            type="file"
            multiple
            style={{ display: "none" }}
            onChange={(e) => void handleFileInput(e)}
          />
          {attachments.length > 0 && (
            <div className="cli-pills">
              {attachments.map((att) => (
                <span
                  key={att.id}
                  className="cli-pill ok mono"
                  style={{ display: "inline-flex", alignItems: "center", gap: 6 }}
                >
                  &#128206; {att.filename} ({Math.max(1, Math.round(att.size_bytes / 1024))} KB)
                  <button
                    type="button"
                    style={{
                      background: "transparent",
                      border: "none",
                      color: "inherit",
                      cursor: "pointer",
                      padding: 0,
                      fontWeight: 700,
                    }}
                    onClick={() =>
                      setAttachments((prev) => prev.filter((item) => item.id !== att.id))
                    }
                  >
                    &times;
                  </button>
                </span>
              ))}
            </div>
          )}
          <div style={{ display: "flex", gap: 8, alignItems: "stretch" }}>
            <button
              className="secondary"
              type="button"
              disabled={busy}
              title="Attach or upload reference files (or drag & drop files here)"
              onClick={() => fileInputRef.current?.click()}
              style={{ whiteSpace: "nowrap" }}
            >
              + Attach File
            </button>
            <textarea
              rows={2}
              value={goal}
              onChange={(e) => setGoal(e.target.value)}
              placeholder="Describe ONE goal for your Leader & Staff squad (or drag & drop files here)..."
            />
          </div>
          <div className="composer-row">
            <div style={{ display: "flex", gap: 6 }}>
              <input
                value={workspaceDir}
                onChange={(e) => setWorkspaceDir(e.target.value)}
                placeholder="Target project folder"
              />
              <button
                className="secondary"
                type="button"
                title="Browse folders on your computer"
                onClick={() => void openFolderBrowser("")}
              >
                Browse
              </button>
              <button
                className="secondary"
                type="button"
                title="Clone a GitHub/Git URL onto your computer"
                onClick={() => setView("project")}
              >
                Clone Git
              </button>
              <button
                className="secondary"
                type="button"
                disabled={busy}
                title="Have Tech Lead learn this project folder and assign project-specific Staff roles"
                onClick={() => void handleLearnProject(workspaceDir, true)}
              >
                Learn Roles
              </button>
            </div>
            <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
              <input
                value={verifyCmd}
                onChange={(e) => setVerifyCmd(e.target.value)}
                placeholder="Verify cmd (optional)"
              />
              <label
                title={
                  autoApprove
                    ? "Disabled while Auto-Approve is ON (zero prompts end-to-end)"
                    : "Pause and ask clarification questions before starting if your goal is short or unclear"
                }
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 5,
                  fontSize: "0.78rem",
                  whiteSpace: "nowrap",
                  cursor: autoApprove ? "not-allowed" : "pointer",
                  opacity: autoApprove ? 0.45 : 1,
                }}
              >
                <input
                  type="checkbox"
                  autoComplete="off"
                  style={{ width: "auto" }}
                  disabled={autoApprove}
                  checked={!autoApprove && clarifyFirst}
                  onChange={(e) => setClarifyFirst(e.target.checked)}
                />
                Ask Clarify
              </label>
              <label
                title="Auto-approve end-to-end AFTER Leader checks all Staff tasks (zero questions or prompts)"
                style={{ display: "inline-flex", alignItems: "center", gap: 5, fontSize: "0.78rem", whiteSpace: "nowrap", cursor: "pointer" }}
              >
                <input
                  type="checkbox"
                  autoComplete="off"
                  style={{ width: "auto" }}
                  checked={autoApprove}
                  onChange={(e) => {
                    const next = e.target.checked;
                    setAutoApprove(next);
                    if (next) setClarifyFirst(false);
                  }}
                />
                Auto-Approve
              </label>
              <label
                title="Deep Root-Cause Mode: Leader scans deeper, auto-adds specialist Staff roles if needed, and loops fixes until 99% aligned with your goal"
                style={{ display: "inline-flex", alignItems: "center", gap: 5, fontSize: "0.78rem", whiteSpace: "nowrap", cursor: "pointer" }}
              >
                <input
                  type="checkbox"
                  autoComplete="off"
                  style={{ width: "auto" }}
                  checked={deepMode}
                  onChange={(e) => setDeepMode(e.target.checked)}
                />
                Deep 99%
              </label>
            </div>
            <button
                className="secondary"
                disabled={busy || !goal.trim()}
                onClick={() => void handleLaunch(true)}
              >
              Plan Only
            </button>
            <button
              className="primary"
              disabled={busy || !goal.trim()}
              onClick={() => void handleLaunch(false)}
            >
              Run Goal
            </button>
          </div>
        </div>
      </main>

      {/* RIGHT DIFF & CHECK INSPECTOR */}
      {view === "threads" && (
        <aside className="inspector-pane">
          <div className="inspector-tabs">
            <button
              className={`nav-btn ${inspectorTab === "diff" ? "active" : ""}`}
              onClick={() => setInspectorTab("diff")}
            >
              Diff &amp; Files
            </button>
            <button
              className={`nav-btn ${inspectorTab === "checks" ? "active" : ""}`}
              onClick={() => setInspectorTab("checks")}
            >
              Check &amp; Boss
            </button>
            <button
              className={`nav-btn ${inspectorTab === "locks" ? "active" : ""}`}
              onClick={() => setInspectorTab("locks")}
            >
              Locks ({locks.length})
            </button>
            <button
              className={`nav-btn ${inspectorTab === "action" ? "active" : ""}`}
              onClick={() => setInspectorTab("action")}
            >
              Action Flow
            </button>
          </div>

          <div className="inspector-body">
            {inspectorTab === "diff" && (
              <>
                {!selectedTask ? (
                  <p style={{ color: "var(--muted)", fontSize: "0.86rem" }}>
                    Select a Staff task to inspect its changed files and unified diff.
                  </p>
                ) : (
                  <>
                    <div style={{ marginBottom: 10 }}>
                      <div className="mono">{selectedTask.id}</div>
                      <h3 style={{ margin: "4px 0" }}>{selectedTask.title}</h3>
                      <div style={{ fontSize: "0.82rem", color: "var(--muted)" }}>
                        Files changed: {selectedTask.files_changed.map((f) => f.path).join(", ") || "none"}
                      </div>
                    </div>
                    <DiffBlock patch={selectedTask.diff_patch} />
                  </>
                )}
              </>
            )}

            {inspectorTab === "checks" && (
              <>
                {!selectedTask ? (
                  <p style={{ color: "var(--muted)", fontSize: "0.86rem" }}>
                    Select a Staff task to view verification logs, Leader review, or Boss sign-off.
                  </p>
                ) : (
                  <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                    <div className="card" style={{ borderColor: "rgba(59, 130, 246, 0.45)" }}>
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                        <span className="section-label" style={{ margin: 0 }}>Reviewing Task / Object</span>
                        <span className={`badge ${selectedTask.status}`}>{selectedTask.status}</span>
                      </div>
                      <h4 style={{ margin: "6px 0 4px" }}>{selectedTask.title}</h4>
                      <div className="mono" style={{ color: "var(--muted)" }}>
                        ID: {selectedTask.id} &middot; Staff: {selectedTask.assigned_role_id}
                      </div>
                      <div style={{ fontSize: "0.82rem", color: "var(--muted)", marginTop: 6 }}>
                        {selectedTask.description}
                      </div>
                      <div className="mono" style={{ color: "#86efac", marginTop: 6 }}>
                        Owned: {selectedTask.owned_paths.join(", ")}
                      </div>
                      {selectedTask.files_changed.length > 0 && (
                        <div style={{ marginTop: 6, fontSize: "0.8rem" }}>
                          <strong>Changed files:</strong>
                          <ul style={{ margin: "4px 0 0", paddingLeft: 18 }}>
                            {selectedTask.files_changed.map((fc, i) => (
                              <li key={i} className="mono">
                                [{fc.action}] {fc.path}
                                {fc.summary ? ` — ${fc.summary}` : ""}
                              </li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </div>

                    {selectedTask.error && (
                      <div className="error-banner" style={{ marginBottom: 0 }}>
                        <strong>Error:</strong> {selectedTask.error}
                      </div>
                    )}

                    {selectedTask.staff_notes && (
                      <div className="card">
                        <div className="section-label">Staff Notes</div>
                        <p style={{ fontSize: "0.84rem", marginBottom: 0 }}>
                          {selectedTask.staff_notes}
                        </p>
                      </div>
                    )}

                    <div className="card">
                      <div className="section-label">Leader Check &amp; Recommendation</div>
                      {selectedTask.review ? (
                        <>
                          <span
                            className={`badge ${
                              selectedTask.review.approved ? "approved" : "changes_requested"
                            }`}
                          >
                            {selectedTask.review.approved ? "APPROVED" : "REVISION REQUESTED"}
                          </span>
                          <p style={{ fontSize: "0.84rem", marginBottom: 6 }}>
                            {selectedTask.review.feedback}
                          </p>
                          {selectedTask.review.next_steps && selectedTask.review.next_steps.length > 0 && (
                            <div style={{ marginTop: 6, padding: 8, borderRadius: 6, background: "rgba(15, 23, 42, 0.55)", border: "1px solid var(--border)" }}>
                              <div className="section-label" style={{ marginBottom: 4 }}>
                                Next Steps Pointing to {selectedTask.assigned_role_id}
                              </div>
                              <ol style={{ margin: 0, paddingLeft: 18, fontSize: "0.8rem", color: "#fde68a" }}>
                                {selectedTask.review.next_steps.map((step, i) => (
                                  <li key={i}>{step}</li>
                                ))}
                              </ol>
                            </div>
                          )}
                          {selectedTask.review_history && selectedTask.review_history.length > 1 && (
                            <div style={{ marginTop: 8, paddingTop: 8, borderTop: "1px solid var(--border)" }}>
                              <div className="section-label" style={{ marginBottom: 4 }}>
                                Review Comment History ({selectedTask.review_history.length} rounds)
                              </div>
                              {selectedTask.review_history.map((rev, idx) => (
                                <div key={idx} className="mono" style={{ fontSize: "0.74rem", color: "var(--muted)", marginTop: 4 }}>
                                  #{idx + 1} [{rev.approved ? "APPROVED" : "FIX"}]: {rev.feedback}
                                  {rev.next_steps && rev.next_steps.length > 0 ? ` -> Next: ${rev.next_steps.join("; ")}` : ""}
                                </div>
                              ))}
                            </div>
                          )}
                        </>
                      ) : (
                        <p style={{ color: "var(--muted)", fontSize: "0.84rem", margin: 0 }}>
                          Not reviewed yet.
                        </p>
                      )}
                    </div>

                    <div className="card">
                      <div className="section-label">Your (Boss) Sign-Off</div>
                      <div style={{ fontSize: "0.82rem", color: "var(--muted)", marginTop: 4 }}>
                        Approving: <strong>{selectedTask.title}</strong> (<span className="mono">{selectedTask.id}</span>)
                      </div>
                      <input
                        value={bossNote}
                        onChange={(e) => setBossNote(e.target.value)}
                        placeholder="Optional review feedback..."
                        style={{ marginTop: 6, marginBottom: 8 }}
                      />
                      <div style={{ display: "flex", gap: 8 }}>
                        <button
                          className="primary"
                          disabled={busy}
                          onClick={() => void handleBossReview(true)}
                        >
                          Approve Task
                        </button>
                        <button
                          className="secondary"
                          disabled={busy}
                          onClick={() => void handleBossReview(false)}
                        >
                          Request Fix
                        </button>
                      </div>
                    </div>

                    <div className="card">
                      <div className="section-label">Verification Command</div>
                      {selectedTask.verification ? (
                        <>
                          <div className="mono" style={{ marginBottom: 6 }}>
                            $ {selectedTask.verification.command} (exit {selectedTask.verification.exit_code},{" "}
                            {selectedTask.verification.duration_ms}ms)
                          </div>
                          {selectedTask.verification.stdout && (
                            <pre className="diff-view">{selectedTask.verification.stdout}</pre>
                          )}
                          {selectedTask.verification.stderr && (
                            <pre className="diff-view diff-del">{selectedTask.verification.stderr}</pre>
                          )}
                        </>
                      ) : (
                        <p style={{ color: "var(--muted)", fontSize: "0.84rem", margin: 0 }}>
                          No check run yet.
                        </p>
                      )}
                    </div>

                    {selectedTask.command_logs && selectedTask.command_logs.length > 0 && (
                      <div className="card">
                        <div className="section-label">
                          Staff Commands Executed ({selectedTask.command_logs.length})
                        </div>
                        {selectedTask.command_logs.map((cmd, idx) => (
                          <div key={idx} style={{ marginTop: 8 }}>
                            <div className="mono" style={{ marginBottom: 4 }}>
                              $ {cmd.command} (exit {cmd.exit_code}, {cmd.duration_ms}ms)
                            </div>
                            {cmd.stdout && <pre className="diff-view">{cmd.stdout}</pre>}
                            {cmd.stderr && <pre className="diff-view diff-del">{cmd.stderr}</pre>}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </>
            )}

            {inspectorTab === "locks" && (
              <div>
                <div className="section-label">Active File Locks</div>
                {locks.length === 0 ? (
                  <p style={{ color: "var(--muted)", fontSize: "0.84rem" }}>
                    No active locks right now.
                  </p>
                ) : (
                  locks.map((l) => (
                    <div key={`${l.task_id}-${l.path_pattern}`} className="card" style={{ marginBottom: 8 }}>
                      <div className="mono">{l.path_pattern}</div>
                      <div style={{ fontSize: "0.78rem", color: "var(--muted)", marginTop: 4 }}>
                        Task: {l.task_id} &middot; Role: {l.owner_role_id}
                      </div>
                    </div>
                  ))
                )}
              </div>
            )}

            {inspectorTab === "action" && (
              <CartoonWorkflow
                team={team}
                run={selectedRun}
                locks={locks}
                selectedTaskId={selectedTaskId}
                onSelectTask={(taskId) => setSelectedTaskId(taskId)}
              />
            )}
          </div>
        </aside>
      )}

      {browserOpen && browseData && (
        <div className="modal-backdrop" onClick={() => setBrowserOpen(false)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <h3 style={{ margin: 0, fontSize: "1rem" }}>Select Project Folder on Computer</h3>
              <button className="secondary" onClick={() => setBrowserOpen(false)}>
                Close
              </button>
            </div>

            <div className="cli-pills">
              <button
                className="secondary"
                style={{ padding: "4px 9px", fontSize: "0.76rem" }}
                onClick={() => void openFolderBrowser("")}
              >
                Drives / PC
              </button>
              {browseData.shortcuts.map((s) => (
                <button
                  key={s.path}
                  className="secondary"
                  style={{ padding: "4px 9px", fontSize: "0.76rem" }}
                  onClick={() => void openFolderBrowser(s.path)}
                >
                  {s.name}
                </button>
              ))}
            </div>

            <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
              <button
                className="secondary"
                disabled={!browseData.current_path}
                onClick={() => void openFolderBrowser(browseData.parent_path)}
              >
                Up
              </button>
              <div className="mono" style={{ flex: 1, overflow: "hidden", textOverflow: "ellipsis" }}>
                {browseData.current_path || "This PC (Drives)"}
              </div>
              {browseData.current_path && (
                <button
                  className="primary"
                  onClick={() => void chooseFolderFromBrowser(browseData.current_path)}
                >
                  Select This Folder
                </button>
              )}
            </div>

            <div className="folder-list">
              {browseData.directories.length === 0 ? (
                <p style={{ color: "var(--muted)", fontSize: "0.84rem", padding: 10 }}>
                  No subfolders inside this directory.
                </p>
              ) : (
                browseData.directories.map((d) => (
                  <button
                    key={d.path}
                    className="folder-row mono"
                    onClick={() => void openFolderBrowser(d.path)}
                  >
                    <span>&#128193; {d.name}</span>
                    {d.is_git && <span className="cli-pill ok">git</span>}
                  </button>
                ))
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
