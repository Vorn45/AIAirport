import { useState } from "react";
import { ModelGroup, ProviderName, ProvidersStatus, api } from "./api";

export interface ModelChoice {
  provider: ProviderName;
  model: string;
  cli_command: string;
}

const encode = (c: ModelChoice) => `${c.provider}|${c.cli_command}|${c.model}`;
const CUSTOM = "__custom__";
const NONE = "__none__";
const PLACEHOLDER = "__placeholder__";

interface ModelPickerProps {
  value: ModelChoice | null;
  groups: ModelGroup[];
  onChange: (choice: ModelChoice | null) => void;
  disabled?: boolean;
  noneLabel?: string; // when set, shows an extra "none" option that calls onChange(null)
  placeholder?: string; // shown while value is null
}

/** One dropdown listing every model from the connected AIs; disconnected ones are greyed out. */
export function ModelPicker({ value, groups, onChange, disabled, noneLabel, placeholder }: ModelPickerProps) {
  const [custom, setCustom] = useState(false);
  const current = value ? encode(value) : noneLabel ? NONE : PLACEHOLDER;
  const known = groups.some((g) => g.models.some((m) => encode(m) === current));
  const selectValue = custom ? CUSTOM : current;

  function handle(raw: string) {
    if (raw === CUSTOM) {
      setCustom(true);
      return;
    }
    setCustom(false);
    if (raw === NONE) return onChange(null);
    if (raw === PLACEHOLDER) return;
    const [provider, cli_command, ...rest] = raw.split("|");
    onChange({ provider: provider as ProviderName, cli_command, model: rest.join("|") });
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
      <select value={selectValue} disabled={disabled} onChange={(e) => handle(e.target.value)}>
        {!value && !noneLabel && <option value={PLACEHOLDER}>{placeholder || "Choose a model…"}</option>}
        {noneLabel && <option value={NONE}>{noneLabel}</option>}
        {value && !known && !custom && (
          <option value={current}>
            Current: {value.provider}/{value.cli_command || value.model} (not in list)
          </option>
        )}
        {groups.map((g) => (
          <optgroup key={g.id} label={g.connected ? g.label : `${g.label} — connect first`}>
            {g.models.map((m) => {
              const id = encode(m);
              return (
                <option key={id} value={id} disabled={!g.connected && id !== current}>
                  {m.label}
                </option>
              );
            })}
          </optgroup>
        ))}
        <option value={CUSTOM}>Custom (type provider / model yourself)…</option>
      </select>
      {custom && value && (
        <div style={{ display: "grid", gridTemplateColumns: "100px 1fr 1fr", gap: 6 }}>
          <select
            value={value.provider}
            onChange={(e) => onChange({ ...value, provider: e.target.value as ProviderName })}
          >
            {["mock", "cli", "anthropic", "gemini", "openai"].map((p) => (
              <option key={p}>{p}</option>
            ))}
          </select>
          <input
            value={value.model}
            placeholder="model"
            onChange={(e) => onChange({ ...value, model: e.target.value })}
          />
          <input
            value={value.cli_command}
            placeholder="cli command"
            onChange={(e) => onChange({ ...value, cli_command: e.target.value })}
          />
        </div>
      )}
    </div>
  );
}

type TestState = { ok: boolean; text: string } | "busy";

interface ConnectPanelProps {
  status: ProvidersStatus | null;
  groups: ModelGroup[];
  busy: boolean;
  onSaveKeys: (payload: {
    anthropic_api_key?: string;
    gemini_api_key?: string;
    openai_api_key?: string;
    openai_base_url?: string;
  }) => Promise<void>;
  onLaunchLogin: (cli: string) => Promise<void>;
  onRefresh: () => Promise<void>;
  message: string;
}

const tile: React.CSSProperties = {
  background: "rgba(15, 23, 42, 0.55)",
  border: "1px solid var(--border)",
  borderRadius: 8,
  padding: 12,
  display: "flex",
  flexDirection: "column",
  gap: 8,
};

/** Step 1 of the dashboard: connect Gemini (API key), Claude (account sign-in) and Antigravity. */
export function ConnectPanel({ status, groups, busy, onSaveKeys, onLaunchLogin, onRefresh, message }: ConnectPanelProps) {
  const [geminiKey, setGeminiKey] = useState("");
  const [anthropicKey, setAnthropicKey] = useState("");
  const [openaiKey, setOpenaiKey] = useState("");
  const [openaiUrl, setOpenaiUrl] = useState("");
  const [tests, setTests] = useState<Record<string, TestState>>({});

  async function test(id: string, provider: ProviderName, model: string, cli_command = "") {
    setTests((t) => ({ ...t, [id]: "busy" }));
    try {
      const res = await api.testProvider({ provider, model, cli_command });
      setTests((t) => ({
        ...t,
        [id]: { ok: res.ok, text: res.ok ? "Connected and answering." : res.error || "Test failed." },
      }));
    } catch (err) {
      setTests((t) => ({ ...t, [id]: { ok: false, text: err instanceof Error ? err.message : String(err) } }));
    }
  }

  function badge(id: string, ready: boolean) {
    const t = tests[id];
    if (t === "busy") return <span className="cli-pill mono">testing…</span>;
    if (t) return <span className={`cli-pill mono ${t.ok ? "ok" : ""}`}>{t.ok ? "✓ connected" : "✗ failed"}</span>;
    return <span className={`cli-pill mono ${ready ? "ok" : ""}`}>{ready ? "ready — click Test" : "not connected"}</span>;
  }

  function result(id: string) {
    const t = tests[id];
    if (!t || t === "busy") return null;
    return (
      <div className="mono" style={{ fontSize: "0.74rem", color: t.ok ? "#86efac" : "#fca5a5", wordBreak: "break-word" }}>
        {t.text.slice(0, 300)}
      </div>
    );
  }

  const geminiReady = Boolean(status?.api_keys.gemini);
  const claudeReady = Boolean(status?.clis.claude?.installed);
  const agyReady = Boolean(status?.clis.agy?.installed);

  return (
    <div className="card" style={{ marginBottom: 14, borderColor: "var(--accent, #3b82f6)" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
        <div>
          <div className="section-label" style={{ margin: 0 }}>Step 1 · Connect your AIs</div>
          <div style={{ fontSize: "0.8rem", color: "var(--muted)", marginTop: 2 }}>
            Connect at least one. After that, every role below gets a dropdown of the models you can use.
          </div>
        </div>
        <button className="secondary" style={{ padding: "5px 10px", fontSize: "0.78rem" }} disabled={busy} onClick={() => void onRefresh()}>
          Refresh status
        </button>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(250px, 1fr))", gap: 10, marginTop: 10 }}>
        <div style={tile}>
          <div style={{ display: "flex", justifyContent: "space-between", gap: 6 }}>
            <strong>Gemini</strong>
            {badge("gemini", geminiReady)}
          </div>
          <div style={{ fontSize: "0.76rem", color: "var(--muted)" }}>API key from Google AI Studio. Stored in .env, never shown again.</div>
          <input
            type="password"
            value={geminiKey}
            placeholder={geminiReady ? "Saved (paste to replace)" : "Paste Gemini API key"}
            onChange={(e) => setGeminiKey(e.target.value)}
          />
          <div style={{ display: "flex", gap: 6 }}>
            <button
              className="primary"
              style={{ padding: "5px 10px", fontSize: "0.78rem" }}
              disabled={busy || !geminiKey.trim()}
              onClick={async () => {
                await onSaveKeys({ gemini_api_key: geminiKey.trim() });
                setGeminiKey("");
                void test("gemini", "gemini", "gemini-3.5-flash-lite");
              }}
            >
              Save &amp; test
            </button>
            <button
              className="secondary"
              style={{ padding: "5px 10px", fontSize: "0.78rem" }}
              disabled={busy || !geminiReady}
              onClick={() => void test("gemini", "gemini", "gemini-3.5-flash-lite")}
            >
              Test
            </button>
          </div>
          {result("gemini")}
        </div>

        <div style={tile}>
          <div style={{ display: "flex", justifyContent: "space-between", gap: 6 }}>
            <strong>Claude (Pro / Max account)</strong>
            {badge("claude", claudeReady)}
          </div>
          <div style={{ fontSize: "0.76rem", color: "var(--muted)" }}>
            {claudeReady
              ? "Claude Code is installed. Sign in once with your Claude account, then Test."
              : "Claude Code is not installed. Install it, restart the API server, then click Refresh status."}
          </div>
          {!claudeReady && (
            <code className="mono" style={{ fontSize: "0.72rem" }}>npm install -g @anthropic-ai/claude-code</code>
          )}
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            <button
              className="primary"
              style={{ padding: "5px 10px", fontSize: "0.78rem" }}
              disabled={busy || !claudeReady}
              onClick={() => void onLaunchLogin("claude")}
            >
              Sign in
            </button>
            <button
              className="secondary"
              style={{ padding: "5px 10px", fontSize: "0.78rem" }}
              disabled={busy || !claudeReady}
              onClick={() => void test("claude", "cli", "claude", "claude")}
            >
              Test
            </button>
          </div>
          {result("claude")}
        </div>

        <div style={tile}>
          <div style={{ display: "flex", justifyContent: "space-between", gap: 6 }}>
            <strong>Antigravity (agy)</strong>
            {badge("agy", agyReady)}
          </div>
          <div style={{ fontSize: "0.76rem", color: "var(--muted)" }}>
            {agyReady
              ? "Antigravity is installed. Sign in with your Google account, then Test."
              : "Antigravity (agy) is not installed on this computer."}
          </div>
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            <button
              className="primary"
              style={{ padding: "5px 10px", fontSize: "0.78rem" }}
              disabled={busy || !agyReady}
              onClick={() => void onLaunchLogin("agy")}
            >
              Sign in
            </button>
            <button
              className="secondary"
              style={{ padding: "5px 10px", fontSize: "0.78rem" }}
              disabled={busy || !agyReady}
              onClick={() => void test("agy", "cli", "agy", "agy")}
            >
              Test
            </button>
          </div>
          {result("agy")}
        </div>
      </div>

      <details style={{ marginTop: 10 }}>
        <summary style={{ cursor: "pointer", fontSize: "0.8rem", color: "var(--muted)" }}>
          More providers (Claude API key, OpenAI, Ollama)
        </summary>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 8, marginTop: 8 }}>
          <input type="password" value={anthropicKey} placeholder={status?.api_keys.anthropic ? "Claude API key saved" : "Claude API key (sk-ant-…)"} onChange={(e) => setAnthropicKey(e.target.value)} />
          <input type="password" value={openaiKey} placeholder={status?.api_keys.openai ? "OpenAI key saved" : "OpenAI / OpenRouter key"} onChange={(e) => setOpenaiKey(e.target.value)} />
          <input value={openaiUrl} placeholder="OpenAI base URL (e.g. http://localhost:11434/v1)" onChange={(e) => setOpenaiUrl(e.target.value)} />
        </div>
        <button
          className="secondary"
          style={{ marginTop: 8, padding: "5px 10px", fontSize: "0.78rem" }}
          disabled={busy || (!anthropicKey.trim() && !openaiKey.trim() && !openaiUrl.trim())}
          onClick={async () => {
            await onSaveKeys({
              ...(anthropicKey.trim() ? { anthropic_api_key: anthropicKey.trim() } : {}),
              ...(openaiKey.trim() ? { openai_api_key: openaiKey.trim() } : {}),
              ...(openaiUrl.trim() ? { openai_base_url: openaiUrl.trim() } : {}),
            });
            setAnthropicKey("");
            setOpenaiKey("");
          }}
        >
          Save
        </button>
      </details>

      {message && (
        <div className="mono" style={{ marginTop: 8, fontSize: "0.78rem", color: "#86efac" }}>{message}</div>
      )}
      <div style={{ marginTop: 8, fontSize: "0.76rem", color: "var(--muted)" }}>
        Available now: {groups.filter((g) => g.connected && g.kind !== "mock").map((g) => `${g.label} (${g.models.length} models)`).join(" · ") || "nothing yet — connect one above"}
      </div>
    </div>
  );
}
